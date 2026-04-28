from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, RepeatedKFold

from dataloader_layer import prepare_surrogate_training_frame
from training_layer import (
    _calibration_metrics,
    _nearest_neighbor_similarity,
    apply_probability_calibration,
    build_feature_matrix,
    load_surrogate_bundle,
)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _safe_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    return float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None


def _safe_pr_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    return float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else None


def _predict_bundle(model_bundle: dict[str, Any], X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    reg_preds = {name: model.predict(X) for name, model in model_bundle["reg_models"].items()}
    clf_probs = {name: model.predict_proba(X)[:, 1] for name, model in model_bundle["clf_models"].items()}
    reg_mean = np.mean(np.column_stack(list(reg_preds.values())), axis=1)
    clf_mean = np.mean(np.column_stack(list(clf_probs.values())), axis=1)
    calibration = model_bundle.get("probability_calibration", {"method": "identity"})
    return reg_mean, apply_probability_calibration(clf_mean, calibration)


def _summarize_subset(df: pd.DataFrame, reg_pred: np.ndarray, clf_prob: np.ndarray, name: str) -> dict[str, Any]:
    y_reg = df["regression_target"].to_numpy(dtype=float)
    y_clf = df["classification_target_hard"].to_numpy(dtype=int)
    row = {
        "split": name,
        "n_rows": int(len(df)),
        "mae": float(mean_absolute_error(y_reg, reg_pred)),
        "rmse": _rmse(y_reg, reg_pred),
        "r2": float(r2_score(y_reg, reg_pred)) if len(df) >= 2 else float("nan"),
        "accuracy": float(accuracy_score(y_clf, (clf_prob >= 0.5).astype(int))),
        "roc_auc": _safe_roc_auc(y_clf, clf_prob),
        "pr_auc": _safe_pr_auc(y_clf, clf_prob),
    }
    row.update(_calibration_metrics(y_clf, clf_prob))
    return row


def _bootstrap_confidence_intervals(
    df: pd.DataFrame,
    reg_pred: np.ndarray,
    clf_prob: np.ndarray,
    n_bootstrap: int = 200,
) -> list[dict[str, Any]]:
    if len(df) < 4:
        return []
    rng = np.random.default_rng(42)
    y_reg = df["regression_target"].to_numpy(dtype=float)
    y_clf = df["classification_target_hard"].to_numpy(dtype=int)
    rows = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(df), len(df))
        rows.append(
            {
                "mae": mean_absolute_error(y_reg[idx], reg_pred[idx]),
                "rmse": _rmse(y_reg[idx], reg_pred[idx]),
                "accuracy": accuracy_score(y_clf[idx], (clf_prob[idx] >= 0.5).astype(int)),
            }
        )
    boot = pd.DataFrame(rows)
    return [
        {
            "metric": col,
            "mean": float(boot[col].mean()),
            "ci_lower": float(boot[col].quantile(0.025)),
            "ci_upper": float(boot[col].quantile(0.975)),
        }
        for col in boot.columns
    ]


def _cross_validation_predictions(df: pd.DataFrame, model_bundle: dict[str, Any]) -> pd.DataFrame:
    X, _, valid_smiles = build_feature_matrix(df["canonical_smiles"], featurizer=model_bundle.get("featurizer"), scaffold_series=df["scaffold_id"])
    df = df[df["canonical_smiles"].isin(valid_smiles)].copy().reset_index(drop=True)
    groups = df["scaffold_id"].astype(str)
    n_groups = groups.nunique()
    if n_groups >= 3:
        splitter = GroupKFold(n_splits=min(5, n_groups))
        split_iter = splitter.split(X, df["classification_target_hard"], groups)
        split_name = "scaffold_group_kfold"
    else:
        splitter = RepeatedKFold(n_splits=min(5, len(df)), n_repeats=2, random_state=42)
        split_iter = splitter.split(X)
        split_name = "repeated_kfold"

    reg_model = list(model_bundle["reg_models"].values())[0]
    clf_model = list(model_bundle["clf_models"].values())[0]
    calibration = model_bundle.get("probability_calibration", {"method": "identity"})

    rows: list[dict[str, Any]] = []
    for fold_id, (_, val_idx) in enumerate(split_iter):
        reg_pred = np.asarray(reg_model.predict(X[val_idx]), dtype=float)
        clf_prob = np.asarray(clf_model.predict_proba(X[val_idx])[:, 1], dtype=float)
        clf_prob = apply_probability_calibration(clf_prob, calibration)
        for local_idx, absolute_idx in enumerate(val_idx):
            rows.append(
                {
                    "cv_scheme": split_name,
                    "fold": int(fold_id),
                    "row_index": int(absolute_idx),
                    "canonical_smiles": str(df.iloc[absolute_idx]["canonical_smiles"]),
                    "uniprot_id": str(df.iloc[absolute_idx]["uniprot_id"]),
                    "scaffold_id": str(df.iloc[absolute_idx]["scaffold_id"]),
                    "y_reg": float(df.iloc[absolute_idx]["regression_target"]),
                    "reg_pred": float(reg_pred[local_idx]),
                    "y_clf": int(df.iloc[absolute_idx]["classification_target_hard"]),
                    "clf_prob": float(clf_prob[local_idx]),
                }
            )
    return pd.DataFrame(rows)


def run_surrogate_experiments(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    artifact_path: str | Path = "artifacts/smiles_surrogate_bundle.joblib",
    out_dir: str | Path = "outputs_surrogate",
) -> dict[str, Any]:
    bundle = prepare_surrogate_training_frame(table_path)
    model_bundle = load_surrogate_bundle(artifact_path)
    df = bundle.deployment_frame.copy()
    X, fps, valid_smiles = build_feature_matrix(df["canonical_smiles"], featurizer=model_bundle.get("featurizer"), scaffold_series=df["scaffold_id"])
    df = df[df["canonical_smiles"].isin(valid_smiles)].copy().reset_index(drop=True)

    reg_mean, clf_mean = _predict_bundle(model_bundle, X)
    uncertainty_rows = []
    for idx, fp in enumerate(fps):
        nn_similarity, _ = _nearest_neighbor_similarity(fp, model_bundle.get("reference_fps", []))
        uncertainty_rows.append(
            {
                "canonical_smiles": str(df.iloc[idx]["canonical_smiles"]),
                "uniprot_id": str(df.iloc[idx]["uniprot_id"]),
                "prediction_error_abs": float(abs(df.iloc[idx]["regression_target"] - reg_mean[idx])),
                "uncertainty_overall": float(df.iloc[idx]["uncertainty_overall"]),
                "neighbor_similarity": float(nn_similarity),
            }
        )

    rows: list[dict[str, Any]] = []
    for split_name, split_df in df.groupby(df["temporal_split"].astype(str).str.lower()):
        idx = split_df.index.to_numpy()
        if len(idx) == 0:
            continue
        rows.append(_summarize_subset(split_df, reg_mean[idx], clf_mean[idx], split_name))

    overall = _summarize_subset(df, reg_mean, clf_mean, "overall")
    rows.append(overall)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "surrogate_metrics.csv", index=False)

    predictions = df[
        [
            "canonical_smiles",
            "uniprot_id",
            "scaffold_id",
            "temporal_split",
            "regression_target",
            "classification_target_hard",
            "classification_target_soft",
            "uncertainty_overall",
        ]
    ].copy()
    predictions["reg_pred"] = reg_mean
    predictions["clf_prob"] = clf_mean
    predictions["clf_pred"] = (clf_mean >= 0.5).astype(int)
    predictions.to_csv(out_dir / "surrogate_predictions.csv", index=False)

    per_kinase = []
    for kinase, sub in predictions.groupby("uniprot_id"):
        if len(sub) < 2:
            continue
        per_kinase.append(
            {
                "uniprot_id": str(kinase),
                "n_rows": int(len(sub)),
                "mae": float(mean_absolute_error(sub["regression_target"], sub["reg_pred"])),
                "rmse": _rmse(sub["regression_target"].to_numpy(), sub["reg_pred"].to_numpy()),
                "accuracy": float(accuracy_score(sub["classification_target_hard"], sub["clf_pred"])),
                "roc_auc": _safe_roc_auc(sub["classification_target_hard"].to_numpy(dtype=int), sub["clf_prob"].to_numpy(dtype=float)),
            }
        )
    pd.DataFrame(per_kinase).to_csv(out_dir / "per_kinase_metrics.csv", index=False)

    cv_predictions = _cross_validation_predictions(df, model_bundle)
    cv_predictions.to_csv(out_dir / "fold_predictions.csv", index=False)

    bootstrap_ci = _bootstrap_confidence_intervals(df, reg_mean, clf_mean)
    pd.DataFrame(bootstrap_ci).to_csv(out_dir / "bootstrap_confidence_intervals.csv", index=False)
    pd.DataFrame(uncertainty_rows).to_csv(out_dir / "uncertainty_alignment.csv", index=False)

    summary = {
        "model_type": "ligand_only_smiles_surrogate",
        "scientific_benchmark_goal": "cross_kinase_generalization_and_off_target_reasoning",
        "serving_goal": "single_smiles_inference_with_domain_warnings",
        "chosen_model_family": model_bundle.get("chosen_model_family"),
        "metrics_by_split": rows,
        "bootstrap_confidence_intervals": bootstrap_ci,
        "notes": [
            "Scientific benchmarking should remain kinase-aware and centered on cross-kinase generalization.",
            "The ligand-only surrogate is retained only as a deployment-facing approximation.",
            "Calibration and uncertainty must be interpreted with domain-of-applicability context.",
        ],
    }
    (out_dir / "surrogate_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
