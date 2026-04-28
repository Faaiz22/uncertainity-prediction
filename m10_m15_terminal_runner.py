from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from m10_temporal_split import run_temporal_split_stage
from m11_feature_analysis_guard import FeatureAnalysisConfig, guard_feature_analysis
from m13_feature_analysis_layer import analyze_feature_views_train_only
from m14_interaction_layer import InteractionLayerConfig, ResidualCrossAttentionBlock
from m15_model_layer import build_model_adapter


def _safe_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(0.0).astype(np.float32)


def _build_base_views(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    base_cols = [
        "uncertainty_overall",
        "label_confidence",
        "label_confidence_adjusted",
        "measurement_noise_flag",
        "neighbor_density",
        "kinase_support",
        "low_support_kinase_flag",
        "pains_flag",
        "pains_weight",
        "false_negative_risk",
        "max_similarity_to_active",
        "negative_scaffold_in_training_actives",
        "cross_kinase_active_count",
        "kinase_n_actives",
        "kinase_n_inactives",
        "active_fraction",
        "sample_weight",
        "kinase_family_weight",
        "classification_weight",
        "regression_weight",
        "assay_weight",
        "classification_train_weight",
        "regression_train_weight",
        "uncertainty_train_weight",
    ]
    available = [c for c in base_cols if c in df.columns]
    base = pd.DataFrame(index=df.index)
    for col in available:
        base[f"tab_{col}"] = _safe_numeric(df[col])

    trust = pd.DataFrame(index=df.index)
    for col in [
        "uncertainty_overall",
        "neighbor_density",
        "low_support_kinase_flag",
        "false_negative_risk",
        "measurement_noise_flag",
        "negative_scaffold_in_training_actives",
        "cross_kinase_active_count",
    ]:
        if col in df.columns:
            trust[f"trust_{col}"] = _safe_numeric(df[col])

    linear_cols = [
        c for c in [
            "tab_uncertainty_overall",
            "tab_label_confidence",
            "tab_neighbor_density",
            "tab_kinase_support",
            "tab_sample_weight",
        ]
        if c in base.columns
    ]
    linear = base[linear_cols].copy()

    views: dict[str, pd.DataFrame] = {}
    if not base.empty:
        views["tree_tabular_view"] = base.copy()
        views["hybrid_view"] = base.copy()
    if not trust.empty:
        views["trust_generalization_view"] = trust
        if "hybrid_view" in views:
            views["hybrid_view"] = pd.concat([views["hybrid_view"], trust], axis=1)
    if not linear.empty:
        views["linear_view"] = linear
    return views


def _augment_with_m9_features(
    df: pd.DataFrame,
    views: dict[str, pd.DataFrame],
    ligand_h5: Path | None,
) -> dict[str, pd.DataFrame]:
    if ligand_h5 is None or not ligand_h5.exists():
        return views
    try:
        import h5py
    except Exception:
        return views

    fp_rows: list[np.ndarray] = []
    desc_rows: list[np.ndarray] = []
    have_fp = False
    have_desc = False

    with h5py.File(ligand_h5, "r") as handle:
        for inchikey in df["inchikey"].fillna("").astype(str):
            if inchikey in handle:
                grp = handle[inchikey]
                fp = np.asarray(grp["fingerprint"]) if "fingerprint" in grp else np.zeros(2048, dtype=np.float32)
                physchem = np.asarray(grp["physchem"]) if "physchem" in grp else np.zeros(6, dtype=np.float32)
                dmean = np.asarray(grp["descriptor_mean"]) if "descriptor_mean" in grp else np.zeros(3, dtype=np.float32)
                dmax = np.asarray(grp["descriptor_max"]) if "descriptor_max" in grp else np.zeros(3, dtype=np.float32)
                fp_rows.append(fp.astype(np.float32))
                desc_rows.append(np.concatenate([physchem, dmean, dmax]).astype(np.float32))
                have_fp = True
                have_desc = True
            else:
                fp_rows.append(np.zeros(2048, dtype=np.float32))
                desc_rows.append(np.zeros(12, dtype=np.float32))

    if have_fp:
        fp_df = pd.DataFrame(
            np.vstack(fp_rows),
            index=df.index,
            columns=[f"fp_{i}" for i in range(len(fp_rows[0]))],
        )
        views["sparse_fp_view"] = fp_df

    if have_desc:
        desc_cols = [f"physchem_{i}" for i in range(6)] + [f"desc_{i}" for i in range(6)]
        desc_df = pd.DataFrame(np.vstack(desc_rows), index=df.index, columns=desc_cols)
        if "tree_tabular_view" in views:
            views["tree_tabular_view"] = pd.concat([views["tree_tabular_view"], desc_df], axis=1)
        if "hybrid_view" in views:
            views["hybrid_view"] = pd.concat([views["hybrid_view"], desc_df], axis=1)
    return views


def _build_full_views(df: pd.DataFrame, ligand_h5: Path | None) -> dict[str, pd.DataFrame]:
    return _augment_with_m9_features(df, _build_base_views(df), ligand_h5)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _run_interaction_smoke(out_dir: Path) -> None:
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    block = ResidualCrossAttentionBlock(
        InteractionLayerConfig(ligand_dim=16, protein_dim=32, hidden_dim=64, n_heads=4)
    )
    ligand = torch.randn(4, 1, 16)
    protein = torch.randn(4, 85, 32)
    protein_mask = torch.ones(4, 85, dtype=torch.bool)
    interaction_enabled = torch.tensor([1, 1, 0, 1], dtype=torch.bool)
    pocket_completeness = torch.tensor([0.9, 0.6, 0.4, 1.0], dtype=torch.float32)
    fused, attn, summary = block(
        ligand,
        protein,
        protein_mask=protein_mask,
        interaction_enabled=interaction_enabled,
        structurally_grounded=torch.ones(4, dtype=torch.bool),
        pocket_completeness=pocket_completeness,
    )
    payload = {
        "fused_shape": list(fused.shape),
        "attention_shape": list(attn.shape),
        "mean_entropy": float(summary["interaction_entropy"].mean().item()),
        "bypassed_samples": int(summary["interaction_bypassed_flag"].sum().item()),
    }
    with open(out_dir / "interaction_smoke_test.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)


def _run_models(
    full_df: pd.DataFrame,
    manifests_csv: Path,
    out_dir: Path,
    ligand_h5: Path | None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    views_all = _build_full_views(full_df, ligand_h5)
    train_mask = full_df["temporal_split"].eq("train")
    val_mask = full_df["temporal_split"].eq("val")
    test_mask = full_df["temporal_split"].eq("test")
    y_all = _safe_numeric(full_df["regression_target"] if "regression_target" in full_df.columns else full_df["pIC50"])
    y_clf_all = (full_df["activity_label"].astype(str) == "active").astype(int)
    sample_weight_all = _safe_numeric(full_df.get("regression_train_weight", full_df.get("sample_weight", 1.0)))

    manifest_df = pd.read_csv(manifests_csv)
    metrics_rows: list[dict[str, Any]] = []

    for family in sorted(manifest_df["model_family"].dropna().unique()):
        try:
            adapter = build_model_adapter(str(family))
        except KeyError:
            print(f"[m15] Skipping unsupported model family: {family}")
            continue
        view_name = adapter.preferred_view
        if view_name not in views_all:
            continue
        X_all = views_all[view_name].to_numpy(dtype=np.float32)
        train_bundle = {
            "X": X_all[train_mask.values],
            "y_reg": y_all[train_mask].to_numpy(dtype=np.float32),
            "y_clf": y_clf_all[train_mask].to_numpy(dtype=np.int32),
            "sample_weight": sample_weight_all[train_mask].to_numpy(dtype=np.float32),
        }
        val_bundle = None
        if val_mask.any():
            val_bundle = {
                "X": X_all[val_mask.values],
                "y_reg": y_all[val_mask].to_numpy(dtype=np.float32),
                "y_clf": y_clf_all[val_mask].to_numpy(dtype=np.int32),
            }
        adapter.fit(train_bundle, val_bundle=val_bundle)

        pred = adapter.predict({"X": X_all})
        pred_df = full_df[["uniprot_id", "inchikey", "temporal_split", "regression_target", "activity_label"]].copy()
        pred_df["model_family"] = family
        pred_df["y_pred"] = pred["y_pred"]
        pred_df["y_pred_proba"] = pred["y_pred_proba"]
        pred_df["aleatoric_std"] = pred["aleatoric_std"]
        pred_df["epistemic_std"] = pred["epistemic_std"]
        pred_df["total_std"] = pred["total_std"]
        pred_df.to_parquet(out_dir / f"{family}_predictions.parquet", index=False)

        for split_name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
            if not mask.any():
                continue
            yt = y_all[mask].to_numpy(dtype=np.float32)
            yp = np.asarray(pred["y_pred"])[mask.values]
            metrics_rows.append(
                {
                    "model_family": family,
                    "view_name": view_name,
                    "split": split_name,
                    "n_rows": int(mask.sum()),
                    "rmse": _rmse(yt, yp),
                }
            )

    pd.DataFrame(metrics_rows).to_csv(out_dir / "model_metrics.csv", index=False)


def main() -> None:
    base = Path(".")
    m8_file = base / "outputs_m8" / "final_training_table.parquet"
    m9_file = base / "outputs_m9" / "ligand_features.h5"

    if not m8_file.exists():
        raise FileNotFoundError(f"Missing input: {m8_file}")

    df = pd.read_parquet(m8_file)

    out10 = base / "outputs_m10"
    df = run_temporal_split_stage(df, out10)
    df["dataset_split"] = df["temporal_split"]
    df.to_parquet(out10 / "final_training_table_temporal.parquet", index=False)

    train_df = df[df["temporal_split"] == "train"].copy()
    if train_df.empty:
        raise RuntimeError("No train rows available after m10 temporal split")

    y_train = _safe_numeric(train_df["regression_target"] if "regression_target" in train_df.columns else train_df["pIC50"])
    train_views = _build_full_views(train_df, m9_file if m9_file.exists() else None)

    cfg = FeatureAnalysisConfig()
    out11 = base / "outputs_m11"
    guard_feature_analysis(train_views, train_df, out11, config=cfg, split_col="dataset_split")

    out13 = base / "outputs_m13"
    result = analyze_feature_views_train_only(
        train_views,
        train_df,
        y_train,
        out13,
        config=cfg,
        split_col="dataset_split",
    )

    out12 = base / "outputs_m12"
    out12.mkdir(parents=True, exist_ok=True)
    bundle_path = out13 / "feature_selection_bundle.json"
    if bundle_path.exists():
        (out12 / "feature_selection_bundle.json").write_text(bundle_path.read_text(encoding="utf-8"), encoding="utf-8")
    summary_path = out13 / "model_family_feature_manifests.csv"
    if summary_path.exists():
        pd.read_csv(summary_path).to_csv(out12 / "model_family_feature_manifests.csv", index=False)

    out14 = base / "outputs_m14"
    _run_interaction_smoke(out14)

    out15 = base / "outputs_m15"
    _run_models(df, out13 / "model_family_feature_manifests.csv", out15, m9_file if m9_file.exists() else None)

    final_summary = {
        "m10_rows": int(len(df)),
        "m10_train_rows": int((df["temporal_split"] == "train").sum()),
        "m10_val_rows": int((df["temporal_split"] == "val").sum()),
        "m10_test_rows": int((df["temporal_split"] == "test").sum()),
        "m13_views": sorted(result.selected_views.keys()),
        "outputs": {
            "m10": str(out10),
            "m11": str(out11),
            "m12": str(out12),
            "m13": str(out13),
            "m14": str(out14),
            "m15": str(out15),
        },
    }
    with open(base / "outputs_m15" / "m10_m15_run_summary.json", "w", encoding="utf-8") as fh:
        json.dump(final_summary, fh, indent=2)
    print(json.dumps(final_summary, indent=2))


if __name__ == "__main__":
    main()
