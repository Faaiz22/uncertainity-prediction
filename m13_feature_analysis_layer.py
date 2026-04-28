"""
m13_feature_analysis_layer — train-only feature analysis driving selection manifests.

Inputs : feature_views dict[str → pd.DataFrame]  (TRAIN rows only)
          metadata_train pd.DataFrame
          y_train np.ndarray | pd.Series
Outputs: per-view:
           {view}/{view}_combined_scores.csv
           {view}/{view}_vif_scores.csv
           {view}/{view}_selected_features.parquet
           {view}/{view}_selection_manifest.json
         feature_selection_bundle.json
         feature_analysis_runtime_by_view.csv
         model_family_feature_manifests.csv
         feature_analysis_summary.json
         selection_audit.csv
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import ElasticNet

from m11_feature_analysis_guard import (
    FeatureAnalysisConfig,
    FeatureAnalysisReport,
    chunked_mutual_information,
    chunked_vif,
    guard_feature_analysis,
    hard_timeout_run,
    shap_disabled_for_family,
)
from m12_feature_selection_layer import (
    FeatureSelectionBundle,
    build_family_manifest,
    save_bundle,
    save_manifest,
)

log = logging.getLogger("m13_feature_analysis")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

LOW_VARIANCE_EPS = 1e-12


# ---------------------------------------------------------------------------
# Feature taxonomy helpers — extended for new feature families
# ---------------------------------------------------------------------------

def _infer_feature_family(name: str) -> str:
    t = str(name)
    if t.startswith("fp_"):                           return "sparse_fingerprint"
    if t.startswith(("physchem_", "desc_", "tab_")): return "tabular"
    if t.startswith(("prot_", "protein_", "esm_", "struct_")): return "protein_summary"
    if t.startswith(("unc_", "uncertainty_", "triage_", "missing_")): return "uncertainty_or_missingness"
    if t.startswith(("interaction_", "attn_")):       return "interaction_summary"
    if t.startswith(("trust_", "density_")):          return "trust_generalization"   # NEW
    if t.startswith("gnn_"):                          return "gnn_embedding"           # NEW
    if t.startswith(("scaffold_", "cliff_")):         return "structural_context"      # NEW
    if t.startswith(("kinase_meta_", "family_")):     return "kinase_metadata"         # NEW
    return "other"


def _infer_source_module(name: str) -> str:
    t = str(name)
    if t.startswith(("fp_", "physchem_", "desc_", "scaffold_", "cliff_")): return "m9"
    if t.startswith(("prot_", "esm_", "struct_")):    return "m5"
    if t.startswith(("interaction_", "attn_")):        return "m14"
    if t.startswith(("unc_", "triage_", "missing_")): return "m8"
    if t.startswith(("trust_", "density_")):           return "m3"
    if t.startswith("gnn_"):                           return "m_gnn"   # NEW
    if t.startswith(("kinase_meta_", "family_")):      return "m4"      # NEW
    return "unknown"


# Default model family → view mappings (mirrors model_registry).
_VIEW_TO_MODELS: dict[str, list[str]] = {
    "deep_dense_view":           ["neural_routed_multitask"],
    "tree_tabular_view":         ["random_forest", "xgboost"],
    "sparse_fp_view":            ["random_forest"],
    "linear_view":               ["linear_baseline"],
    "hybrid_view":               ["neural_routed_multitask", "random_forest"],
    "trust_generalization_view": ["random_forest", "xgboost"],
    "gnn_embedding_view":        ["random_forest", "neural_routed_multitask"],
}


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class FeatureAnalysisResult:
    selected_views: dict[str, pd.DataFrame]
    manifests:      dict[str, Any]
    summary:        dict[str, Any]


# ---------------------------------------------------------------------------
# Per-view inner analysis (runs inside spawned subprocess via hard_timeout_run)
# ---------------------------------------------------------------------------

def _group_floor_indices(
    feature_names: list[str],
    scores:        np.ndarray,
    base_indices:  list[int],
    floor:         int = 3,
) -> tuple[list[int], dict[str, Any], list[str]]:
    selected = set(base_indices)
    reasons  = ["score_selected" if i in selected else "masked" for i in range(len(feature_names))]
    stats: dict[str, Any] = {}
    for family in sorted({_infer_feature_family(n) for n in feature_names}):
        members = [i for i, n in enumerate(feature_names) if _infer_feature_family(n) == family]
        if not members:
            continue
        chosen       = [i for i in members if i in selected]
        floor_applied = False
        if len(chosen) < min(floor, len(members)):
            for idx in sorted(members, key=lambda i: scores[i], reverse=True):
                selected.add(idx)
                reasons[idx] = "group_floor"
                chosen = [i for i in members if i in selected]
                floor_applied = True
                if len(chosen) >= min(floor, len(members)):
                    break
        stats[family] = {
            "total":         len(members),
            "selected":      len([i for i in members if i in selected]),
            "floor_applied": floor_applied,
        }
    return sorted(selected), stats, reasons


def _compute_shap_scores(
    X:         np.ndarray,
    y:         np.ndarray,
    estimator,
    view_name: str,
    config:    FeatureAnalysisConfig,
) -> np.ndarray:
    if shap_disabled_for_family(view_name, X.shape[1], config):
        return np.full(X.shape[1], np.nan, dtype=np.float32)
    try:
        import shap  # type: ignore
        n_sample = min(len(X), 256)
        if hasattr(estimator, "feature_importances_"):
            explainer = shap.TreeExplainer(estimator)
            values    = explainer.shap_values(X[:n_sample])
        else:
            explainer = shap.LinearExplainer(estimator, X[:n_sample])
            values    = explainer.shap_values(X[:n_sample])
        values = np.asarray(values)
        if values.ndim == 3:
            values = values[0]
        return np.abs(values).mean(axis=0).astype(np.float32)
    except Exception:
        return np.full(X.shape[1], np.nan, dtype=np.float32)


def _sanitize_feature_matrix(
    numeric_df: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    X = numeric_df.to_numpy(dtype=np.float32, copy=True)
    nonfinite_mask = ~np.isfinite(X)
    if nonfinite_mask.any():
        X[nonfinite_mask] = np.nan

    col_missing_fraction = np.isnan(X).mean(axis=0).astype(np.float32)
    col_std = np.nanstd(X.astype(np.float64), axis=0)
    low_variance_mask = np.isnan(col_std) | (col_std <= LOW_VARIANCE_EPS)
    finite_fill = np.nanmedian(X.astype(np.float64), axis=0)
    finite_fill = np.where(np.isfinite(finite_fill), finite_fill, 0.0).astype(np.float32)

    if np.isnan(X).any():
        fill_idx = np.where(np.isnan(X))
        X[fill_idx] = finite_fill[fill_idx[1]]

    return X, {
        "missing_fraction": col_missing_fraction,
        "low_variance_mask": low_variance_mask.astype(bool),
        "nonfinite_count": nonfinite_mask.sum(axis=0).astype(np.int32),
        "std": np.nan_to_num(col_std, nan=0.0).astype(np.float32),
    }


def _safe_redundancy_penalty(
    X: np.ndarray,
    low_variance_mask: np.ndarray,
) -> np.ndarray:
    n_features = X.shape[1]
    if n_features <= 1:
        return np.zeros(n_features, dtype=np.float32)

    valid_mask = ~low_variance_mask
    if valid_mask.sum() <= 1:
        return np.zeros(n_features, dtype=np.float32)

    corr = np.eye(n_features, dtype=np.float32)
    valid_X = X[:, valid_mask].astype(np.float64, copy=False)
    valid_corr = np.abs(np.corrcoef(valid_X, rowvar=False))
    valid_corr = np.nan_to_num(valid_corr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    corr[np.ix_(valid_mask, valid_mask)] = valid_corr

    penalty = np.zeros(n_features, dtype=np.float32)
    adjusted = corr - np.eye(n_features, dtype=np.float32)
    if valid_mask.sum() > 1:
        penalty[valid_mask] = adjusted[np.ix_(valid_mask, valid_mask)].mean(axis=0).astype(np.float32)
    return penalty


def _analyze_view_inner(
    view_name:    str,
    view_df:      pd.DataFrame,
    y:            np.ndarray,
    out_dir_str:  str,
    config:       FeatureAnalysisConfig,
) -> dict[str, Any]:
    out_dir     = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)
    numeric_df  = view_df.select_dtypes(include=[np.number]).copy()
    feature_names = numeric_df.columns.tolist()
    X, diagnostics = _sanitize_feature_matrix(numeric_df)
    low_variance_mask = diagnostics["low_variance_mask"]

    mi          = chunked_mutual_information(X, y, chunk_size=config.mi_chunk_size)
    elastic     = ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000, random_state=42)
    elastic.fit(X, y)
    lasso_score = np.abs(elastic.coef_).astype(np.float32)
    tree        = ExtraTreesRegressor(n_estimators=200, random_state=42, n_jobs=1)
    tree.fit(X, y)
    tree_score  = np.asarray(tree.feature_importances_, dtype=np.float32)
    vif         = (
        chunked_vif(X, chunk_size=config.vif_chunk_size)
        if X.shape[1] <= 512
        else np.full(X.shape[1], np.nan, dtype=np.float32)
    )
    vif[low_variance_mask] = np.nan
    redundancy_penalty = _safe_redundancy_penalty(X, low_variance_mask)
    sparsity   = (X == 0).mean(axis=0).astype(np.float32)
    estimator_for_shap = (
        tree if ("tree" in view_name or "fp" in view_name or "gnn" in view_name)
        else elastic
    )
    shap_scores = _compute_shap_scores(X, y, estimator_for_shap, view_name, config)

    def _norm(arr: np.ndarray) -> np.ndarray:
        arr     = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        max_val = float(np.max(arr)) if arr.size else 0.0
        return arr / (max_val + 1e-8) if max_val > 0 else np.zeros_like(arr)

    fp_or_sparse = view_name in {"sparse_fp_view", "gnn_embedding_view"}
    combined = (
        0.30 * _norm(mi)
        + 0.20 * _norm(lasso_score)
        + 0.25 * _norm(tree_score)
        + 0.10 * _norm(np.nan_to_num(shap_scores, nan=0.0))
        + 0.05 * _norm(sparsity if fp_or_sparse else 1.0 - sparsity)
        - 0.10 * _norm(redundancy_penalty)
    )

    min_keep      = min(max(12, X.shape[1] // 10), X.shape[1])
    candidate_idx = np.argsort(combined)[-min_keep:].tolist()
    selected_idx, group_stats, reason_labels = _group_floor_indices(
        feature_names, combined, candidate_idx, floor=3
    )

    score_df = pd.DataFrame({
        "feature_name":      feature_names,
        "mutual_information": mi,
        "lasso_score":       lasso_score,
        "tree_score":        tree_score,
        "shap_score":        shap_scores,
        "redundancy_penalty": redundancy_penalty,
        "combined_score":    combined,
        "selected":          [int(i in set(selected_idx)) for i in range(len(feature_names))],
        "missing_fraction":  diagnostics["missing_fraction"],
        "std_dev":           diagnostics["std"],
        "nonfinite_count":   diagnostics["nonfinite_count"],
        "low_variance_flag": low_variance_mask.astype(int),
        "feature_family":    [_infer_feature_family(n) for n in feature_names],
        "source_module":     [_infer_source_module(n)  for n in feature_names],
        "selection_reason":  reason_labels,
    })
    score_df.to_csv(out_dir / f"{view_name}_combined_scores.csv", index=False)
    pd.DataFrame({
        "feature_name": feature_names,
        "vif": vif,
        "low_variance_flag": low_variance_mask.astype(int),
        "nonfinite_count": diagnostics["nonfinite_count"],
    }).to_csv(
        out_dir / f"{view_name}_vif_scores.csv", index=False
    )

    return {
        "selected_indices": selected_idx,
        "feature_names":    feature_names,
        "feature_families": score_df["feature_family"].tolist(),
        "source_modules":   score_df["source_module"].tolist(),
        "selection_reasons": score_df["selection_reason"].tolist(),
        "group_stats":      group_stats,
        "shap_disabled":    shap_disabled_for_family(view_name, X.shape[1], config),
        "n_features":       int(X.shape[1]),
        "n_selected":       int(len(selected_idx)),
        "n_low_variance_features": int(low_variance_mask.sum()),
        "n_nonfinite_touched_features": int((diagnostics["nonfinite_count"] > 0).sum()),
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def analyze_feature_views_train_only(
    feature_views:   dict[str, pd.DataFrame],
    metadata_train:  pd.DataFrame,
    y_train:         "pd.Series | np.ndarray",
    out_dir:         str | Path,
    config:          Optional[FeatureAnalysisConfig] = None,
    split_col:       str = "dataset_split",
) -> FeatureAnalysisResult:
    """Run train-only MI + LASSO + tree + SHAP feature selection for every view.

    Raises RuntimeError if the train-only guard fails (contaminated metadata).
    Raises TimeoutError if any single view exceeds the watchdog budget.

    All analysis is performed exclusively on training rows. Selection manifests are
    written as versioned JSON files so that masks can be replayed deterministically.

    Writes (see module docstring for full list).
    """
    cfg     = config or FeatureAnalysisConfig()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    guard_report = guard_feature_analysis(
        feature_views, metadata_train, out_dir, config=cfg, split_col=split_col
    )

    y = np.asarray(y_train, dtype=np.float32)
    if y.shape[0] != len(metadata_train):
        raise ValueError("y_train length does not match metadata_train rows")

    manifests:      dict[str, Any]          = {}
    selected_views: dict[str, pd.DataFrame] = {}
    runtime_rows:   list[dict[str, Any]]    = []

    for view_name, view_df in feature_views.items():
        t0          = time.time()
        view_out    = out_dir / view_name
        view_out.mkdir(parents=True, exist_ok=True)

        analysis = hard_timeout_run(
            _analyze_view_inner, cfg.watchdog_seconds,
            view_name, view_df, y, str(view_out), cfg,
        )

        selected_idx  = analysis["selected_indices"]
        feature_names = analysis["feature_names"]
        sel_cols      = [feature_names[i] for i in selected_idx]
        sel_df        = view_df[sel_cols].copy()
        selected_views[view_name] = sel_df
        sel_df.to_parquet(view_out / f"{view_name}_selected_features.parquet", index=False)

        manifest = build_family_manifest(
            view_name=view_name,
            model_families=_VIEW_TO_MODELS.get(view_name, []),
            feature_names=feature_names,
            selected_indices=selected_idx,
            feature_families=analysis["feature_families"],
            source_modules=analysis["source_modules"],
            selection_reasons=analysis["selection_reasons"],
            group_selection_stats=analysis["group_stats"],
            selection_method="train_only_family_aware_mi_lasso_tree_shap",
        )
        save_manifest(manifest, view_out / f"{view_name}_selection_manifest.json")
        manifests[view_name] = manifest

        runtime_rows.append({
            "view_name":   view_name,
            "elapsed_s":   round(time.time() - t0, 3),
            "n_features":  analysis["n_features"],
            "n_selected":  analysis["n_selected"],
            "shap_disabled": analysis["shap_disabled"],
        })

    bundle = FeatureSelectionBundle(manifests=manifests)
    save_bundle(bundle, out_dir / "feature_selection_bundle.json")

    pd.DataFrame(runtime_rows).to_csv(
        out_dir / "feature_analysis_runtime_by_view.csv", index=False
    )

    mf_rows = []
    for view_name, manifest in manifests.items():
        for fam in manifest.model_families:
            mf_rows.append({
                "model_family":         fam,
                "view_name":            view_name,
                "manifest_path":        str(
                    (out_dir / view_name / f"{view_name}_selection_manifest.json").resolve()
                ),
                "n_selected_features":  len(manifest.selected_feature_names),
                "reversible_mask_version": manifest.reversible_mask_version,
            })
    pd.DataFrame(mf_rows).to_csv(
        out_dir / "model_family_feature_manifests.csv", index=False
    )

    summary = {
        "status":                  "ok",
        "views_analyzed":          list(feature_views),
        "guard_status":            guard_report.status,
        "selected_feature_counts": {
            name: len(m.selected_feature_names) for name, m in manifests.items()
        },
    }
    with open(out_dir / "feature_analysis_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    pd.DataFrame([{
        "assumption": (
            "feature_analysis_used_training_rows_only; "
            "new_families_trust_generalization_gnn_embedding_routed_through_same_pipeline; "
            "group_floor_ensures_minimum_3_features_per_family"
        ),
        "module": "m13_feature_analysis",
    }]).to_csv(out_dir / "selection_audit.csv", index=False)

    return FeatureAnalysisResult(
        selected_views=selected_views,
        manifests=manifests,
        summary=summary,
    )
