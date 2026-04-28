"""
m11_feature_analysis_guard — pre-flight guard for feature analysis.

Responsibilities:
  1. Verify that only TRAIN rows are present (no val/test contamination).
  2. Validate that each feature view stays within family-specific dimension caps.
  3. Decide per-view whether SHAP is computationally feasible.
  4. Run under a hard process-level watchdog so runaway analysis cannot block the pipeline.

Inputs : feature_views dict[str → DataFrame | ndarray], metadata DataFrame, split_col
Outputs: feature_analysis_runtime_report.json
         feature_family_guard_report.csv
         assumption_audit.csv
"""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
import queue
import time
import traceback
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

log = logging.getLogger("m11_guard")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

DEFAULT_WATCHDOG_SECS  = 300.0
DEFAULT_MEMORY_LIMIT_MB = 8192.0
MI_CHUNK_SIZE          = 128
VIF_CHUNK_SIZE         = 32


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FeatureFamilyCap:
    max_features: int
    shap_disable_threshold: int


@dataclass
class FeatureAnalysisConfig:
    watchdog_seconds:  float = DEFAULT_WATCHDOG_SECS
    memory_limit_mb:   float = DEFAULT_MEMORY_LIMIT_MB
    mi_chunk_size:     int   = MI_CHUNK_SIZE
    vif_chunk_size:    int   = VIF_CHUNK_SIZE
    family_caps: dict[str, FeatureFamilyCap] = field(
        default_factory=lambda: {
            "deep_dense_view":           FeatureFamilyCap(4096,  512),
            "tree_tabular_view":         FeatureFamilyCap(1024,  256),
            "sparse_fp_view":            FeatureFamilyCap(4096,  128),
            "hybrid_view":               FeatureFamilyCap(2048,  256),
            "linear_view":               FeatureFamilyCap(256,   128),
            # New views added in pipeline revision
            "trust_generalization_view": FeatureFamilyCap(128,    64),
            "gnn_embedding_view":        FeatureFamilyCap(256,   128),
        }
    )


@dataclass
class FeatureAnalysisReport:
    status:             str
    train_only_passed:  bool
    elapsed_s:          float
    peak_memory_mb:     float
    skipped_steps:      list[str]          = field(default_factory=list)
    warnings:           list[str]          = field(default_factory=list)
    family_summaries:   list[dict[str, Any]] = field(default_factory=list)
    contamination_flags: list[str]         = field(default_factory=list)

    def save(self, out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / "feature_analysis_runtime_report.json"
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)
        return path


# ---------------------------------------------------------------------------
# Internal utilities
# ---------------------------------------------------------------------------

def _peak_memory_mb() -> float:
    try:
        import resource
        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# Public helpers (used by m13)
# ---------------------------------------------------------------------------

def _hard_timeout_target(
    result_queue: "mp.Queue",
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> None:
    try:
        result_queue.put(("ok", fn(*args, **kwargs)))
    except Exception:
        result_queue.put(("err", traceback.format_exc()))


def hard_timeout_run(
    fn: Callable[..., Any],
    timeout_seconds: float,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run *fn* in a spawned subprocess; raise TimeoutError if it exceeds the budget."""
    ctx = mp.get_context("spawn")

    try:
        result_queue: mp.Queue = ctx.Queue(maxsize=1)
    except PermissionError:
        log.warning(
            "Watchdog subprocess transport unavailable on this host; "
            "running feature analysis inline without a hard timeout."
        )
        return fn(*args, **kwargs)

    proc = ctx.Process(
        target=_hard_timeout_target,
        args=(result_queue, fn, args, kwargs),
        daemon=True,
    )
    try:
        proc.start()
    except (PermissionError, AttributeError, OSError):
        log.warning(
            "Watchdog subprocess could not start on this host; "
            "running feature analysis inline without a hard timeout."
        )
        return fn(*args, **kwargs)
    proc.join(timeout=timeout_seconds)

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=5.0)
        if proc.is_alive():
            proc.kill()
            proc.join()
        raise TimeoutError(
            f"Feature analysis exceeded watchdog limit of {timeout_seconds:.1f}s"
        )

    try:
        status, payload = result_queue.get_nowait()
    except queue.Empty as exc:
        raise RuntimeError(
            "Feature-analysis subprocess exited without returning a result"
        ) from exc

    if status == "err":
        raise RuntimeError(payload)
    return payload


def validate_train_only_metadata(
    metadata: pd.DataFrame,
    split_col: str = "dataset_split",
) -> list[str]:
    """Return list of contamination flag strings; empty list → clean."""
    flags: list[str] = []
    if split_col in metadata.columns:
        bad = metadata[metadata[split_col].astype(str).str.lower() != "train"]
        if not bad.empty:
            flags.append(f"non_train_rows_present_in_{split_col}")
    for col in ["temporal_split", "scaffold_split"]:
        if col in metadata.columns:
            values = set(metadata[col].dropna().astype(str).str.lower())
            if any(v in {"val", "validation", "test"} for v in values):
                flags.append(f"non_train_{col}_rows_present")
    return flags


def shap_disabled_for_family(
    view_name: str,
    n_features: int,
    config: Optional[FeatureAnalysisConfig] = None,
) -> bool:
    cfg = config or FeatureAnalysisConfig()
    cap = cfg.family_caps.get(view_name)
    return False if cap is None else n_features > cap.shap_disable_threshold


def validate_feature_space(
    feature_views: dict[str, "pd.DataFrame | np.ndarray"],
    config: Optional[FeatureAnalysisConfig] = None,
) -> list[dict[str, Any]]:
    """Check each view against its family cap; raise AssertionError on violation."""
    cfg       = config or FeatureAnalysisConfig()
    summaries: list[dict[str, Any]] = []

    for view_name, view in feature_views.items():
        if isinstance(view, pd.DataFrame):
            n_rows, n_features = view.shape
            memory_mb = float(view.memory_usage(deep=True).sum() / (1024 ** 2))
        else:
            arr = np.asarray(view)
            if arr.ndim != 2:
                raise AssertionError(
                    f"{view_name} must be 2D, got shape {arr.shape}"
                )
            n_rows, n_features = arr.shape
            memory_mb = float(arr.nbytes / (1024 ** 2))

        cap    = cfg.family_caps.get(view_name)
        status = "ok"
        if cap is not None and n_features > cap.max_features:
            status = "exceeds_cap"

        summaries.append({
            "view_name":    view_name,
            "n_rows":       int(n_rows),
            "n_features":   int(n_features),
            "memory_mb":    round(memory_mb, 3),
            "max_features": None if cap is None else cap.max_features,
            "shap_disabled": shap_disabled_for_family(view_name, n_features, cfg),
            "status":       status,
        })

        if cap is not None and n_features > cap.max_features:
            raise AssertionError(
                f"{view_name} has {n_features} features, exceeds cap {cap.max_features}"
            )

    return summaries


# ---------------------------------------------------------------------------
# Chunked statistical helpers (imported by m13)
# ---------------------------------------------------------------------------

def chunked_mutual_information(
    X: np.ndarray,
    y: np.ndarray,
    chunk_size: int = MI_CHUNK_SIZE,
) -> np.ndarray:
    from sklearn.feature_selection import mutual_info_regression
    scores = np.zeros(X.shape[1], dtype=np.float32)
    for start in range(0, X.shape[1], chunk_size):
        stop = min(start + chunk_size, X.shape[1])
        scores[start:stop] = mutual_info_regression(
            X[:, start:stop], y, random_state=42
        ).astype(np.float32)
    return scores


def chunked_vif(
    X: np.ndarray,
    chunk_size: int = VIF_CHUNK_SIZE,
) -> np.ndarray:
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    out = np.full(X.shape[1], np.nan, dtype=np.float32)
    for start in range(0, X.shape[1], chunk_size):
        stop  = min(start + chunk_size, X.shape[1])
        block = np.asarray(X[:, start:stop], dtype=np.float64)
        if block.shape[1] == 0:
            continue
        col_std = np.std(block, axis=0)
        block_aug = np.hstack(
            [block, np.ones((block.shape[0], 1), dtype=np.float64)]
        )
        for local_idx in range(stop - start):
            if not np.isfinite(col_std[local_idx]) or col_std[local_idx] <= 1e-12:
                out[start + local_idx] = np.nan
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)
                    vif_value = float(variance_inflation_factor(block_aug, local_idx))
                out[start + local_idx] = vif_value if np.isfinite(vif_value) else np.nan
            except Exception:
                out[start + local_idx] = np.nan
    return out


# ---------------------------------------------------------------------------
# Main guard entry point
# ---------------------------------------------------------------------------

def guard_feature_analysis(
    feature_views: "dict[str, pd.DataFrame | np.ndarray]",
    metadata: pd.DataFrame,
    out_dir: str | Path,
    config: Optional[FeatureAnalysisConfig] = None,
    split_col: str = "dataset_split",
) -> FeatureAnalysisReport:
    """Run all pre-flight checks.

    Raises RuntimeError if contamination is detected (non-train rows present).
    Raises AssertionError if any view exceeds its feature-family cap.

    Writes:
        feature_analysis_runtime_report.json
        feature_family_guard_report.csv
        assumption_audit.csv
    """
    cfg   = config or FeatureAnalysisConfig()
    t0    = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    contamination_flags = validate_train_only_metadata(metadata, split_col=split_col)
    if contamination_flags:
        report = FeatureAnalysisReport(
            status="contaminated",
            train_only_passed=False,
            elapsed_s=round(time.time() - t0, 3),
            peak_memory_mb=_peak_memory_mb(),
            contamination_flags=contamination_flags,
        )
        report.save(out_dir)
        pd.DataFrame(
            [{"reason": f} for f in contamination_flags]
        ).to_csv(out_dir / "feature_analysis_guard_failures.csv", index=False)
        raise RuntimeError("Train-only guard failed: " + ", ".join(contamination_flags))

    family_summaries = validate_feature_space(feature_views, cfg)
    pd.DataFrame(family_summaries).to_csv(
        out_dir / "feature_family_guard_report.csv", index=False
    )

    skipped = [
        f"{row['view_name']}:shap_disabled_by_feature_count"
        for row in family_summaries
        if row["shap_disabled"]
    ]

    report = FeatureAnalysisReport(
        status="ok",
        train_only_passed=True,
        elapsed_s=round(time.time() - t0, 3),
        peak_memory_mb=_peak_memory_mb(),
        skipped_steps=skipped,
        family_summaries=family_summaries,
    )
    report.save(out_dir)

    pd.DataFrame([{
        "assumption": (
            "feature_analysis_used_training_rows_only_and_family_specific_caps; "
            "trust_generalization_view_cap=128; gnn_embedding_view_cap=256"
        ),
        "module": "m11_guard",
    }]).to_csv(out_dir / "assumption_audit.csv", index=False)

    return report
