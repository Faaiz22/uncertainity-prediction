from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uncertainty_schema import DataPointUncertainty

try:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    HAS_RDKIT = True
except Exception:
    Chem = None
    MurckoScaffold = None
    HAS_RDKIT = False


DEFAULT_TABLE_PATH = Path("outputs_m10") / "final_training_table_temporal.parquet"
FALLBACK_TABLE_PATH = Path("outputs_m8") / "final_training_table.parquet"


@dataclass
class SurrogateDataBundle:
    frame: pd.DataFrame
    benchmark_frame: pd.DataFrame
    deployment_frame: pd.DataFrame
    summary: dict[str, Any]


def load_training_table(table_path: str | Path = DEFAULT_TABLE_PATH) -> pd.DataFrame:
    path = Path(table_path)
    if not path.exists() and path == DEFAULT_TABLE_PATH and FALLBACK_TABLE_PATH.exists():
        path = FALLBACK_TABLE_PATH
    if not path.exists():
        raise FileNotFoundError(f"Missing training table: {path}")
    return pd.read_parquet(path)


def _clip01(value: Any, default: float = 0.5) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(val):
        return default
    return float(np.clip(val, 0.0, 1.0))


def _coalesce_text(series: pd.Series) -> str:
    values = [str(v).strip() for v in series if str(v).strip() and str(v).strip().lower() != "nan"]
    return values[0] if values else ""


def _safe_weighted_mean(values: pd.Series, weights: pd.Series, default: float = np.nan) -> float:
    vals = pd.to_numeric(values, errors="coerce")
    wts = pd.to_numeric(weights, errors="coerce").fillna(0.0)
    mask = vals.notna() & wts.gt(0)
    if mask.any():
        return float(np.average(vals[mask], weights=wts[mask]))
    vals = vals.dropna()
    if not vals.empty:
        return float(vals.mean())
    return float(default)


def _safe_mean(values: pd.Series, default: float = np.nan) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    return float(vals.mean()) if not vals.empty else float(default)


def _safe_max(values: pd.Series, default: float = np.nan) -> float:
    vals = pd.to_numeric(values, errors="coerce").dropna()
    return float(vals.max()) if not vals.empty else float(default)


def _scaffold_from_smiles(smiles: str) -> str:
    text = str(smiles).strip()
    if not text:
        return "missing"
    if HAS_RDKIT and Chem is not None and MurckoScaffold is not None:
        mol = Chem.MolFromSmiles(text)
        if mol is not None:
            try:
                scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
                return scaffold or "acyclic"
            except Exception:
                pass
    return "".join(ch for ch in text if ch.isalpha())[:24] or text[:24]


def _aggregate_duplicate_measurements(df: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["canonical_smiles", "uniprot_id"]
    if "soft_activity_label" not in df.columns:
        df["soft_activity_label"] = np.where(
            df["activity_label"].eq("active"),
            1.0,
            np.where(df["activity_label"].eq("inactive"), 0.0, 0.5),
        )

    def _reduce(group: pd.DataFrame) -> pd.Series:
        reg_weight = pd.to_numeric(group["regression_train_weight"], errors="coerce").fillna(1.0)
        clf_weight = pd.to_numeric(group["classification_train_weight"], errors="coerce").fillna(0.0)
        soft_label = _safe_weighted_mean(group["soft_activity_label"], reg_weight.clip(lower=1e-6), default=0.5)
        uncertainty = _safe_weighted_mean(
            group["uncertainty_overall"],
            1.0 / reg_weight.clip(lower=1e-3),
            default=_safe_mean(group["uncertainty_overall"], default=0.5),
        )
        split_values = group["temporal_split"].astype(str).str.lower()
        split_priority = ["test", "val", "train", "year_unknown"]
        split = next((name for name in split_priority if split_values.eq(name).any()), "train")
        label = "active" if soft_label >= 0.65 else ("inactive" if soft_label <= 0.35 else "ambiguous")
        return pd.Series(
            {
                "canonical_smiles": _coalesce_text(group["canonical_smiles"]),
                "inchikey": _coalesce_text(group.get("inchikey", pd.Series(dtype=object))),
                "uniprot_id": _coalesce_text(group.get("uniprot_id", pd.Series(dtype=object))),
                "temporal_split": split,
                "regression_target": _safe_weighted_mean(group["regression_target"], reg_weight, default=np.nan),
                "activity_label": label,
                "activity_binary": int(soft_label >= 0.5),
                "soft_activity_label": soft_label,
                "classification_is_confident": int(label in {"active", "inactive"}),
                "uncertainty_overall": uncertainty,
                "regression_train_weight": float(reg_weight.sum()),
                "classification_train_weight": float(clf_weight.sum()),
                "kinase_support": int(group.shape[0]),
                "neighbor_density": _safe_mean(group.get("neighbor_density", pd.Series(dtype=float)), default=np.nan),
                "triage_tier": _coalesce_text(group.get("triage_tier", pd.Series(dtype=object))) or "medium",
                "label_noise_proxy": _safe_mean(group.get("label_noise_proxy", pd.Series(dtype=float)), default=np.nan),
            }
        )

    rows = []
    for _, group in df.groupby(group_cols, dropna=False, sort=False):
        rows.append(_reduce(group))
    return pd.DataFrame(rows).reset_index(drop=True)


def prepare_surrogate_training_frame(
    table_path: str | Path = DEFAULT_TABLE_PATH,
) -> SurrogateDataBundle:
    df = load_training_table(table_path).copy()

    required = ["canonical_smiles", "regression_target", "activity_label"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Training table missing required columns: {missing}")

    df["canonical_smiles"] = df["canonical_smiles"].astype(str).str.strip()
    df = df[df["canonical_smiles"].ne("")].copy()
    df["regression_target"] = pd.to_numeric(df["regression_target"], errors="coerce")
    df = df[df["regression_target"].notna()].copy()

    if "soft_activity_label" not in df.columns:
        if "soft_activity_label" in df.columns:
            pass
        else:
            df["soft_activity_label"] = np.where(
                df["activity_label"].astype(str).str.lower().eq("active"),
                1.0,
                np.where(df["activity_label"].astype(str).str.lower().eq("inactive"), 0.0, 0.5),
            )
    df["soft_activity_label"] = pd.to_numeric(df["soft_activity_label"], errors="coerce").fillna(0.5).clip(0.0, 1.0)

    df["activity_label"] = df["activity_label"].astype(str).str.lower().fillna("ambiguous")
    df["activity_binary"] = (df["soft_activity_label"] >= 0.5).astype(int)
    df["classification_is_confident"] = df["activity_label"].isin(["active", "inactive"]).astype(int)

    if "temporal_split" not in df.columns:
        df["temporal_split"] = "train"
    df["temporal_split"] = df["temporal_split"].astype(str).str.lower()
    if "uncertainty_overall" not in df.columns:
        df["uncertainty_overall"] = 0.5
    df["uncertainty_overall"] = pd.to_numeric(df["uncertainty_overall"], errors="coerce").fillna(0.5).clip(0.0, 1.0)
    if "regression_train_weight" not in df.columns:
        df["regression_train_weight"] = 1.0
    if "classification_train_weight" not in df.columns:
        df["classification_train_weight"] = 1.0
    df["regression_train_weight"] = pd.to_numeric(df["regression_train_weight"], errors="coerce").fillna(1.0).clip(lower=0.01)
    df["classification_train_weight"] = pd.to_numeric(df["classification_train_weight"], errors="coerce").fillna(1.0).clip(lower=0.0)

    if "label_noise_proxy" not in df.columns:
        df["label_noise_proxy"] = np.nan
    if "inchikey" not in df.columns:
        df["inchikey"] = ""
    if "uniprot_id" not in df.columns:
        df["uniprot_id"] = "unknown_kinase"
    if "kinase_support" not in df.columns:
        df["kinase_support"] = 1
    if "neighbor_density" not in df.columns:
        df["neighbor_density"] = np.nan
    if "triage_tier" not in df.columns:
        df["triage_tier"] = "medium"

    df["scaffold_id"] = df["canonical_smiles"].map(_scaffold_from_smiles)
    df["benchmark_role"] = "scientific_benchmark"
    df["deployment_role"] = "ligand_only_serving"

    frame = _aggregate_duplicate_measurements(df)
    frame["activity_binary"] = (frame["soft_activity_label"] >= 0.5).astype(int)
    frame["classification_is_confident"] = (
        frame["activity_label"].isin(["active", "inactive"]) | frame["soft_activity_label"].sub(0.5).abs().ge(0.15)
    ).astype(int)
    frame["soft_activity_margin"] = frame["soft_activity_label"].sub(0.5).abs() * 2.0
    frame["sample_quality"] = 1.0 - frame["uncertainty_overall"].clip(0.0, 1.0)
    frame["scaffold_id"] = frame["canonical_smiles"].map(_scaffold_from_smiles)
    frame["classification_target_soft"] = frame["soft_activity_label"]
    frame["classification_target_hard"] = frame["activity_binary"]
    frame["regression_eval_cohort"] = np.where(frame["temporal_split"].eq("train"), "train", "holdout")
    frame["classification_eval_cohort"] = np.where(frame["classification_is_confident"].eq(1), "eligible", "ambiguous")

    benchmark_frame = df.copy().reset_index(drop=True)
    benchmark_frame["benchmark_role"] = "cross_kinase_science"
    benchmark_frame["scaffold_id"] = benchmark_frame["canonical_smiles"].map(_scaffold_from_smiles)

    deployment_frame = frame.copy().reset_index(drop=True)
    deployment_frame["deployment_role"] = "ligand_only_serving"

    summary = {
        "n_rows": int(len(frame)),
        "n_unique_smiles": int(frame["canonical_smiles"].nunique()),
        "n_unique_scaffolds": int(frame["scaffold_id"].nunique()),
        "split_counts": frame["temporal_split"].value_counts(dropna=False).to_dict(),
        "activity_counts": frame["activity_label"].value_counts(dropna=False).to_dict(),
        "benchmark_rows": int(len(benchmark_frame)),
        "deployment_rows": int(len(deployment_frame)),
        "n_unique_kinases": int(benchmark_frame["uniprot_id"].astype(str).nunique()),
        "mean_soft_label": float(frame["soft_activity_label"].mean()) if not frame.empty else float("nan"),
        "mean_uncertainty": float(frame["uncertainty_overall"].mean()) if not frame.empty else float("nan"),
    }
    return SurrogateDataBundle(
        frame=frame,
        benchmark_frame=benchmark_frame,
        deployment_frame=deployment_frame,
        summary=summary,
    )
