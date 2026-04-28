# CHANGES: Added activity_cliff_flag and nearest_cliff_neighbor_similarity (within-kinase
# Tanimoto to nearest pIC50-cliff neighbor); added replicate_cv and cv_unavailable flag.
# PRESERVED: SMILES standardization, InChIKey computation, unit conversion, aggregation weights,
# PAINS logic, censoring logic.

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize

from uncertainty_schema import (
    DataPointUncertainty,
    assay_context_to_uncertainty,
    attach_dpu_columns,
    censoring_fraction_to_uncertainty,
    measurement_relation_to_censoring_uncertainty,
    pic50_to_normalised_outlier_penalty,
    replicate_std_to_normalised_variance,
)

log = logging.getLogger("m2_normalization")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

UNIT_TO_NM = {"pm": 0.001, "nm": 1.0, "um": 1000.0, "μm": 1000.0, "µm": 1000.0, "mm": 1_000_000.0, "m": 1_000_000_000.0}
MANDATORY_FIELDS = ["uniprot_id", "canonical_smiles", "inchikey", "pIC50_mean", "pIC50_std", "n_measurements", "dpu_json"]

_UNCHARGER = rdMolStandardize.Uncharger()
_LARGEST = rdMolStandardize.LargestFragmentChooser()
_PAINS_PARAMS = FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
_PAINS_PARAMS.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
_PAINS = FilterCatalog(_PAINS_PARAMS)

# Thresholds for activity cliff detection.
_CLIFF_PIC50_DELTA = 1.5
_CLIFF_TANIMOTO_THRESHOLD = 0.0  # any similarity; we store the actual value
_FP_RADIUS = 2
_FP_BITS = 2048


def _safe_float(value: Any) -> float:
    try:
        return float(str(value).replace(",", "").strip())
    except (TypeError, ValueError):
        return float("nan")


def standardize_smiles(smiles: str) -> Optional[str]:
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = rdMolStandardize.Cleanup(mol)
        mol = _LARGEST.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def smiles_to_inchikey(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.InchiToInchiKey(Chem.MolToInchi(mol))
    except Exception:
        return None


def _convert_to_nm(value: Any, unit: str) -> Optional[float]:
    num = _safe_float(value)
    factor = UNIT_TO_NM.get((unit or "").strip().lower())
    if np.isnan(num) or num <= 0 or factor is None:
        return None
    return num * factor


def _bound_to_pic50(value_nm: float, relation: str) -> tuple[float, str]:
    pic50 = 9.0 - np.log10(value_nm)
    rel = (relation or "=").strip()
    if rel in {"<", "<="}:
        return pic50, "upper_bound"
    if rel in {">", ">="}:
        return pic50, "lower_bound"
    return pic50, "exact"


def _pains(canonical_smiles: str) -> tuple[int, float, str]:
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return 0, 1.0, ""
    match = _PAINS.GetFirstMatch(mol)
    if match is None:
        return 0, 1.0, ""
    return 1, 0.7, str(match.GetDescription())


def _morgan_fp(smiles: str):
    """Return Morgan fingerprint bit vector or None if SMILES is invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, _FP_RADIUS, _FP_BITS)


def _compute_activity_cliff_features(
    inchikey: str,
    pic50: float,
    smiles: str,
    kinase_group: pd.DataFrame,
) -> tuple[int, float]:
    """Compute activity cliff flag and nearest cliff neighbor similarity for one compound.

    An activity cliff pair requires:
      - Tanimoto similarity > 0 (any)
      - |pIC50_diff| >= _CLIFF_PIC50_DELTA (1.5 log units)

    Args:
        inchikey: The compound's InChIKey (used to exclude self).
        pic50: This compound's pIC50 value.
        smiles: Canonical SMILES for this compound.
        kinase_group: DataFrame of all normalized rows for the same kinase (columns:
            inchikey, pIC50_raw, canonical_smiles).

    Returns:
        (activity_cliff_flag, nearest_cliff_neighbor_similarity)
        flag = 1 if any cliff neighbor exists, else 0.
        similarity = Tanimoto to nearest cliff neighbor, or NaN if none.

    Writes: nothing (pure computation).
    Raises: nothing (returns 0, NaN on any failure).
    """
    query_fp = _morgan_fp(smiles)
    if query_fp is None:
        return 0, float("nan")

    best_sim = float("nan")
    cliff_flag = 0
    for _, nb_row in kinase_group.iterrows():
        if nb_row.get("inchikey") == inchikey:
            continue
        nb_pic50 = _safe_float(nb_row.get("pIC50_raw", nb_row.get("pIC50_mean")))
        if np.isnan(nb_pic50) or np.isnan(pic50):
            continue
        if abs(pic50 - nb_pic50) < _CLIFF_PIC50_DELTA:
            continue
        nb_fp = _morgan_fp(str(nb_row.get("canonical_smiles") or ""))
        if nb_fp is None:
            continue
        sim = float(DataStructs.TanimotoSimilarity(query_fp, nb_fp))
        if np.isnan(best_sim) or sim > best_sim:
            best_sim = sim
        cliff_flag = 1
    return cliff_flag, best_sim


def _normalize_record(row: pd.Series) -> dict[str, Any]:
    result = row.to_dict()
    result["normalization_status"] = "ok"
    result["reason_code"] = str(row.get("reason_code") or "")
    canonical = standardize_smiles(str(row.get("smiles_raw") or ""))
    if canonical is None:
        result["normalization_status"] = "invalid_smiles"
        result["reason_code"] = result["reason_code"] + "|invalid_smiles"
        return result
    inchikey = smiles_to_inchikey(canonical)
    if inchikey is None:
        result["normalization_status"] = "invalid_inchikey"
        result["reason_code"] = result["reason_code"] + "|invalid_inchikey"
        return result

    pchembl = _safe_float(row.get("pchembl_value"))
    relation = str(row.get("standard_relation") or "=").strip()
    if not np.isnan(pchembl):
        pic50_value = pchembl
        bound_type = "exact" if relation == "=" else "censored_from_pchembl"
        ic50_nm = 10 ** (9.0 - pchembl)
    else:
        ic50_nm = _convert_to_nm(row.get("ic50_value"), str(row.get("unit") or ""))
        if ic50_nm is None:
            result["normalization_status"] = "unit_conversion_failed"
            result["reason_code"] = result["reason_code"] + "|unit_conversion_failed"
            return result
        pic50_value, bound_type = _bound_to_pic50(ic50_nm, relation)

    pains_flag, pains_weight, pains_detail = _pains(canonical)
    dpu = DataPointUncertainty.from_json(row.get("dpu_json"))
    dpu.update(
        module="m2_normalization",
        note=f"normalized relation={relation} bound_type={bound_type}",
        assay_context_uncertainty=assay_context_to_uncertainty(
            str(row.get("assay_type") or "unknown"),
            atp_unknown=row.get("atp_concentration") in (None, "", "nan"),
            is_cell_based="cell" in str(row.get("assay_type") or "").lower(),
        ),
        censoring_uncertainty=max(dpu.censoring_uncertainty, measurement_relation_to_censoring_uncertainty(relation)),
        outlier_penalty=pic50_to_normalised_outlier_penalty(pic50_value),
        provenance={"assay_id": row.get("assay_id"), "normalization_status": "ok"},
    )
    result.update(
        {
            "canonical_smiles": canonical,
            "inchikey": inchikey,
            "ic50_nm": ic50_nm,
            "pIC50_raw": pic50_value,
            "pIC50_bound_type": bound_type,
            "pains_flag": pains_flag,
            "pains_weight": pains_weight,
            "pains_detail": pains_detail,
            "measurement_is_proxy": int(row.get("is_proxy_measurement", 0)),
            # Cliff placeholders; filled in _add_activity_cliff_features after group context available.
            "activity_cliff_flag": 0,
            "nearest_cliff_neighbor_similarity": float("nan"),
        }
    )
    attach_dpu_columns(result, dpu)
    return result


def _add_activity_cliff_features(valid_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-compound activity cliff features within each kinase group.

    Adds columns:
      - activity_cliff_flag (int 0/1)
      - nearest_cliff_neighbor_similarity (float, NaN if no cliff neighbor)

    Operates in-place on a copy; returns updated DataFrame.
    """
    df = valid_df.copy()
    cliff_flags = []
    cliff_sims = []
    # Build per-kinase group index once.
    for uid, group in df.groupby("uniprot_id", dropna=False):
        for idx, row in group.iterrows():
            flag, sim = _compute_activity_cliff_features(
                inchikey=str(row.get("inchikey") or ""),
                pic50=_safe_float(row.get("pIC50_raw")),
                smiles=str(row.get("canonical_smiles") or ""),
                kinase_group=group[["inchikey", "pIC50_raw", "canonical_smiles"]],
            )
            cliff_flags.append((idx, flag, sim))
            cliff_sims.append((idx, sim))
    for idx, flag, sim in cliff_flags:
        df.at[idx, "activity_cliff_flag"] = flag
        df.at[idx, "nearest_cliff_neighbor_similarity"] = sim
    return df


def _aggregate_group(group: pd.DataFrame) -> dict[str, Any]:
    first = group.iloc[0].to_dict()
    exact_values = pd.to_numeric(group.loc[group["pIC50_bound_type"] == "exact", "pIC50_raw"], errors="coerce").dropna()
    fallback_values = pd.to_numeric(group["pIC50_raw"], errors="coerce").dropna()
    values = exact_values if not exact_values.empty else fallback_values
    if len(values) == 0:
        raise ValueError("group has no usable pIC50 values")

    weights = []
    for _, row in group.iterrows():
        dpu = DataPointUncertainty.from_json(row.get("dpu_json"))
        weights.append(dpu.label_weight() * float(row.get("pains_weight", 1.0)))
    weights = np.asarray(weights[: len(values)], dtype=float)
    if len(weights) != len(values) or np.all(weights <= 0):
        weights = np.ones(len(values), dtype=float)

    mean = float(np.average(values, weights=weights))
    std = float(np.sqrt(np.average((values - mean) ** 2, weights=weights))) if len(values) > 1 else float("nan")

    # NEW: replicate coefficient of variation (cv = std/mean when n > 1).
    n_meas = int(len(group))
    if n_meas > 1 and not np.isnan(std) and abs(mean) > 1e-8:
        replicate_cv = float(std / abs(mean))
        cv_unavailable = 0
    else:
        replicate_cv = float("nan")
        cv_unavailable = 1

    dpu = DataPointUncertainty.from_json(group.iloc[0].get("dpu_json"))
    dpu.update(
        module="m2_normalization_aggregate",
        note=f"aggregated n={len(group)} exact={int((group['pIC50_bound_type'] == 'exact').sum())}",
        replicate_variance=replicate_std_to_normalised_variance(std),
        censoring_uncertainty=max(dpu.censoring_uncertainty, censoring_fraction_to_uncertainty(int((group["pIC50_bound_type"] != "exact").sum()), len(group))),
    )
    row = {
        "uniprot_id": first["uniprot_id"],
        "canonical_smiles": first["canonical_smiles"],
        "inchikey": first["inchikey"],
        "pIC50_mean": mean,
        "pIC50_std": std,
        "pIC50": mean,
        "n_measurements": n_meas,
        # NEW columns:
        "replicate_cv": replicate_cv,
        "cv_unavailable": cv_unavailable,
        "activity_cliff_flag": int(group["activity_cliff_flag"].max()),
        "nearest_cliff_neighbor_similarity": float(pd.to_numeric(group["nearest_cliff_neighbor_similarity"], errors="coerce").max()),
        # Existing aggregated columns:
        "ic50_nm": float(pd.to_numeric(group["ic50_nm"], errors="coerce").median()),
        "measurement_kinds_present": "|".join(sorted(set(group["measurement_kind"].astype(str)))),
        "bound_types_present": "|".join(sorted(set(group["pIC50_bound_type"].astype(str)))),
        "assay_type": "|".join(sorted(set(group["assay_type"].fillna("").astype(str)) - {""})),
        "assay_format": "|".join(sorted(set(group["assay_format"].fillna("").astype(str)) - {""})),
        "atp_concentration": float(pd.to_numeric(group["atp_concentration"], errors="coerce").median()) if pd.to_numeric(group["atp_concentration"], errors="coerce").notna().any() else np.nan,
        "publication_year": pd.to_numeric(group["publication_year"], errors="coerce").dropna().min() if pd.to_numeric(group["publication_year"], errors="coerce").notna().any() else np.nan,
        "assay_year": pd.to_numeric(group["assay_year"], errors="coerce").dropna().min() if pd.to_numeric(group["assay_year"], errors="coerce").notna().any() else np.nan,
        "assay_date": "|".join(sorted(set(group["assay_date"].fillna("").astype(str)) - {""})),
        "source": "|".join(sorted(set(group["source"].astype(str)))),
        "data_source": "|".join(sorted(set(group["data_source"].astype(str)))),
        "assay_id": "|".join(sorted(set(group["assay_id"].fillna("").astype(str)) - {""})),
        "document_chembl_id": "|".join(sorted(set(group["document_chembl_id"].fillna("").astype(str)) - {""})),
        "publication_source": "|".join(sorted(set(group["publication_source"].fillna("").astype(str)) - {""})),
        "source_provenance": json.dumps(group[["source_record_id", "source", "record_status"]].fillna("").to_dict("records"), sort_keys=True),
        "reason_code": "|".join(sorted(set(group["reason_code"].fillna("").astype(str)) - {""})),
        "record_status": "aggregated",
        "pains_flag": int(group["pains_flag"].max()),
        "pains_weight": float(group["pains_weight"].min()),
        "pains_detail": "|".join(sorted(set(group["pains_detail"].fillna("").astype(str)) - {""})),
    }
    attach_dpu_columns(row, dpu)
    return row


def run_normalization_stage(raw_assay: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    """Normalize raw assay records: standardize SMILES, convert units, aggregate replicates.

    Adds:
      - activity_cliff_flag, nearest_cliff_neighbor_similarity (per compound, within kinase)
      - replicate_cv, cv_unavailable

    Writes:
      - standardization_audit.csv
      - normalization_failure.csv  (invalid rows retained, never deleted)
      - assumption_audit.csv
      - normalized_assay.parquet

    Raises RuntimeError if raw_assay is empty or no records survive normalization.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if raw_assay.empty:
        raise RuntimeError("Cannot normalize empty assay table")
    normalized = pd.DataFrame([_normalize_record(row) for _, row in raw_assay.iterrows()])
    normalized.to_csv(out_dir / "standardization_audit.csv", index=False)
    failures = normalized[normalized["normalization_status"] != "ok"].copy()
    failures.to_csv(out_dir / "normalization_failure.csv", index=False)
    valid = normalized[normalized["normalization_status"] == "ok"].copy()
    if valid.empty:
        raise RuntimeError("No records survived normalization")

    # NEW: activity cliff features require within-kinase group context.
    valid = _add_activity_cliff_features(valid)

    aggregated_rows = []
    for _, group in valid.groupby(["uniprot_id", "inchikey"], dropna=False):
        aggregated_rows.append(_aggregate_group(group))
    out_df = pd.DataFrame(aggregated_rows).sort_values(["uniprot_id", "inchikey"]).reset_index(drop=True)
    for field in MANDATORY_FIELDS:
        if field not in out_df.columns:
            raise RuntimeError(f"normalized output missing required field: {field}")

    audit = out_df[["uniprot_id", "inchikey", "n_measurements", "bound_types_present", "pains_flag", "triage_tier", "uncertainty_overall",
                    "activity_cliff_flag", "replicate_cv", "cv_unavailable"]].copy()
    audit["audit_reason"] = "uncertainty_weighted_replicate_aggregation_with_cliff_detection"
    audit.to_csv(out_dir / "assumption_audit.csv", index=False)
    out_df.to_parquet(out_dir / "normalized_assay.parquet", index=False)
    return out_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M2 normalization layer")
    parser.add_argument("--input", default="./pipeline_outputs/m1_fetch/raw_assay_table.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m2_normalization")
    args = parser.parse_args()

    raw = pd.read_parquet(args.input)
    norm = run_normalization_stage(raw, args.out_dir)
    print(f"rows={len(norm)}")
