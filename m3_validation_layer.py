# CHANGES: Added neighbor_density (count of unique inchikeys within Tanimoto 0.4 in full
# validated set); added scaffold_family_id (sha256[:12] of Murcko scaffold).
# Invalid rows kept in output with validation_status="invalid" — never deleted.
# PRESERVED: confidence calculations, noise flags, validation status assignment logic.

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

from uncertainty_schema import DataPointUncertainty, attach_dpu_columns

log = logging.getLogger("m3_validation")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

_FP_RADIUS = 2
_FP_BITS = 2048
_NEIGHBOR_TANIMOTO = 0.4


def _posterior_label_confidence(dpu: DataPointUncertainty, row: pd.Series) -> float:
    base = dpu.label_weight()
    n_measurements = max(int(row.get("n_measurements", 1) or 1), 1)
    replication_bonus = min(0.10, 0.03 * (n_measurements - 1))
    pains_penalty = 0.10 if int(row.get("pains_flag", 0)) else 0.0
    return float(np.clip(base + replication_bonus - pains_penalty, 0.05, 1.0))


def _murcko_scaffold(smiles: str) -> str:
    """Return canonical Murcko scaffold SMILES, or 'NO_SCAFFOLD' / 'FAILED'."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "FAILED"
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        return scaffold or "NO_SCAFFOLD"
    except Exception:
        return "FAILED"


def _scaffold_family_id(smiles: str) -> str:
    """Return 12-char hex sha256 of the Murcko scaffold for this SMILES.

    Returns empty string if SMILES is invalid.
    """
    scaffold = _murcko_scaffold(smiles)
    if scaffold in ("FAILED", "NO_SCAFFOLD", ""):
        return ""
    return hashlib.sha256(scaffold.encode("utf-8")).hexdigest()[:12]


def _morgan_fp(smiles: str):
    """Return Morgan bit-vector fingerprint or None."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, _FP_RADIUS, _FP_BITS)


def _compute_neighbor_density(
    all_inchikeys: list[str],
    all_smiles: list[str],
) -> dict[str, int]:
    """Compute per-compound neighbor density: count of unique inchikeys within Tanimoto 0.4.

    Args:
        all_inchikeys: InChIKeys for all compounds (after dedup by inchikey).
        all_smiles: Corresponding canonical SMILES.

    Returns:
        Dict mapping inchikey -> neighbor count (excludes self).

    Writes: nothing.
    Raises: nothing (invalid SMILES → fp=None → excluded from density count).
    """
    fps = []
    valid_keys = []
    for key, smi in zip(all_inchikeys, all_smiles):
        fp = _morgan_fp(str(smi or ""))
        if fp is not None:
            fps.append(fp)
            valid_keys.append(key)

    density: dict[str, int] = {k: 0 for k in all_inchikeys}
    for i, (key_i, fp_i) in enumerate(zip(valid_keys, fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fp_i, fps)
        count = sum(1 for j, s in enumerate(sims) if j != i and s >= _NEIGHBOR_TANIMOTO)
        density[key_i] = count
    return density


def _validate_row(row: pd.Series) -> dict[str, Any]:
    result = row.to_dict()
    reasons: list[str] = []
    warnings: list[str] = []
    pic50 = pd.to_numeric(pd.Series([row.get("pIC50_mean", row.get("pIC50"))]), errors="coerce").iloc[0]

    if not str(row.get("uniprot_id") or "").strip():
        reasons.append("missing_uniprot_id")
    if not str(row.get("canonical_smiles") or "").strip():
        reasons.append("missing_canonical_smiles")
    if not str(row.get("inchikey") or "").strip():
        reasons.append("missing_inchikey")
    if pd.isna(pic50):
        reasons.append("missing_pic50")
    elif pic50 < 2.0 or pic50 > 16.0:
        warnings.append("pic50_extreme")
    if pd.isna(pd.to_numeric(pd.Series([row.get("ic50_nm")]), errors="coerce")).iloc[0]:
        warnings.append("missing_ic50_nm")
    if int(row.get("n_measurements", 0) or 0) <= 1:
        warnings.append("single_measurement")

    dpu = DataPointUncertainty.from_json(row.get("dpu_json"))
    if reasons:
        dpu.update("m3_validation", note="structural_validation_failure", outlier_penalty=max(dpu.outlier_penalty, 0.5))
        status = "invalid"
    elif warnings:
        dpu.update("m3_validation", note="borderline_validation_warning", outlier_penalty=max(dpu.outlier_penalty, 0.15))
        status = "borderline"
    else:
        dpu.update("m3_validation", note="validated", provenance={"validation_status": "valid"})
        status = "valid"

    result["validation_status"] = status
    result["invalid_reasons"] = "|".join(reasons)
    result["validation_warnings"] = "|".join(warnings)
    result["label_confidence"] = _posterior_label_confidence(dpu, row)
    result["label_confidence_adjusted"] = result["label_confidence"]
    result["measurement_noise_flag"] = int(dpu.replicate_variance >= 0.5)
    attach_dpu_columns(result, dpu)
    return result


def run_validation_stage(normalized_assay: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    """Validate normalized assay rows; add neighbor_density and scaffold_family_id.

    All invalid rows are RETAINED (validation_status='invalid') and written to
    validation_report.csv.  They are never deleted.

    Adds columns:
      - neighbor_density: count of unique inchikeys within Tanimoto 0.4 in the full set.
      - scaffold_family_id: 12-char hex hash of Murcko scaffold.

    Writes:
      - validation_report.csv  (all rows including invalid)
      - quality_summary.csv
      - assumption_audit.csv
      - validated_assay.parquet

    Raises RuntimeError if normalized_assay is empty or no usable rows exist.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if normalized_assay.empty:
        raise RuntimeError("Cannot validate empty normalized table")

    validated = pd.DataFrame([_validate_row(row) for _, row in normalized_assay.iterrows()])

    # NEW: neighbor_density — computed over all rows (valid + invalid) for completeness.
    all_inchikeys = validated["inchikey"].fillna("").astype(str).tolist()
    all_smiles = validated["canonical_smiles"].fillna("").astype(str).tolist()
    # Deduplicate for density computation then map back.
    unique_keys = list(dict.fromkeys(all_inchikeys))
    unique_smiles_map = {}
    for k, s in zip(all_inchikeys, all_smiles):
        if k not in unique_smiles_map:
            unique_smiles_map[k] = s
    density_map = _compute_neighbor_density(
        list(unique_smiles_map.keys()),
        list(unique_smiles_map.values()),
    )
    validated["neighbor_density"] = validated["inchikey"].fillna("").map(density_map).fillna(0).astype(int)

    # NEW: scaffold_family_id.
    validated["scaffold_family_id"] = validated["canonical_smiles"].fillna("").apply(
        lambda s: _scaffold_family_id(str(s)) if s else ""
    )

    validated.to_csv(out_dir / "validation_report.csv", index=False)

    support_source = validated[validated["validation_status"].isin(["valid", "borderline"])].copy()
    if support_source.empty:
        raise RuntimeError("No rows are usable for support calculations")

    support = support_source.groupby("uniprot_id")["inchikey"].nunique().rename("kinase_support")
    validated["kinase_support"] = validated["uniprot_id"].map(support).fillna(0).astype(int)
    validated["low_support_kinase_flag"] = (validated["kinase_support"] < 5).astype(int)

    quality = validated.groupby("uniprot_id").agg(
        n_total=("inchikey", "count"),
        n_valid_like=("validation_status", lambda s: int(s.isin(["valid", "borderline"]).sum())),
        mean_uncertainty=("uncertainty_overall", "mean"),
        mean_label_confidence=("label_confidence", "mean"),
    ).reset_index()
    quality.to_csv(out_dir / "quality_summary.csv", index=False)

    audit = validated[["uniprot_id", "inchikey", "validation_status", "invalid_reasons",
                        "validation_warnings", "triage_tier", "uncertainty_overall",
                        "neighbor_density", "scaffold_family_id"]].copy()
    audit["audit_reason"] = "validation_keeps_invalid_rows_for_audit"
    audit.to_csv(out_dir / "assumption_audit.csv", index=False)
    validated.to_parquet(out_dir / "validated_assay.parquet", index=False)
    return validated


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M3 validation layer")
    parser.add_argument("--input", default="./pipeline_outputs/m2_normalization/normalized_assay.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m3_validation")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    out = run_validation_stage(df, args.out_dir)
    print(f"rows={len(out)}")
