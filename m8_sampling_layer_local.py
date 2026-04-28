# Modified m8_sampling_layer - for local data with NO synthetic negatives
# Enforces: 15-20 actives, 40-50 inactives per kinase, 1:2 ratio
# Uses only real experimental data

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty_schema import DataPointUncertainty

log = logging.getLogger("m8_sampling")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

REQUIRED = ["uniprot_id", "canonical_smiles", "inchikey", "dpu_json", "triage_tier", "uncertainty_overall", "provenance"]

# Constraints - must match m0 and m6
MIN_ACTIVES = 15
MAX_ACTIVES = 20
MIN_INACTIVES = 40
MAX_INACTIVES = 50
SPARSE_LIGAND_THRESHOLD = 20
SPARSE_OVERSAMPLE_FACTOR = 1.5
TARGET_ACTIVE_FRACTION = 1.0 / 3.0  # 1:(1+2) ratio
RATIO_DEVIATION_THRESHOLD = 0.5


def _potency_weight(pic50: float) -> float:
    """Weight by potency - higher pIC50 gets higher weight."""
    if pd.isna(pic50) or pic50 == "":
        return 0.5
    try:
        pic50_f = float(pic50)
        return float(np.clip((pic50_f - 4.0) / 4.0, 0.3, 1.5))
    except (ValueError, TypeError):
        return 0.5


def _coherent_weight(row: pd.Series) -> tuple[float, dict]:
    """Compute sample weight from coherence factors."""
    try:
        dpu = DataPointUncertainty.from_json(row.get("dpu_json", "{}"))
    except Exception:
        dpu = DataPointUncertainty()
    
    label_conf = float(pd.to_numeric(pd.Series([row.get("label_confidence", 0.7)]), errors="coerce").fillna(0.7).iloc[0])
    assay_weight = float(pd.to_numeric(pd.Series([row.get("assay_weight", 1.0)]), errors="coerce").fillna(1.0).iloc[0])
    ambiguity_penalty = 1.0 - float(pd.to_numeric(pd.Series([row.get("ambiguous_probability_mass", 0.0)]), errors="coerce").fillna(0.0).iloc[0]) * 0.5
    potency = _potency_weight(row.get("pIC50", np.nan))
    reliability = dpu.label_weight()
    
    weight = reliability * label_conf * assay_weight * ambiguity_penalty * potency
    return float(np.clip(weight, 0.01, 3.0)), {
        "reliability": reliability,
        "label_confidence": label_conf,
        "assay_weight": assay_weight,
        "ambiguity_penalty": ambiguity_penalty,
        "potency_weight": potency,
    }


def _assign_data_regime(row: pd.Series) -> str:
    """Return 'sparse' if kinase has < SPARSE_LIGAND_THRESHOLD unique ligands."""
    total = int(row.get("kinase_n_actives", 0) or 0) + int(row.get("kinase_n_inactives", 0) or 0)
    return "sparse" if total < SPARSE_LIGAND_THRESHOLD else "standard"


def run_sampling_stage_local(
    label_table: pd.DataFrame,
    out_dir: str | Path,
    include_ambiguous: bool = False,  # Default: exclude ambiguous for local data
) -> pd.DataFrame:
    """Assemble final training table from local experimental data.
    
    NO SYNTHETIC NEGATIVES: Only uses real experimental inactives from label_table.
    
    Input columns (from m6_label_engine_local):
    - uniprot_id, canonical_smiles, inchikey
    - activity_label (active/inactive/ambiguous)
    - kinase_n_actives, kinase_n_inactives, active_fraction
    - pIC50, label_confidence, assay_weight
    - dpu_json, uncertainty_overall, triage_tier
    
    Validates per-kinase:
    - 15-20 actives, 40-50 inactives
    - 1:2 ratio (±0.5)
    
    Adds columns:
    - data_regime: 'sparse' | 'standard'
    - sample_weight, kinase_family_weight
    - weight_components: JSON breakdown
    - classification_train_weight, regression_train_weight
    
    Writes:
    - final_training_table.parquet
    - sampling_audit.csv
    - ratio_feasibility_report.csv
    - assumption_audit.csv
    - loss_config.json
    """
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    if label_table.empty:
        raise RuntimeError("M8 requires non-empty label table from m6")
    
    # Filter based on activity_label
    df = label_table.copy()
    if not include_ambiguous:
        df = df[df["activity_label"] != "ambiguous"].copy()
    
    # Validate all kinases meet constraints
    valid_kinases = set()
    kinase_validity = {}
    
    for kinase_id, group in df.groupby("uniprot_id"):
        n_act = int((group["activity_label"] == "active").sum())
        n_inact = int((group["activity_label"] == "inactive").sum())
        
        valid = True
        reasons = []
        
        if n_act < MIN_ACTIVES:
            valid = False
            reasons.append(f"actives={n_act} < {MIN_ACTIVES}")
        if n_act > MAX_ACTIVES:
            valid = False
            reasons.append(f"actives={n_act} > {MAX_ACTIVES}")
        if n_inact < MIN_INACTIVES:
            valid = False
            reasons.append(f"inactives={n_inact} < {MIN_INACTIVES}")
        if n_inact > MAX_INACTIVES:
            valid = False
            reasons.append(f"inactives={n_inact} > {MAX_INACTIVES}")
        
        if (n_act + n_inact) > 0:
            actual_ratio = n_act / (n_act + n_inact)
            target_fraction = TARGET_ACTIVE_FRACTION
            if abs(actual_ratio - target_fraction) > 0.15:
                valid = False
                reasons.append(f"ratio_deviation > 0.15")
        
        kinase_validity[kinase_id] = {
            "n_actives": n_act,
            "n_inactives": n_inact,
            "valid": valid,
            "reasons": reasons,
        }
        
        if valid:
            valid_kinases.add(kinase_id)
        else:
            log.warning(f"{kinase_id}: {', '.join(reasons)}")
    
    # Filter to valid kinases only
    final_df = df[df["uniprot_id"].isin(valid_kinases)].copy()
    
    if final_df.empty:
        invalid_summary = pd.DataFrame.from_dict(kinase_validity, orient="index").reset_index()
        invalid_summary.columns = ["kinase", "n_actives", "n_inactives", "valid", "reasons"]
        invalid_summary.to_csv(out_dir / "kinase_validity_report.csv", index=False)
        raise RuntimeError(f"No kinases passed validation. Details in kinase_validity_report.csv")
    
    log.info(f"Retained {len(valid_kinases)} kinases; {len(final_df)} samples")
    
    # Mark sample origin
    final_df["sample_origin"] = "measured"  # NO synthetic data
    
    # Ensure required columns
    for col in REQUIRED:
        if col not in final_df.columns:
            if col == "dpu_json":
                final_df[col] = "{}"
            elif col == "provenance":
                final_df[col] = "local_experimental"
            elif col == "triage_tier":
                final_df[col] = "medium"
            elif col == "uncertainty_overall":
                final_df[col] = 0.35
            elif col == "canonical_smiles":
                final_df[col] = ""
            elif col == "inchikey":
                final_df[col] = ""
            else:
                final_df[col] = ""
    
    # Assign data regime
    final_df["data_regime"] = final_df.apply(_assign_data_regime, axis=1)
    
    # Compute sample weights
    sample_weights = []
    kinase_family_weights = []
    weight_parts = []
    
    for _, row in final_df.iterrows():
        weight, parts = _coherent_weight(row)
        
        # Apply sparse data oversampling
        kfw = SPARSE_OVERSAMPLE_FACTOR if row.get("data_regime") == "sparse" else 1.0
        weight = float(np.clip(weight * kfw, 0.01, 3.0))
        
        sample_weights.append(weight)
        kinase_family_weights.append(kfw)
        weight_parts.append(json.dumps({**parts, "kinase_family_weight": kfw}, sort_keys=True))
    
    final_df["sample_weight"] = sample_weights
    final_df["kinase_family_weight"] = kinase_family_weights
    final_df["weight_components"] = weight_parts
    
    # Task-specific weights
    final_df["classification_train_weight"] = (
        final_df["sample_weight"]
        * pd.to_numeric(final_df.get("classification_weight", 0.8), errors="coerce").fillna(0.8)
    )
    final_df["regression_train_weight"] = (
        final_df["sample_weight"]
        * pd.to_numeric(final_df.get("regression_weight", 1.0), errors="coerce").fillna(1.0)
    )
    final_df["uncertainty_train_weight"] = (
        final_df["sample_weight"]
        * (1.0 - pd.to_numeric(final_df["uncertainty_overall"], errors="coerce").fillna(0.35))
    )
    
    # Write outputs
    final_df.to_parquet(out_dir / "final_training_table.parquet", index=False)
    
    sampling_cols = ["uniprot_id", "activity_label", "sample_origin", "sample_weight", 
                     "kinase_family_weight", "data_regime", "weight_components", "triage_tier"]
    sampling_cols = [c for c in sampling_cols if c in final_df.columns]
    final_df[sampling_cols].to_csv(out_dir / "sampling_audit.csv", index=False)
    
    # Ratio feasibility report
    ratio_rows = []
    for uid, grp in final_df.groupby("uniprot_id"):
        n_act = int((grp["activity_label"] == "active").sum())
        n_inact = int((grp["activity_label"] == "inactive").sum())
        actual_ratio = float(n_inact) / float(n_act) if n_act > 0 else float("nan")
        ratio_dev_flag = int(abs(actual_ratio - 2.0) > RATIO_DEVIATION_THRESHOLD) if not np.isnan(actual_ratio) else 0
        
        ratio_rows.append({
            "uniprot_id": uid,
            "n_actives": n_act,
            "n_inactives": n_inact,
            "actual_ratio_inactives_per_active": actual_ratio,
            "ratio_deviation_flag": ratio_dev_flag,
        })
    
    pd.DataFrame(ratio_rows).to_csv(out_dir / "ratio_feasibility_report.csv", index=False)
    
    # Loss config
    with open(out_dir / "loss_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "classification_loss": "soft_bce",
            "regression_loss": "heteroscedastic_huber",
            "weighting_principle": "shared_uncertainty_object",
            "sparse_kinase_oversampling_factor": SPARSE_OVERSAMPLE_FACTOR,
            "data_source": "local_experimental_no_synthetic",
        }, f, indent=2)
    
    # Assumption audit
    audit_cols = ["uniprot_id", "activity_label", "sample_weight", "kinase_family_weight", "data_regime"]
    audit_cols = [c for c in audit_cols if c in final_df.columns]
    final_df[audit_cols].assign(
        audit_reason="local_experimental_only_no_synthetic_negatives"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    
    log.info(f"Wrote m8 outputs to {out_dir}")
    log.info(f"Final table: {len(final_df)} rows, {len(valid_kinases)} kinases")
    
    return final_df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./outputs_m8"
        labels = pd.read_parquet(input_file)
        table = run_sampling_stage_local(labels, output_dir, include_ambiguous=False)
        print(f"Processed {len(table)} rows")
