# Modified m6_label_engine - uses local activity classifications from m0_loader
# NO FAKE DATA: Only processes experimental records with real activity labels
# Enforces: 15-20 actives, 40-50 inactives per kinase, 1:2 ratio

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from uncertainty_schema import DataPointUncertainty

log = logging.getLogger("m6_label_engine")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

# Hard constraints for local dataset
MIN_ACTIVES = 15
MAX_ACTIVES = 20
MIN_INACTIVES = 40
MAX_INACTIVES = 50
TARGET_RATIO = 0.5  # 1:2 = actives/(actives+inactives) ≈ 0.33

GLOBAL_THRESHOLD = 5.0  # pIC50 threshold for activity classification
GLOBAL_THRESHOLD_STD = 0.5


def _label_noise_proxy(pic50_mean: float, threshold: float, threshold_std: float) -> float:
    """Compute label noise proxy = abs(pIC50 - threshold) / threshold_std.
    
    High values → far from decision boundary → label is more reliable.
    Low values (< 0.5) → near-boundary → label is uncertain.
    """
    if threshold_std <= 0 or np.isnan(threshold_std) or np.isnan(pic50_mean):
        return float("nan")
    return float(abs(pic50_mean - threshold) / threshold_std)


def run_label_engine_local(
    transformed_data: pd.DataFrame,
    out_dir: str | Path,
) -> pd.DataFrame:
    """Assign labels using activity_class from m0 (NO synthetic labels).
    
    Input must have:
    - uniprot_id, pIC50, activity_class ("active", "inactive", or None)
    - dpu_json, uncertainty_overall
    
    Enforces per-kinase:
    - 15-20 actives, 40-50 inactives
    - Ratio within 15% of target 1:2
    
    Adds columns:
    - soft_activity_label (1.0 for active, 0.0 for inactive, NaN for ambiguous)
    - activity_label ("active", "inactive", "ambiguous")
    - label_confidence, classification_weight
    - label_noise_proxy: distance from threshold
    - kinase_n_actives, kinase_n_inactives
    - active_fraction: actives / (actives + inactives)
    
    Writes:
    - label_table.parquet
    - threshold_audit.csv
    - label_compliance_report.csv
    - assumption_audit.csv
    """
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    df = transformed_data.copy()
    
    # Validate input
    if "activity_class" not in df.columns:
        raise ValueError("Input must have activity_class column from m0")
    if "pIC50" not in df.columns:
        df["pIC50"] = np.nan
    if "dpu_json" not in df.columns:
        raise ValueError("Input must have dpu_json column")
    
    # Check constraints per kinase
    kinase_stats = {}
    valid_kinases = set()
    
    for kinase_id, group in df.groupby("uniprot_id"):
        n_act = int((group["activity_class"] == "active").sum())
        n_inact = int((group["activity_class"] == "inactive").sum())
        n_ambig = int(group["activity_class"].isna().sum())
        
        log.info(f"{kinase_id}: {n_act} actives, {n_inact} inactives, {n_ambig} ambiguous")
        
        # Check constraints
        meets_constraints = True
        reasons = []
        
        if n_act < MIN_ACTIVES:
            meets_constraints = False
            reasons.append(f"actives={n_act} < {MIN_ACTIVES}")
        if n_act > MAX_ACTIVES:
            meets_constraints = False
            reasons.append(f"actives={n_act} > {MAX_ACTIVES}")
        if n_inact < MIN_INACTIVES:
            meets_constraints = False
            reasons.append(f"inactives={n_inact} < {MIN_INACTIVES}")
        if n_inact > MAX_INACTIVES:
            meets_constraints = False
            reasons.append(f"inactives={n_inact} > {MAX_INACTIVES}")
        
        # Check ratio (target 1:2 = actives/(actives+inactives) = 1/3 ≈ 0.33)
        if (n_act + n_inact) > 0:
            actual_ratio = n_act / (n_act + n_inact)
            target_fraction = 1.0 / 3.0
            ratio_dev = abs(actual_ratio - target_fraction)
            if ratio_dev > 0.15:
                meets_constraints = False
                reasons.append(f"ratio_deviation={ratio_dev:.3f} > 0.15")
        
        kinase_stats[kinase_id] = {
            "n_actives": n_act,
            "n_inactives": n_inact,
            "n_ambiguous": n_ambig,
            "actual_ratio": n_act / (n_act + n_inact) if (n_act + n_inact) > 0 else float("nan"),
            "meets_constraints": meets_constraints,
            "failure_reasons": reasons,
        }
        
        if meets_constraints:
            valid_kinases.add(kinase_id)
    
    # Keep only valid kinases
    df_valid = df[df["uniprot_id"].isin(valid_kinases)].copy()
    
    log.info(f"Retained {len(valid_kinases)} kinases meeting constraints; {len(df_valid)} rows")
    
    if len(df_valid) == 0:
        raise RuntimeError(f"No kinases met constraints. Stats: {kinase_stats}")
    
    # Assign labels
    records = []
    for _, row in df_valid.iterrows():
        activity_class = row.get("activity_class")
        pic50 = float(row.get("pIC50", np.nan)) if pd.notna(row.get("pIC50")) else np.nan
        
        # Map activity_class to label
        if activity_class == "active":
            soft_label = 1.0
            hard_label = "active"
            label_conf = 0.85
        elif activity_class == "inactive":
            soft_label = 0.0
            hard_label = "inactive"
            label_conf = 0.85
        else:
            soft_label = np.nan
            hard_label = "ambiguous"
            label_conf = 0.5
        
        # Parse DPU
        try:
            dpu = DataPointUncertainty.from_json(row.get("dpu_json", "{}"))
        except Exception:
            dpu = DataPointUncertainty()
        
        dpu.update(
            "m6_label_engine_local",
            note=f"local_activity_class={activity_class}",
            label_weight=label_conf,
        )
        
        # Label noise proxy
        noise_proxy = _label_noise_proxy(pic50, GLOBAL_THRESHOLD, GLOBAL_THRESHOLD_STD)
        
        out = row.to_dict()
        out.update({
            "threshold_used": GLOBAL_THRESHOLD,
            "threshold_std": GLOBAL_THRESHOLD_STD,
            "threshold_method": "local_global_threshold",
            "regression_target": pic50,
            "y": pic50,
            "soft_activity_label": soft_label,
            "activity_label": hard_label,
            "classification_weight": float(np.clip(label_conf * (1.0 - dpu.overall_uncertainty()), 0.01, 1.0)),
            "regression_weight": float(np.clip(dpu.label_weight(), 0.05, 1.0)),
            "assay_weight": float(np.clip((1.0 - dpu.assay_context_uncertainty) * (1.0 - 0.3 * dpu.measurement_uncertainty), 0.05, 1.0)),
            "label_confidence": label_conf,
            "triage_tier": dpu.confidence_tier,
            "label_noise_proxy": noise_proxy,
            "label_metadata": json.dumps({
                "threshold": GLOBAL_THRESHOLD,
                "activity_class": activity_class,
                "pic50": pic50,
            }, sort_keys=True),
            "classification_eligible": 1 if not pd.isna(soft_label) else 0,
            "regression_eligible": 1 if not pd.isna(pic50) else 0,
            "ambiguous_probability_mass": 0.0 if not pd.isna(soft_label) else 1.0,
            "dpu_json": dpu.to_json(),
            "uncertainty_overall": dpu.overall_uncertainty(),
        })
        
        records.append(out)
    
    out_df = pd.DataFrame(records)
    
    # Add per-kinase statistics
    def _add_kinase_counts(sub: pd.DataFrame) -> pd.DataFrame:
        n_act = int((sub["activity_label"] == "active").sum())
        n_inact = int((sub["activity_label"] == "inactive").sum())
        total = n_act + n_inact
        sub = sub.copy()
        sub["kinase_n_actives"] = n_act
        sub["kinase_n_inactives"] = n_inact
        sub["active_fraction"] = float(n_act / total) if total > 0 else float("nan")
        return sub
    
    out_df = out_df.groupby("uniprot_id", group_keys=False).apply(_add_kinase_counts).reset_index(drop=True)
    
    # Write outputs
    threshold_audit = pd.DataFrame([
        {
            "kinase": k,
            "threshold": GLOBAL_THRESHOLD,
            "threshold_std": GLOBAL_THRESHOLD_STD,
            "method": "local_global",
            "n_samples": len(out_df[out_df["uniprot_id"] == k]),
        }
        for k in out_df["uniprot_id"].unique()
    ])
    threshold_audit.to_csv(out_dir / "threshold_audit.csv", index=False)
    
    # Compliance report
    compliance = pd.DataFrame.from_dict(kinase_stats, orient="index").reset_index()
    compliance.columns = ["kinase", "n_actives", "n_inactives", "n_ambiguous", "actual_ratio", "meets_constraints", "failure_reasons"]
    compliance.to_csv(out_dir / "label_compliance_report.csv", index=False)
    
    # Assumption audit
    out_df[["uniprot_id", "activity_label", "soft_activity_label", "label_confidence", 
             "label_noise_proxy", "kinase_n_actives", "kinase_n_inactives", "active_fraction"]].assign(
        audit_reason="local_excel_activity_classification"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    
    out_df.to_parquet(out_dir / "label_table.parquet", index=False)
    
    log.info(f"Wrote label outputs to {out_dir}")
    return out_df


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        input_file = sys.argv[1]
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "./outputs_m6"
        data = pd.read_parquet(input_file)
        labels = run_label_engine_local(data, output_dir)
        print(f"Processed {len(labels)} records for {labels['uniprot_id'].nunique()} kinases")
