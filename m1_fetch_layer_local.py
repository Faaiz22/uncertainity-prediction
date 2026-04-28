# Modified m1_fetch_layer - reads from local Excel data instead of ChEMBL API
# NO FAKE DATA: Only processes experimental records from m0_loader
# Constraint-aware: works with 15-20 actives, 40-50 inactives per kinase

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from uncertainty_schema import (
    DataPointUncertainty,
    assay_context_to_uncertainty,
    attach_dpu_columns,
)

log = logging.getLogger("m1_fetch")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

MANDATORY_COLUMNS = {
    "uniprot_id": "",
    "target": "",
    "pdb_id": "",
    "smiles_raw": "",
    "molecule_id": "",
    "ic50_value": None,
    "unit": "nm",
    "standard_relation": "=",
    "measurement_kind": "direct",
    "is_proxy_measurement": 0,
    "assay_type": "biochemical",
    "assay_format": "cell_free",
    "atp_concentration": None,
    "publication_year": None,
    "assay_year": None,
    "assay_date": "",
    "document_id": "",
    "publication_source": "excel_dataset",
    "source_provenance": "LOCAL_EXCEL",
    "target_mapping_evidence": "uniprot_id_match",
    "confidence_score": 8,  # High confidence for curated local data
    "record_status": "accepted",
    "reason_code": "",
    "audit_comment": "",
    "fetch_timestamp": "",
    "dpu_json": "",
    "uncertainty_overall": 0.35,  # Lower uncertainty for curated local data
    "triage_tier": "high",
    "provenance": "local_excel",
    "kinase_family": "",
    "fetch_completeness_flag": 1,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _initial_dpu(record: dict[str, Any]) -> DataPointUncertainty:
    """Create uncertainty estimate for local Excel data.
    
    Local curated data has lower uncertainty than ChEMBL, but we preserve
    measurement relationship and assay type uncertainties.
    """
    assay_type = _safe_str(record.get("assay_type", "biochemical")).lower() or "biochemical"
    relation = _safe_str(record.get("standard_relation", "=")) or "="
    measurement_kind = _safe_str(record.get("measurement_kind", "direct")) or "direct"
    
    dpu = DataPointUncertainty()
    dpu.update(
        module="m1_fetch_local",
        note=f"local_excel kind={measurement_kind} relation={relation} assay_type={assay_type}",
        measurement_uncertainty=0.15 if measurement_kind == "direct" else 0.40,  # Lower than ChEMBL
        assay_context_uncertainty=assay_context_to_uncertainty(
            assay_type, 
            atp_unknown=record.get("atp_concentration") in (None, "", "nan"),
            is_cell_based=("cell" in assay_type)
        ),
        target_assignment_uncertainty=0.05,  # High confidence for uniprot mapping
        censoring_uncertainty=0.05 if relation == "=" else 0.20,
        provenance={"source": "local_excel", "record_id": record.get("source_record_id")},
    )
    return dpu


def load_local_data(filtered_parquet: str | Path) -> pd.DataFrame:
    """Load output from m0_loader.
    
    Expected columns from m0_loader:
    - uniprot_id, target, pIC50, kinase_family, kinase_class, similarity_score
    - data_source, source_record_id, pdb_id (optional), validation_drug
    """
    df = pd.read_parquet(filtered_parquet)
    log.info(f"Loaded {len(df)} records from {filtered_parquet}")
    return df


def transform_local_to_pipeline(local_df: pd.DataFrame) -> pd.DataFrame:
    """Transform m0 standardized data to m1 mandatory format.
    
    NO SYNTHETIC DATA: Only processes existing experimental records.
    No rows are added or removed (except null filtering).
    """
    df = local_df.copy()
    
    # Ensure required columns
    if "uniprot_id" not in df.columns or "target" not in df.columns:
        raise ValueError("Input must have uniprot_id and target columns")
    
    # Create base output with mandatory columns
    output = pd.DataFrame(columns=list(MANDATORY_COLUMNS.keys()))
    
    for idx, row in df.iterrows():
        record = dict(MANDATORY_COLUMNS)
        
        # Map direct columns
        record["uniprot_id"] = _safe_str(row.get("uniprot_id", "")).upper().split("-")[0]
        record["target"] = _safe_str(row.get("target", ""))
        record["pdb_id"] = _safe_str(row.get("pdb_id", "")).upper()
        
        # SMILES - use validation_drug if available, else empty
        record["smiles_raw"] = _safe_str(row.get("validation_drug", "")) or _safe_str(row.get("smiles", ""))
        record["molecule_id"] = _safe_str(row.get("source_record_id", ""))
        
        # Activity data - must exist (from m0 filtering)
        ic50_val = row.get("ic50_value")
        if pd.notna(ic50_val):
            record["ic50_value"] = float(ic50_val)
            record["unit"] = _safe_str(row.get("unit", "nm")).lower() or "nm"
        
        record["pIC50"] = row.get("pIC50")  # Added by m0
        
        # Metadata
        record["kinase_family"] = _safe_str(row.get("kinase_family", "")).upper() or "UNKNOWN"
        record["kinase_class"] = _safe_str(row.get("kinase_class", ""))
        record["similarity_score"] = float(row.get("similarity_score", 1.0))
        record["fetch_timestamp"] = _utc_now()
        record["source_record_id"] = _safe_str(row.get("source_record_id", ""))
        
        # Uncertainty
        dpu = _initial_dpu(record)
        record["dpu_json"] = dpu.to_json()
        
        output = pd.concat([output, pd.DataFrame([record])], ignore_index=True)
    
    log.info(f"Transformed {len(output)} records to pipeline format")
    return output


def run_fetch_local(
    filtered_parquet: str | Path,
    out_dir: str | Path,
) -> pd.DataFrame:
    """Main fetch pipeline for local Excel data.
    
    Reads filtered_data.parquet from m0, transforms to pipeline format,
    computes uncertainty, and writes outputs.
    
    Writes:
    - fetched_data.parquet: all records with m1 schema
    - fetch_audit.json: statistics
    - fetch_kinase_summary.csv: per-kinase record counts
    """
    
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Load and transform
    df_local = load_local_data(filtered_parquet)
    df_pipeline = transform_local_to_pipeline(df_local)
    
    if df_pipeline.empty:
        raise RuntimeError("No records after transformation")
    
    # Attach DPU columns
    df_pipeline = attach_dpu_columns(df_pipeline, dpu_col="dpu_json")
    
    # Write main output
    df_pipeline.to_parquet(out_dir / "fetched_data.parquet")
    
    # Write kinase summary
    kinase_summary = df_pipeline.groupby("uniprot_id").agg({
        "molecule_id": "count",
        "kinase_family": "first",
        "ic50_value": "mean",
        "pIC50": "mean",
    }).reset_index()
    kinase_summary.columns = ["uniprot_id", "n_records", "kinase_family", "mean_ic50", "mean_pic50"]
    kinase_summary.to_csv(out_dir / "fetch_kinase_summary.csv", index=False)
    
    # Write audit
    audit = {
        "total_records": len(df_pipeline),
        "kinases": df_pipeline["uniprot_id"].nunique(),
        "compounds": df_pipeline["molecule_id"].nunique(),
        "with_smiles": int((df_pipeline["smiles_raw"] != "").sum()),
        "with_ic50": int(df_pipeline["ic50_value"].notna().sum()),
        "mean_uncertainty": float(df_pipeline["uncertainty_overall"].mean()),
        "source": "local_excel",
        "timestamp": _utc_now(),
    }
    
    with open(out_dir / "fetch_audit.json", "w") as f:
        json.dump(audit, f, indent=2, default=str)
    
    log.info(f"Wrote m1 outputs to {out_dir}")
    return df_pipeline


if __name__ == "__main__":
    filtered_file = Path("c:/Users/ASUS/Downloads/Final/outputs_m0/filtered_data.parquet")
    output_dir = Path("c:/Users/ASUS/Downloads/Final/outputs_m1")
    run_fetch_local(filtered_file, output_dir)
