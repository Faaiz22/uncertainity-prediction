from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("m0_loader")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

PIC50_ACTIVE_THRESHOLD = 5.0
PIC50_INACTIVE_THRESHOLD = 4.0

MIN_ACTIVES = 15
MAX_ACTIVES = 20
MIN_INACTIVES = 0
MAX_INACTIVES = 50


def ic50_to_pic50(ic50_value: float, unit: str = "nm") -> Optional[float]:
    """Convert IC50 to pIC50, assuming unit is one of pm/nm/um/mm."""
    unit_to_nm = {
        "pm": 0.001,
        "nm": 1.0,
        "um": 1000.0,
        "μm": 1000.0,
        "µm": 1000.0,
        "mm": 1_000_000.0,
    }
    numeric_value = pd.to_numeric(pd.Series([ic50_value]), errors="coerce").iloc[0]
    if pd.isna(numeric_value) or numeric_value <= 0:
        return None
    try:
        nm_value = float(numeric_value) * unit_to_nm.get(str(unit).strip().lower(), 1.0)
        if nm_value <= 0:
            return None
        return float(np.clip(-np.log10(nm_value * 1e-9), 0.0, 12.0))
    except (ValueError, TypeError):
        return None


def load_excel_data(excel_path: str | Path) -> pd.DataFrame:
    df = pd.read_excel(excel_path, sheet_name=0)
    log.info("Loaded %d rows from %s", len(df), excel_path)
    log.info("Columns: %s", list(df.columns))
    return df


def _has_activity_columns(df: pd.DataFrame) -> bool:
    return ({"ic50_value", "unit"} <= set(df.columns)) or ("pIC50" in df.columns)


def fetch_activity_from_chembl(registry_df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    from m1_fetch_layer import run_fetch_stage

    required = {"uniprot_id", "target", "pdb_id"}
    missing = required - set(registry_df.columns)
    if missing:
        raise ValueError(f"Cannot fetch ChEMBL activity; registry is missing columns: {sorted(missing)}")

    registry = registry_df.copy()
    for col in required:
        registry[col] = registry[col].astype(str).str.strip()
    if "Family" in registry.columns and "kinase_family" not in registry.columns:
        registry["kinase_family"] = registry["Family"]
    if "Class" in registry.columns and "kinase_class" not in registry.columns:
        registry["kinase_class"] = registry["Class"]

    registry = registry.drop_duplicates(subset=["uniprot_id"]).reset_index(drop=True)
    fetch_dir = out_dir / "chembl_fetch"
    log.info("No IC50/pIC50 columns found in Excel; fetching activity records from ChEMBL")
    fetched = run_fetch_stage(registry, fetch_dir, use_cache=True)
    log.info("Fetched %d ChEMBL activity rows across %d kinases", len(fetched), fetched["uniprot_id"].nunique())
    return fetched


def standardize_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = ["uniprot_id", "target"]
    for col in required:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["uniprot_id"] = df["uniprot_id"].astype(str).str.strip()
    df["target"] = df["target"].astype(str).str.strip()

    if "ic50_value" in df.columns and "unit" in df.columns:
        df["pIC50"] = df.apply(lambda row: ic50_to_pic50(row.get("ic50_value"), row.get("unit", "nm")), axis=1)
    elif "pIC50" in df.columns:
        df["pIC50"] = pd.to_numeric(df["pIC50"], errors="coerce")
    else:
        log.warning("No IC50 or pIC50 column found - no activity labels will be assigned")
        df["pIC50"] = np.nan

    if "kinase_family" not in df.columns:
        if "Family" in df.columns:
            df["kinase_family"] = df["Family"].astype(str).str.upper()
        else:
            df["kinase_family"] = "UNKNOWN"

    if "kinase_class" not in df.columns:
        if "Class" in df.columns:
            df["kinase_class"] = df["Class"].astype(str)
        else:
            df["kinase_class"] = "UNKNOWN"

    if "similarity_score" not in df.columns:
        if "UniProt_Raw_Similarity" in df.columns:
            df["similarity_score"] = pd.to_numeric(df["UniProt_Raw_Similarity"], errors="coerce")
        else:
            df["similarity_score"] = 1.0

    if "data_source" not in df.columns:
        df["data_source"] = "FINAL_DATASET_EXCEL"
    if "source_record_id" not in df.columns:
        df["source_record_id"] = df.index.astype(str)

    log.info("Standardized to %d records", len(df))
    return df


def classify_activity(pic50: float) -> Optional[str]:
    if pd.isna(pic50):
        return None
    if pic50 > PIC50_ACTIVE_THRESHOLD:
        return "active"
    if pic50 < PIC50_INACTIVE_THRESHOLD:
        return "inactive"
    return None


def filter_by_constraints(df: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    df = df.copy()
    df["activity_class"] = df["pIC50"].apply(classify_activity)

    kinase_stats: dict[str, dict] = {}
    kept_dfs: list[pd.DataFrame] = []
    summary_rows: list[dict] = []

    for kinase_id, group in df.groupby("uniprot_id"):
        actives = group[group["activity_class"] == "active"]
        inactives = group[group["activity_class"] == "inactive"]
        ambiguous = group[group["activity_class"].isna()]

        n_act = len(actives)
        n_inact = len(inactives)
        n_ambig = len(ambiguous)
        ready = (MIN_ACTIVES <= n_act <= MAX_ACTIVES) and (MIN_INACTIVES <= n_inact <= MAX_INACTIVES)
        inactive_per_active_ratio = (n_inact / n_act) if n_act else np.nan

        log.info("%s: %d actives, %d inactives", kinase_id, n_act, n_inact)

        summary_rows.append(
            {
                "uniprot_id": kinase_id,
                "target": group["target"].dropna().astype(str).iloc[0] if not group["target"].dropna().empty else "",
                "kinase_family": group["kinase_family"].dropna().astype(str).iloc[0] if "kinase_family" in group.columns and not group["kinase_family"].dropna().empty else "",
                "n_total_rows": len(group),
                "n_actives": n_act,
                "n_inactives": n_inact,
                "n_ambiguous": n_ambig,
                "inactive_per_active_ratio": inactive_per_active_ratio,
                "meets_active_range": MIN_ACTIVES <= n_act <= MAX_ACTIVES,
                "meets_inactive_range": MIN_INACTIVES <= n_inact <= MAX_INACTIVES,
                "ready_for_selection": ready,
            }
        )

        if ready:
            kinase_stats[kinase_id] = {
                "n_actives": n_act,
                "n_inactives": n_inact,
                "ratio": inactive_per_active_ratio,
                "n_total": n_act + n_inact,
            }
            kept_dfs.append(group[group["activity_class"].isin(["active", "inactive"])].copy())

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["ready_for_selection", "n_actives", "n_inactives", "uniprot_id"],
        ascending=[False, False, True, True],
    )

    if not kept_dfs:
        log.warning("No kinases met constraints!")
        return pd.DataFrame(), kinase_stats, summary_df

    result = pd.concat(kept_dfs, ignore_index=True)
    log.info("Retained %d rows across %d kinases", len(result), len(kinase_stats))
    return result, kinase_stats, summary_df


def export_excel_report(raw_df: pd.DataFrame, filtered_df: pd.DataFrame, kinase_summary: pd.DataFrame, out_dir: Path) -> Path:
    report_path = out_dir / "chembl_ligand_readiness_report.xlsx"

    ligand_columns = [
        "uniprot_id",
        "target",
        "kinase_family",
        "molecule_chembl_id",
        "activity_chembl_id",
        "smiles_raw",
        "ic50_value",
        "unit",
        "pIC50",
        "activity_class",
        "standard_relation",
        "assay_id",
        "assay_type",
        "document_chembl_id",
        "publication_year",
        "confidence_score",
        "record_status",
        "reason_code",
    ]
    available = [col for col in ligand_columns if col in filtered_df.columns]

    ready_ligands = filtered_df[[col for col in available if col in filtered_df.columns]].copy()
    ready_ligands["selected_for_ready_set"] = True
    ready_ligands = ready_ligands.sort_values(["uniprot_id", "activity_class", "pIC50"], ascending=[True, True, False])

    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        kinase_summary.to_excel(writer, sheet_name="kinase_summary", index=False)
        ready_ligands.to_excel(writer, sheet_name="ready_ligands", index=False)

    return report_path


def _safe_write_parquet(df: pd.DataFrame, path: Path, label: str) -> None:
    try:
        df.to_parquet(path)
    except OSError as exc:
        log.warning("Skipping %s parquet write at %s: %s", label, path, exc)


def run_loader(excel_path: str | Path, out_dir: str | Path, fetch_chembl_if_missing: bool = True) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_excel_data(excel_path)
    if _has_activity_columns(df):
        df_std = standardize_dataset(df)
    elif fetch_chembl_if_missing:
        df_std = standardize_dataset(fetch_activity_from_chembl(df, out_dir))
    else:
        raise RuntimeError(
            "Excel has no IC50/pIC50 columns, and ChEMBL fallback is disabled. "
            "Either add activity columns to the sheet or re-run with --fetch-chembl-if-missing."
        )

    _safe_write_parquet(df_std, out_dir / "raw_data.parquet", "raw_data")

    df_filtered, kinase_stats, kinase_summary = filter_by_constraints(df_std)
    kinase_summary.to_csv(out_dir / "loader_kinase_summary.csv", index=False)

    if df_filtered.empty:
        raise RuntimeError(
            "No kinases met sampling constraints. "
            "Inspect outputs_m0/loader_kinase_summary.csv for per-kinase counts and "
            "outputs_m0/chembl_fetch/fetch_log.csv for targets with zero fetched records."
        )

    _safe_write_parquet(df_filtered, out_dir / "filtered_data.parquet", "filtered_data")
    report_path = export_excel_report(df_std, df_filtered, kinase_summary, out_dir)

    audit = {
        "total_input_rows": len(df),
        "standardized_rows": len(df_std),
        "filtered_rows": len(df_filtered),
        "kinases_retained": len(kinase_stats),
        "kinases_ready_reported": int(kinase_summary["ready_for_selection"].sum()) if not kinase_summary.empty else 0,
        "constraints": {
            "min_actives": MIN_ACTIVES,
            "max_actives": MAX_ACTIVES,
            "min_inactives": MIN_INACTIVES,
            "max_inactives": MAX_INACTIVES,
        },
        "excel_report": str(report_path),
    }
    with open(out_dir / "loader_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, default=str)

    log.info("Wrote outputs to %s", out_dir)
    log.info("Excel report: %s", report_path)
    return df_filtered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch kinase ligands and build readiness reports.")
    parser.add_argument("--excel", default="c:/Users/ASUS/Downloads/Final/FINAL DATSET.xlsx")
    parser.add_argument("--out-dir", default="c:/Users/ASUS/Downloads/Final/outputs_m0")
    parser.add_argument(
        "--fetch-chembl-if-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fetch ChEMBL activity rows when the Excel has no IC50/pIC50 columns.",
    )
    args = parser.parse_args()

    run_loader(args.excel, args.out_dir, fetch_chembl_if_missing=args.fetch_chembl_if_missing)
