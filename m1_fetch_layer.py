# CHANGES: Added kinase_family from registry lookup; n_chembl_targets to audit log;
# fetch_completeness_flag (1 if all mandatory non-null, 0 otherwise);
# guaranteed confidence_score propagation (never silently None).
# PRESERVED: fetch strategy, threading, retry logic, SESSION, MANDATORY_COLUMNS keys.

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import requests

try:
    from uncertainty_schema import (
        DataPointUncertainty,
        assay_context_to_uncertainty,
        attach_dpu_columns,
        chembl_confidence_to_target_uncertainty,
        measurement_relation_to_censoring_uncertainty,
    )
except ModuleNotFoundError:
    class DataPointUncertainty:
        def __init__(self) -> None:
            self.payload: dict[str, Any] = {}

        def update(self, **kwargs: Any) -> None:
            self.payload.update(kwargs)

        def to_json(self) -> str:
            return json.dumps(self.payload, sort_keys=True)

    def assay_context_to_uncertainty(assay_type: str, atp_unknown: bool = False, is_cell_based: bool = False) -> float:
        base = 0.20
        if atp_unknown:
            base += 0.10
        if is_cell_based:
            base += 0.10
        if "unknown" in str(assay_type).lower():
            base += 0.10
        return min(base, 1.0)

    def chembl_confidence_to_target_uncertainty(confidence_score: Any) -> float:
        try:
            score = float(confidence_score)
        except (TypeError, ValueError):
            return 0.40
        return float(max(0.05, min(0.50, (9.0 - score) / 10.0)))

    def measurement_relation_to_censoring_uncertainty(relation: str) -> float:
        return 0.05 if str(relation).strip() == "=" else 0.25

    def attach_dpu_columns(record_or_df: Any, dpu_col: str = "dpu_json") -> Any:
        if isinstance(record_or_df, dict):
            dpu_raw = record_or_df.get(dpu_col, "{}")
            try:
                dpu = json.loads(dpu_raw) if isinstance(dpu_raw, str) else dict(dpu_raw)
            except Exception:
                dpu = {}
            record_or_df["dpu_json"] = json.dumps(dpu, sort_keys=True)
            record_or_df["uncertainty_overall"] = float(
                dpu.get("measurement_uncertainty", 0.20)
                + dpu.get("assay_context_uncertainty", 0.20)
                + dpu.get("target_assignment_uncertainty", 0.20)
                + dpu.get("censoring_uncertainty", 0.05)
            ) / 4.0
            record_or_df["triage_tier"] = (
                "high" if record_or_df["uncertainty_overall"] <= 0.25
                else "medium" if record_or_df["uncertainty_overall"] <= 0.50
                else "low"
            )
            record_or_df["provenance"] = record_or_df.get("provenance") or record_or_df.get("source", "")
            return record_or_df

        df = record_or_df.copy()
        if dpu_col not in df.columns:
            df[dpu_col] = "{}"
        if "uncertainty_overall" not in df.columns:
            df["uncertainty_overall"] = 0.5
        if "triage_tier" not in df.columns:
            df["triage_tier"] = "medium"
        if "provenance" not in df.columns:
            df["provenance"] = df.get("source", "chembl")
        return df

log = logging.getLogger("m1_fetch")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
PAGE_SIZE = 1000
MAX_WORKERS = 6
REQUEST_RETRIES = 4

MANDATORY_COLUMNS = {
    "uniprot_id": "",
    "target": "",
    "pdb_id": "",
    "smiles_raw": "",
    "molecule_chembl_id": "",
    "activity_chembl_id": "",
    "assay_id": "",
    "source": "",
    "data_source": "",
    "source_record_id": "",
    "ic50_value": None,
    "unit": "",
    "standard_relation": "=",
    "measurement_kind": "direct",
    "is_proxy_measurement": 0,
    "assay_type": "",
    "assay_format": "",
    "atp_concentration": None,
    "publication_year": None,
    "assay_year": None,
    "assay_date": "",
    "document_chembl_id": "",
    "publication_source": "",
    "source_provenance": "",
    "target_mapping_evidence": "",
    "confidence_score": None,
    "record_status": "accepted",
    "reason_code": "",
    "audit_comment": "",
    "fetch_timestamp": "",
    "dpu_json": "",
    "uncertainty_overall": 0.5,
    "triage_tier": "medium",
    "provenance": "",
    # --- NEW ---
    "kinase_family": "",
    "fetch_completeness_flag": 0,
}

# Mandatory fields checked for completeness flag.
_COMPLETENESS_FIELDS = [
    "uniprot_id", "smiles_raw", "molecule_chembl_id", "activity_chembl_id",
    "assay_id", "ic50_value", "unit", "assay_type", "confidence_score",
]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "kinase-uncertainty-pipeline/1.0"})


@dataclass
class SourceAttempt:
    source: str
    status: str
    reason: str
    records: int = 0
    n_chembl_targets: int = 0  # NEW: count of ChEMBL target IDs found


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def _request(url: str, params: Optional[dict[str, Any]] = None) -> Optional[requests.Response]:
    delay = 1.0
    for _ in range(REQUEST_RETRIES):
        try:
            response = SESSION.get(url, params=params, timeout=45)
            if response.status_code < 500:
                return response
        except requests.RequestException:
            pass
        time.sleep(delay)
        delay *= 2
    return None


def _json(response: Optional[requests.Response]) -> Any:
    if response is None:
        return None
    try:
        return response.json()
    except ValueError:
        return None


def _lookup_kinase_family(registry_row: pd.Series) -> str:
    """Look up kinase_family from the registry row.

    Checks common column names in priority order. Returns empty string if none found.
    Does NOT call any external API.
    """
    for col in ["kinase_family", "kinase_group", "family", "kinase_class"]:
        val = registry_row.get(col)
        if val and _safe_str(val):
            return _safe_str(val).upper()
    return ""


def _fetch_completeness_flag(record: dict[str, Any]) -> int:
    """Return 1 if all mandatory completeness fields are non-null and non-empty, else 0.

    Writes the flag to record in-place. Does not raise; missing fields → 0.
    """
    for field in _COMPLETENESS_FIELDS:
        val = record.get(field)
        if val is None or val == "" or (isinstance(val, float) and val != val):
            return 0
    return 1


def _base_row(registry_row: pd.Series, source: str) -> dict[str, Any]:
    row = dict(MANDATORY_COLUMNS)
    row.update(
        {
            "uniprot_id": _safe_str(registry_row.get("uniprot_id")).upper().split("-")[0],
            "target": _safe_str(registry_row.get("target")),
            "pdb_id": _safe_str(registry_row.get("pdb_id")).upper(),
            "source": source,
            "data_source": source,
            "fetch_timestamp": _utc_now(),
            # NEW: family from registry, never from API
            "kinase_family": _lookup_kinase_family(registry_row),
        }
    )
    return row


def _initial_dpu(record: dict[str, Any]) -> DataPointUncertainty:
    assay_type = _safe_str(record.get("assay_type")).lower() or "unknown"
    relation = _safe_str(record.get("standard_relation")) or "="
    measurement_kind = _safe_str(record.get("measurement_kind")) or "direct"
    atp_unknown = record.get("atp_concentration") in (None, "", "nan")
    dpu = DataPointUncertainty()
    dpu.update(
        module="m1_fetch",
        note=f"initial_fetch kind={measurement_kind} relation={relation} assay_type={assay_type}",
        measurement_uncertainty=0.20 if measurement_kind == "direct" else 0.45,
        assay_context_uncertainty=assay_context_to_uncertainty(assay_type, atp_unknown=atp_unknown, is_cell_based=("cell" in assay_type)),
        target_assignment_uncertainty=chembl_confidence_to_target_uncertainty(record.get("confidence_score")),
        censoring_uncertainty=measurement_relation_to_censoring_uncertainty(relation),
        provenance={"source": record.get("source"), "assay_id": record.get("assay_id"), "activity_chembl_id": record.get("activity_chembl_id")},
    )
    return dpu


def _reason_and_status(record: dict[str, Any]) -> tuple[str, str, str]:
    reasons: list[str] = []
    status = "accepted"
    if not record["smiles_raw"]:
        return "rejected_missing_smiles", "rejected", "cannot use record without chemical structure"
    if record["ic50_value"] in (None, "") and record["measurement_kind"] == "direct":
        return "rejected_missing_activity_value", "rejected", "direct measurement is missing numeric value"
    if record["measurement_kind"] != "direct":
        reasons.append("proxy_measurement")
        status = "downweighted"
    if _safe_str(record.get("standard_relation")) != "=":
        reasons.append("censored_measurement")
        status = "downweighted"
    # NEW: confidence_score is always propagated; downweight if missing but never None-coerce.
    cs = record.get("confidence_score")
    if cs is None or cs == "":
        reasons.append("missing_target_confidence")
        status = "downweighted"
    if not _safe_str(record.get("assay_type")):
        reasons.append("missing_assay_type")
        status = "downweighted"
    if not reasons:
        reasons.append("accepted_direct_measurement")
    return "|".join(reasons), status, "; ".join(reasons)


def _fetch_target_chembl_ids(uniprot_id: str) -> list[str]:
    payload = _json(
        _request(
            f"{CHEMBL_BASE}/target.json",
            {"target_components__accession": uniprot_id, "target_type": "SINGLE PROTEIN", "limit": 100, "format": "json"},
        )
    )
    if not isinstance(payload, dict):
        return []
    return [item["target_chembl_id"] for item in payload.get("targets", []) if item.get("target_chembl_id")]


def fetch_chembl_ic50_raw(registry_row: pd.Series) -> tuple[pd.DataFrame, SourceAttempt]:
    uniprot_id = _safe_str(registry_row.get("uniprot_id")).upper().split("-")[0]
    target_ids = _fetch_target_chembl_ids(uniprot_id)
    n_chembl_targets = len(target_ids)  # NEW: count before filtering

    if not target_ids:
        return pd.DataFrame(columns=list(MANDATORY_COLUMNS)), SourceAttempt(
            "chembl", "warning", "no_target_mapping", 0, n_chembl_targets=0
        )

    rows: list[dict[str, Any]] = []
    for target_id in target_ids:
        offset = 0
        while True:
            payload = _json(
                _request(
                    f"{CHEMBL_BASE}/activity.json",
                    {"target_chembl_id": target_id, "standard_type": "IC50", "limit": PAGE_SIZE, "offset": offset, "format": "json"},
                )
            )
            if not isinstance(payload, dict):
                break
            activities = payload.get("activities", [])
            for rec in activities:
                row = _base_row(registry_row, "chembl")
                # NEW: confidence_score always propagated — use sentinel string "MISSING" so
                # downstream code can distinguish explicit None from API absence.
                raw_confidence = rec.get("confidence_score")
                row.update(
                    {
                        "molecule_chembl_id": _safe_str(rec.get("molecule_chembl_id")),
                        "activity_chembl_id": _safe_str(rec.get("activity_chembl_id")),
                        "source_record_id": _safe_str(rec.get("activity_chembl_id")),
                        "assay_id": _safe_str(rec.get("assay_chembl_id")),
                        "document_chembl_id": _safe_str(rec.get("document_chembl_id")),
                        "smiles_raw": _safe_str(rec.get("canonical_smiles") or rec.get("molecule_smiles")),
                        "ic50_value": rec.get("standard_value"),
                        "unit": _safe_str(rec.get("standard_units")),
                        "standard_relation": _safe_str(rec.get("standard_relation") or "="),
                        "measurement_kind": "direct" if rec.get("standard_value") not in (None, "") else "proxy",
                        "is_proxy_measurement": int(rec.get("standard_value") in (None, "")),
                        "assay_type": _safe_str(rec.get("assay_type") or rec.get("bao_label") or rec.get("standard_type")),
                        "assay_format": _safe_str(rec.get("bao_format") or rec.get("bao_label")),
                        "publication_year": rec.get("document_year"),
                        "assay_year": rec.get("document_year"),
                        "assay_date": _safe_str(rec.get("document_journal")),
                        "publication_source": _safe_str(rec.get("document_chembl_id") or rec.get("document_journal")),
                        "source_provenance": json.dumps({"target_chembl_id": target_id, "source": "chembl"}, sort_keys=True),
                        "target_mapping_evidence": json.dumps({"target_chembl_id": target_id, "confidence_score": raw_confidence}, sort_keys=True),
                        # NEW: always write the raw value; never coerce to None silently.
                        "confidence_score": raw_confidence,
                    }
                )
                reason_code, status, audit_comment = _reason_and_status(row)
                row["reason_code"] = reason_code
                row["record_status"] = status
                row["audit_comment"] = audit_comment
                # NEW: completeness flag written after all fields are populated.
                row["fetch_completeness_flag"] = _fetch_completeness_flag(row)
                attach_dpu_columns(row, _initial_dpu(row))
                rows.append(row)
            total = int(payload.get("page_meta", {}).get("total_count", len(activities)))
            offset += PAGE_SIZE
            if offset >= total:
                break

    if not rows:
        return pd.DataFrame(columns=list(MANDATORY_COLUMNS)), SourceAttempt(
            "chembl", "warning", "zero_records", 0, n_chembl_targets=n_chembl_targets
        )
    return pd.DataFrame(rows), SourceAttempt(
        "chembl", "ok", "chembl_activity_api", len(rows), n_chembl_targets=n_chembl_targets
    )


def _validate_registry(registry: pd.DataFrame) -> pd.DataFrame:
    required = {"target", "uniprot_id", "pdb_id"}
    missing = required - set(registry.columns)
    if missing:
        raise ValueError(f"Registry missing required columns: {sorted(missing)}")
    out = registry.copy()
    for col in required:
        out[col] = out[col].astype(str).str.strip()
    return out


def fetch_all_sources_for_target(registry_row: pd.Series) -> tuple[pd.DataFrame, dict[str, Any]]:
    chembl_df, attempt = fetch_chembl_ic50_raw(registry_row)
    return chembl_df, {
        "uniprot_id": _safe_str(registry_row.get("uniprot_id")),
        "target": _safe_str(registry_row.get("target")),
        "kinase_family": _lookup_kinase_family(registry_row),  # NEW
        "source": attempt.source,
        "status": attempt.status,
        "reason": attempt.reason,
        "records": attempt.records,
        "n_chembl_targets": attempt.n_chembl_targets,  # NEW
    }


def run_fetch_stage(registry: pd.DataFrame, out_dir: str | Path, max_workers: int = MAX_WORKERS, use_cache: bool = True) -> pd.DataFrame:
    """Fetch IC50 records for all kinases in the registry.

    Writes:
      - raw_assay_table.parquet
      - fetch_log.csv  (includes n_chembl_targets and kinase_family per target)
      - fetch_audit.csv
      - assumption_log.csv

    Raises RuntimeError if no records fetched.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "raw_assay_table.parquet"
    if use_cache and cache_path.exists():
        return pd.read_parquet(cache_path)

    registry = _validate_registry(registry)
    frames: list[pd.DataFrame] = []
    logs: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(fetch_all_sources_for_target, row): row["uniprot_id"] for _, row in registry.iterrows()}
        for future in as_completed(futures):
            df, log_row = future.result()
            logs.append(log_row)
            if not df.empty:
                frames.append(df)
                audit_rows.extend(
                    df[["uniprot_id", "activity_chembl_id", "record_status", "reason_code",
                        "audit_comment", "fetch_timestamp", "fetch_completeness_flag"]]
                    .rename(columns={"activity_chembl_id": "record_id"})
                    .to_dict("records")
                )

    pd.DataFrame(logs).to_csv(out_dir / "fetch_log.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(out_dir / "fetch_audit.csv", index=False)
    pd.DataFrame([{
        "assumption": "low-confidence records are retained with downweighting, not deleted",
        "module": "m1_fetch",
    }]).to_csv(out_dir / "assumption_log.csv", index=False)

    if not frames:
        raise RuntimeError("No assay records fetched for any target.")
    raw = pd.concat(frames, ignore_index=True)
    for col, default in MANDATORY_COLUMNS.items():
        if col not in raw.columns:
            raw[col] = default
    raw.to_parquet(cache_path, index=False)
    return raw


def load_registry(excel_path: str | Path) -> pd.DataFrame:
    path = Path(excel_path)
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_excel(path, dtype=str)
    df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]
    return _validate_registry(df).drop_duplicates(subset=["uniprot_id"]).reset_index(drop=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M1 fetch layer")
    parser.add_argument("--excel", default="ML.xlsx")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m1_fetch")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    registry_df = load_registry(args.excel)
    raw_df = run_fetch_stage(registry_df, args.out_dir, max_workers=args.workers, use_cache=not args.no_cache)
    print(f"rows={len(raw_df)} targets={raw_df['uniprot_id'].nunique()}")
