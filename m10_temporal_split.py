"""
m10_temporal_split — assign temporal train/val/test splits and add temporal_group column.

Inputs : final_training_table.parquet (or any DataFrame with year-bearing columns)
Outputs: temporal_split_assignments.parquet
         temporal_split_summary.csv
         assumption_audit.csv

Assumptions logged:
  - year_unknown rows are excluded from temporal evaluation but kept in the table
  - if >40% of rows have unknown year a high_unknown_year_warning is written
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger("m10_temporal")
if not log.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

TRAIN_MAX_YEAR = 2022
VAL_YEAR       = 2023
TEST_MIN_YEAR  = 2024
YEAR_PATTERN   = re.compile(r"\b(19\d{2}|20\d{2})\b")
HIGH_UNKNOWN_FRACTION_THRESHOLD = 0.40


# ---------------------------------------------------------------------------
# Year extraction helpers
# ---------------------------------------------------------------------------

def _extract_candidates(row: pd.Series) -> list[tuple[str, int]]:
    candidates: list[tuple[str, int]] = []
    for col in [
        "publication_year", "assay_year", "assay_date",
        "publication_source", "source_provenance",
    ]:
        value = row.get(col)
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        text = str(value).strip()
        if not text:
            continue
        try:
            year = int(float(text))
            if 1900 <= year <= 2100:
                candidates.append((col, year))
                continue
        except (TypeError, ValueError):
            pass
        for match in YEAR_PATTERN.findall(text):
            year = int(match)
            if 1900 <= year <= 2100:
                candidates.append((col, year))
    return candidates


def _resolve_year(row: pd.Series) -> tuple[Any, str]:
    candidates = _extract_candidates(row)
    if not candidates:
        return None, "no_year_found"
    years = sorted({year for _, year in candidates})
    if len(years) > 1:
        return None, "ambiguous_multiple_years"
    return years[0], f"resolved_from_{candidates[0][0]}"


def _assign_split(year: int | None) -> str:
    if year is None:
        return "year_unknown"
    if year <= TRAIN_MAX_YEAR:
        return "train"
    if year == VAL_YEAR:
        return "val"
    if year >= TEST_MIN_YEAR:
        return "test"
    return "year_unknown"


def _temporal_group(year: int | None) -> str:
    """Assign a coarse temporal group label for stratification."""
    if year is None:
        return "unknown"
    if year < 2020:
        return "pre_2020"
    if year <= 2022:
        return "2020_2022"
    if year == 2023:
        return "2023"
    return "2024_plus"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_temporal_split_stage(dataset: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    """Assign temporal train/val/test splits to every row.

    Adds columns:
        year                    — resolved integer year (None → NaN)
        year_resolution_reason  — which column it came from
        temporal_split          — train / val / test / year_unknown
        temporal_feature_banned — True for all rows (time-derived features must not
                                  be used as model inputs)
        temporal_group          — pre_2020 / 2020_2022 / 2023 / 2024_plus / unknown

    Writes:
        temporal_split_assignments.parquet
        temporal_split_summary.csv
        assumption_audit.csv   (includes high_unknown_year_warning if >40% unknown)

    Raises:
        RuntimeError if dataset is empty.
        AssertionError if any split contains rows that violate year boundaries.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if dataset.empty:
        raise RuntimeError("Temporal split stage received empty dataset")

    split_df = dataset.copy()
    years: list[Any] = []
    reasons: list[str] = []
    for _, row in split_df.iterrows():
        year, reason = _resolve_year(row)
        years.append(year)
        reasons.append(reason)

    split_df["year"]                 = years
    split_df["year_resolution_reason"] = reasons
    split_df["temporal_split"]       = [_assign_split(y) for y in years]
    split_df["temporal_feature_banned"] = True
    split_df["temporal_group"]       = [_temporal_group(y) for y in years]

    # Integrity checks on rows with known years.
    known = split_df[split_df["temporal_split"] != "year_unknown"].copy()
    if not known.empty:
        assert not (known.loc[known["temporal_split"] == "train", "year"] > TRAIN_MAX_YEAR).any(), \
            "train split contains future rows"
        assert not (known.loc[known["temporal_split"] == "val", "year"] != VAL_YEAR).any(), \
            "val split contains non-validation years"
        assert not (known.loc[known["temporal_split"] == "test", "year"] < TEST_MIN_YEAR).any(), \
            "test split contains pre-test years"

    # Unknown-year warning.
    total              = len(split_df)
    n_unknown          = (split_df["temporal_split"] == "year_unknown").sum()
    unknown_fraction   = n_unknown / total if total > 0 else 0.0
    high_unknown_warn  = unknown_fraction > HIGH_UNKNOWN_FRACTION_THRESHOLD

    # Outputs.
    split_df[
        ["uniprot_id", "inchikey", "year", "year_resolution_reason",
         "temporal_split", "temporal_group"]
    ].to_parquet(out_dir / "temporal_split_assignments.parquet", index=False)

    split_df.groupby("temporal_split")["year"].agg(
        min_year="min", max_year="max", count="count"
    ).reset_index().to_csv(out_dir / "temporal_split_summary.csv", index=False)

    assumption_rows = [
        {
            "assumption": "year_unknown_rows_kept_out_of_temporal_evaluation",
            "module": "m10_temporal",
            "n_unknown": int(n_unknown),
            "unknown_fraction": round(float(unknown_fraction), 4),
            "high_unknown_year_warning": high_unknown_warn,
        }
    ]
    if high_unknown_warn:
        log.warning(
            "high_unknown_year_warning: %.1f%% of rows lack a resolvable year",
            unknown_fraction * 100,
        )
    pd.DataFrame(assumption_rows).to_csv(out_dir / "assumption_audit.csv", index=False)

    return split_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M10 temporal split")
    parser.add_argument("--input",   required=True,
                        help="Path to final_training_table.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m10_temporal")
    args = parser.parse_args()

    df  = pd.read_parquet(args.input)
    out = run_temporal_split_stage(df, args.out_dir)
    print(out["temporal_split"].value_counts().to_string())
