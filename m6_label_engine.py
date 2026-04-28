# CHANGES: Added label_noise_proxy (abs(pIC50 - threshold) / threshold_std — low = near-boundary);
# kinase_n_actives, kinase_n_inactives, active_fraction per kinase for stratification.
# PRESERVED: threshold logic, soft-label computation, ambiguous zone handling.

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

GLOBAL_THRESHOLD = 6.0
GLOBAL_THRESHOLD_STD = 0.5


def _kinase_threshold(group: pd.DataFrame) -> tuple[float, float, str]:
    values = pd.to_numeric(group["pIC50"], errors="coerce").dropna()
    quality = pd.to_numeric(group["label_confidence"], errors="coerce").fillna(0.5)
    if len(values) >= 12 and quality.mean() >= 0.45:
        local_mean = float(np.average(values, weights=quality.loc[values.index]))
        shrink = len(values) / (len(values) + 20.0)
        threshold = shrink * local_mean + (1.0 - shrink) * GLOBAL_THRESHOLD
        local_std = float(values.std(ddof=0)) if len(values) > 1 else GLOBAL_THRESHOLD_STD
        return float(np.clip(threshold, 5.0, 7.5)), local_std, "shrunk_local_threshold"
    return GLOBAL_THRESHOLD, GLOBAL_THRESHOLD_STD, "global_prior_threshold"


def _activity_probability(pic50_mean: float, pic50_std: float, threshold: float) -> float:
    effective_std = max(pic50_std if not np.isnan(pic50_std) else GLOBAL_THRESHOLD_STD, 0.25)
    z = (pic50_mean - threshold) / effective_std
    return float(1.0 / (1.0 + np.exp(-z)))


def _assay_weight(dpu: DataPointUncertainty) -> float:
    return float(np.clip((1.0 - dpu.assay_context_uncertainty) * (1.0 - 0.3 * dpu.measurement_uncertainty), 0.05, 1.0))


def _label_noise_proxy(pic50_mean: float, threshold: float, threshold_std: float) -> float:
    """Compute label noise proxy = abs(pIC50 - threshold) / threshold_std.

    High values → compound is far from decision boundary → label is more reliable.
    Low values (< 0.5) → near-boundary → label is uncertain.
    Returns NaN if threshold_std is zero.
    """
    if threshold_std <= 0 or np.isnan(threshold_std) or np.isnan(pic50_mean):
        return float("nan")
    return float(abs(pic50_mean - threshold) / threshold_std)


def run_label_engine(validated_assay: pd.DataFrame, retained_kinases: pd.DataFrame, out_dir: str | Path) -> pd.DataFrame:
    """Assign soft and hard activity labels per compound-kinase pair.

    Adds columns:
      - label_noise_proxy: distance from threshold in units of threshold_std.
      - kinase_n_actives: per-kinase count of soft-active rows (prob >= 0.8).
      - kinase_n_inactives: per-kinase count of soft-inactive rows (prob <= 0.2).
      - active_fraction: kinase_n_actives / (kinase_n_actives + kinase_n_inactives).

    Writes:
      - label_table.parquet
      - threshold_audit.csv
      - ambiguous_zone_report.csv
      - assumption_audit.csv

    Raises RuntimeError if no validated retained rows exist.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    retained_uids = set(retained_kinases["uniprot_id"].astype(str))
    df = validated_assay[
        validated_assay["validation_status"].isin(["valid", "borderline"])
        & validated_assay["uniprot_id"].astype(str).isin(retained_uids)
    ].copy()
    if df.empty:
        raise RuntimeError("No validated retained rows for label construction")

    threshold_rows = []
    threshold_map: dict[str, tuple[float, float, str]] = {}
    for uid, group in df.groupby("uniprot_id"):
        threshold_map[str(uid)] = _kinase_threshold(group)
        thr, thr_std, method = threshold_map[str(uid)]
        threshold_rows.append({
            "uniprot_id": uid,
            "threshold": thr,
            "threshold_std": thr_std,
            "method": method,
            "n_samples": len(group),
        })

    records = []
    for _, row in df.iterrows():
        dpu = DataPointUncertainty.from_json(row.get("dpu_json"))
        threshold, threshold_std, method = threshold_map[str(row["uniprot_id"])]
        pic50_mean = float(row.get("pIC50_mean", row.get("pIC50")))
        pic50_std = float(row.get("pIC50_std")) if pd.notna(row.get("pIC50_std")) else np.nan
        prob = _activity_probability(pic50_mean, pic50_std, threshold)
        ambiguity = 1.0 - abs(prob - 0.5) * 2.0
        dpu.update("m6_label_engine", note=f"soft_label threshold={threshold:.2f} prob={prob:.3f}")
        out = row.to_dict()
        out.update(
            {
                "threshold_used": threshold,
                "threshold_std": threshold_std,
                "threshold_method": method,
                "regression_target": pic50_mean,
                "y": pic50_mean,
                "soft_activity_label": prob,
                "activity_label": "active" if prob >= 0.8 else ("inactive" if prob <= 0.2 else "ambiguous"),
                "classification_weight": float(np.clip((1.0 - ambiguity) * dpu.label_weight(), 0.0, 1.0)),
                "regression_weight": float(np.clip(dpu.label_weight(), 0.05, 1.0)),
                "assay_weight": _assay_weight(dpu),
                "label_confidence": float(np.clip(dpu.label_weight(), 0.05, 1.0)),
                "triage_tier": dpu.confidence_tier,
                "label_metadata": json.dumps({
                    "threshold": threshold,
                    "threshold_std": threshold_std,
                    "method": method,
                    "ambiguity": ambiguity,
                }, sort_keys=True),
                # NEW:
                "label_noise_proxy": _label_noise_proxy(pic50_mean, threshold, threshold_std),
            }
        )
        out["classification_eligible"] = int(out["classification_weight"] > 0.05)
        out["regression_eligible"] = 1
        out["ambiguous_probability_mass"] = ambiguity
        out["dpu_json"] = dpu.to_json()
        out["uncertainty_overall"] = dpu.overall_uncertainty()
        records.append(out)

    out_df = pd.DataFrame(records)

    # NEW: per-kinase label counts added back to every row for stratification.
    def _kinase_label_counts(sub: pd.DataFrame) -> pd.DataFrame:
        n_actives = int((sub["soft_activity_label"] >= 0.8).sum())
        n_inactives = int((sub["soft_activity_label"] <= 0.2).sum())
        total_bi = n_actives + n_inactives
        sub = sub.copy()
        sub["kinase_n_actives"] = n_actives
        sub["kinase_n_inactives"] = n_inactives
        sub["active_fraction"] = float(n_actives / total_bi) if total_bi > 0 else float("nan")
        return sub

    out_df = out_df.groupby("uniprot_id", group_keys=False).apply(_kinase_label_counts).reset_index(drop=True)
    if "uniprot_id" not in out_df.columns:
        out_df = out_df.reset_index()
    if "uniprot_id" not in out_df.columns and "index" in out_df.columns:
        out_df = out_df.rename(columns={"index": "uniprot_id"})

    pd.DataFrame(threshold_rows).to_csv(out_dir / "threshold_audit.csv", index=False)
    out_df[out_df["activity_label"] == "ambiguous"][
        ["uniprot_id", "inchikey", "soft_activity_label", "classification_weight", "regression_weight"]
    ].to_csv(out_dir / "ambiguous_zone_report.csv", index=False)
    out_df[["uniprot_id", "inchikey", "activity_label", "soft_activity_label",
             "classification_weight", "regression_weight", "triage_tier",
             "label_noise_proxy", "kinase_n_actives", "kinase_n_inactives", "active_fraction"]].assign(
        audit_reason="ambiguity_emerges_from_uncertainty_distribution"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    out_df.to_parquet(out_dir / "label_table.parquet", index=False)
    return out_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M6 label engine")
    parser.add_argument("--validated", default="./pipeline_outputs/m3_validation/validated_assay.parquet")
    parser.add_argument("--retained", default="./pipeline_outputs/m4_connectivity/retained_kinases.csv")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m6_labels")
    args = parser.parse_args()

    validated = pd.read_parquet(args.validated)
    retained = pd.read_csv(args.retained)
    labels = run_label_engine(validated, retained, args.out_dir)
    print(f"rows={len(labels)}")
