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
SPARSE_LIGAND_THRESHOLD = 20
SPARSE_OVERSAMPLE_FACTOR = 1.5
RATIO_DEVIATION_THRESHOLD = 0.5


def _potency_weight(pic50: float) -> float:
    if np.isnan(pic50):
        return 0.5
    return float(np.clip((pic50 - 4.0) / 4.0, 0.3, 1.5))


def _coherent_weight(row: pd.Series) -> tuple[float, dict]:
    dpu = DataPointUncertainty.from_json(row.get("dpu_json"))
    label_conf = float(pd.to_numeric(pd.Series([row.get("label_confidence")]), errors="coerce").fillna(dpu.label_weight()).iloc[0])
    negative_conf = float(pd.to_numeric(pd.Series([row.get("negative_confidence")]), errors="coerce").fillna(1.0).iloc[0])
    assay_weight = float(pd.to_numeric(pd.Series([row.get("assay_weight")]), errors="coerce").fillna(1.0).iloc[0])
    pains_weight = float(pd.to_numeric(pd.Series([row.get("pains_weight")]), errors="coerce").fillna(1.0).iloc[0])
    ambiguity_penalty = 1.0 - float(pd.to_numeric(pd.Series([row.get("ambiguous_probability_mass")]), errors="coerce").fillna(0.0).iloc[0]) * 0.5
    potency = _potency_weight(float(pd.to_numeric(pd.Series([row.get("pIC50")]), errors="coerce").fillna(np.nan).iloc[0]))
    reliability = dpu.label_weight()
    weight = reliability * label_conf * negative_conf * assay_weight * pains_weight * ambiguity_penalty * potency
    return float(np.clip(weight, 0.01, 3.0)), {
        "reliability": reliability,
        "label_confidence": label_conf,
        "negative_confidence": negative_conf,
        "assay_weight": assay_weight,
        "pains_weight": pains_weight,
        "ambiguity_penalty": ambiguity_penalty,
        "potency_weight": potency,
    }


def _assign_data_regime(row: pd.Series) -> str:
    if "sparse_data_regime" in row.index:
        value = pd.to_numeric(pd.Series([row.get("sparse_data_regime", 0)]), errors="coerce").fillna(0).iloc[0]
        return "sparse" if int(value) == 1 else "standard"
    n_act = pd.to_numeric(pd.Series([row.get("kinase_n_actives", 0)]), errors="coerce").fillna(0).iloc[0]
    n_inact = pd.to_numeric(pd.Series([row.get("kinase_n_inactives", 0)]), errors="coerce").fillna(0).iloc[0]
    n = int(n_act) + int(n_inact)
    return "sparse" if n < SPARSE_LIGAND_THRESHOLD else "standard"


def run_sampling_stage(
    label_table: pd.DataFrame,
    negative_table: pd.DataFrame,
    out_dir: str | Path,
    include_ambiguous: bool = True,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if label_table.empty:
        raise RuntimeError("M8 requires non-empty label table")

    positives = label_table.copy()
    if not include_ambiguous:
        positives = positives[positives["activity_label"] != "ambiguous"].copy()
    positives["sample_origin"] = "measured"

    negatives = negative_table.copy() if not negative_table.empty else pd.DataFrame(columns=positives.columns)
    final_df = pd.concat([positives, negatives], ignore_index=True, sort=False)
    if final_df.empty:
        raise RuntimeError("No rows available for training assembly")

    for col in REQUIRED:
        if col not in final_df.columns:
            final_df[col] = "" if col in {"dpu_json", "provenance"} else ("medium" if col == "triage_tier" else 0.5)

    for text_col in ["uniprot_id", "canonical_smiles", "inchikey", "activity_label", "sample_origin", "triage_tier", "provenance"]:
        if text_col in final_df.columns:
            final_df[text_col] = final_df[text_col].fillna("").astype(str)

    final_df["data_regime"] = final_df.apply(_assign_data_regime, axis=1)

    sample_weights = []
    kinase_family_weights = []
    weight_parts = []
    for _, row in final_df.iterrows():
        weight, parts = _coherent_weight(row)
        kfw = SPARSE_OVERSAMPLE_FACTOR if row.get("data_regime") == "sparse" else 1.0
        weight = float(np.clip(weight * kfw, 0.01, 3.0))
        sample_weights.append(weight)
        kinase_family_weights.append(kfw)
        weight_parts.append(json.dumps({**parts, "kinase_family_weight": kfw}, sort_keys=True))

    final_df["sample_weight"] = sample_weights
    final_df["kinase_family_weight"] = kinase_family_weights
    final_df["weight_components"] = weight_parts
    final_df["classification_train_weight"] = (
        final_df["sample_weight"]
        * pd.to_numeric(final_df.get("classification_weight", 0.0), errors="coerce").fillna(0.0)
    )
    final_df["regression_train_weight"] = (
        final_df["sample_weight"]
        * pd.to_numeric(final_df.get("regression_weight", 1.0), errors="coerce").fillna(1.0)
    )
    final_df["uncertainty_train_weight"] = (
        final_df["sample_weight"]
        * (1.0 - pd.to_numeric(final_df["uncertainty_overall"], errors="coerce").fillna(0.5))
    )

    final_df.to_parquet(out_dir / "final_training_table.parquet", index=False)
    final_df[[
        "uniprot_id", "inchikey", "activity_label", "sample_origin",
        "sample_weight", "kinase_family_weight", "data_regime",
        "weight_components", "triage_tier"
    ]].to_csv(out_dir / "sampling_audit.csv", index=False)

    ratio_rows = []
    for uid, grp in final_df.groupby("uniprot_id"):
        n_actives = int((grp["activity_label"] == "active").sum())
        n_inactives = int((grp["activity_label"] == "inactive").sum())
        actual_ratio = float(n_inactives) / float(n_actives) if n_actives > 0 else float("nan")
        ratio_dev_flag = int(abs(actual_ratio - 2.0) > RATIO_DEVIATION_THRESHOLD) if not np.isnan(actual_ratio) else 1
        ratio_rows.append({
            "uniprot_id": uid,
            "n_actives": n_actives,
            "n_inactives": n_inactives,
            "actual_ratio_inactives_per_active": actual_ratio,
            "ratio_deviation_flag": ratio_dev_flag,
        })
    pd.DataFrame(ratio_rows).to_csv(out_dir / "ratio_feasibility_report.csv", index=False)

    with open(out_dir / "loss_config.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "classification_loss": "soft_bce",
                "regression_loss": "heteroscedastic_huber",
                "weighting_principle": "shared_uncertainty_object_not_independent_heuristic_products",
                "sparse_kinase_oversampling_factor": SPARSE_OVERSAMPLE_FACTOR,
            },
            handle,
            indent=2,
        )

    final_df[[
        "uniprot_id", "inchikey", "sample_weight", "kinase_family_weight",
        "data_regime", "weight_components"
    ]].assign(
        audit_reason="weights_derived_from_shared_uncertainty_object_sparse_kinases_oversampled"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    return final_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M8 sampling layer")
    parser.add_argument("--labels", default="./pipeline_outputs/m6_labels/label_table.parquet")
    parser.add_argument("--negatives", default="./pipeline_outputs/m7_negatives/negative_table.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m8_sampling")
    parser.add_argument("--no-ambiguous", action="store_true")
    args = parser.parse_args()

    labels = pd.read_parquet(args.labels)
    try:
        negatives = pd.read_parquet(args.negatives)
    except Exception:
        negatives = pd.DataFrame()
    table = run_sampling_stage(labels, negatives, args.out_dir, include_ambiguous=not args.no_ambiguous)
    print(f"rows={len(table)}")
