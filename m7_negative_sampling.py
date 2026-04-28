# CHANGES: Added negative_scaffold_in_training_actives flag (scaffold appears in training actives);
# cross_kinase_active_count (how many kinases have this compound as active);
# cross_kinase_active_count_flag ("multi_kinase_active" if >= 3);
# cross-kinase negatives down-weighted by 0.5 if cross_kinase_active_count >= 3.
# PRESERVED: three negative types, false_negative_risk formula, all existing columns.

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

from uncertainty_schema import DataPointUncertainty

log = logging.getLogger("m7_negative_sampling")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

FP_RADIUS = 2
FP_BITS = 2048

# Down-weight factor for cross-kinase negatives that are active on >= 3 kinases.
_MULTI_KINASE_WEIGHT_FACTOR = 0.5
_MULTI_KINASE_ACTIVE_THRESHOLD = 3


def _fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, FP_BITS)


def _max_similarity(smiles: str, fps: list) -> float:
    if not fps:
        return 0.0
    query = _fp(smiles)
    if query is None:
        return 0.0
    return float(max(DataStructs.BulkTanimotoSimilarity(query, fps)))


def _negative_risk(similarity: float, dpu: DataPointUncertainty, threshold_distance: float) -> float:
    return float(np.clip(
        0.45 * similarity + 0.35 * dpu.overall_uncertainty() + 0.20 * np.exp(-abs(threshold_distance)),
        0.0, 1.0,
    ))


def _murcko_scaffold_hash(smiles: str) -> str:
    """Return 12-char sha256 of Murcko scaffold, or empty string if invalid."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""
    if not scaffold:
        return ""
    return hashlib.sha256(scaffold.encode("utf-8")).hexdigest()[:12]


def _decorate_negative(
    base: pd.Series,
    target_uid: str,
    negative_type: str,
    active_fps: list,
    active_scaffold_hashes: set[str],
    cross_kinase_active_count: int,
) -> dict[str, Any]:
    """Decorate a negative sample with risk, type, and new provenance fields.

    Args:
        base: Row from the label/validated table.
        target_uid: Target kinase UniProt ID.
        negative_type: 'confirmed_inactive', 'cross_kinase_negative', or 'pseudo_unmeasured'.
        active_fps: Morgan fingerprints of confirmed actives for this kinase.
        active_scaffold_hashes: Set of Murcko scaffold hashes from training actives.
        cross_kinase_active_count: How many kinases have this compound as active (from label_table).

    Adds:
      - negative_scaffold_in_training_actives (int 0/1)
      - cross_kinase_active_count (int)
      - cross_kinase_active_count_flag (str)

    For cross_kinase_negative with cross_kinase_active_count >= 3:
      - classification_weight down-weighted by _MULTI_KINASE_WEIGHT_FACTOR.
    """
    out = base.to_dict()
    dpu = DataPointUncertainty.from_json(base.get("dpu_json"))
    similarity = _max_similarity(str(base.get("canonical_smiles") or ""), active_fps)
    threshold_distance = float(base.get("threshold_used", 6.0)) - float(
        base.get("pIC50", base.get("regression_target", 0.0)) or 0.0
    )
    risk = _negative_risk(similarity, dpu, threshold_distance)
    class_penalty = {"confirmed_inactive": 0.05, "cross_kinase_negative": 0.20, "pseudo_unmeasured": 0.35}[negative_type]
    dpu.update(
        "m7_negative_sampling",
        note=f"{negative_type} similarity={similarity:.3f} risk={risk:.3f}",
        measurement_uncertainty=min(1.0, dpu.measurement_uncertainty + class_penalty),
    )

    # NEW: scaffold membership flag.
    neg_scaffold = _murcko_scaffold_hash(str(base.get("canonical_smiles") or ""))
    scaffold_in_actives = int(bool(neg_scaffold) and neg_scaffold in active_scaffold_hashes)

    # NEW: multi-kinase active flag.
    mk_flag = "multi_kinase_active" if cross_kinase_active_count >= _MULTI_KINASE_ACTIVE_THRESHOLD else "ok"

    # NEW: down-weight cross-kinase negatives that are confirmed actives on 3+ other kinases.
    base_class_weight = float(np.clip(1.0 - risk, 0.0, 1.0))
    if negative_type == "cross_kinase_negative" and cross_kinase_active_count >= _MULTI_KINASE_ACTIVE_THRESHOLD:
        base_class_weight *= _MULTI_KINASE_WEIGHT_FACTOR

    out.update(
        {
            "uniprot_id": target_uid,
            "negative_type": negative_type,
            "max_similarity_to_active": similarity,
            "false_negative_risk": risk,
            "negative_confidence": float(np.clip((1.0 - risk) * dpu.label_weight(), 0.05, 1.0)),
            "classification_eligible": int(negative_type == "confirmed_inactive" and risk < 0.7),
            "regression_eligible": 0,
            "activity_label": "inactive",
            "soft_activity_label": float(np.clip(0.05 + 0.30 * risk, 0.05, 0.49)),
            "classification_weight": base_class_weight,
            "regression_weight": 0.0,
            "sample_origin": negative_type,
            "dpu_json": dpu.to_json(),
            "uncertainty_overall": dpu.overall_uncertainty(),
            "triage_tier": dpu.confidence_tier,
            # NEW:
            "negative_scaffold_in_training_actives": scaffold_in_actives,
            "cross_kinase_active_count": cross_kinase_active_count,
            "cross_kinase_active_count_flag": mk_flag,
        }
    )
    return out


def run_negative_sampling_engine(
    label_table: pd.DataFrame,
    validated_assay: pd.DataFrame,
    out_dir: str | Path,
) -> pd.DataFrame:
    """Sample and annotate negatives for each kinase.

    Adds:
      - negative_scaffold_in_training_actives (int 0/1)
      - cross_kinase_active_count (int) — how many kinases have this inchikey as active
      - cross_kinase_active_count_flag (str) — 'multi_kinase_active' if >= 3
      Cross-kinase negatives with count >= 3 have classification_weight halved.

    Writes:
      - negative_table.parquet
      - false_negative_risk_report.csv
      - negative_sampling_report.csv
      - assumption_audit.csv

    Raises RuntimeError if label_table is empty.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if label_table.empty:
        raise RuntimeError("Cannot construct negatives from empty label table")

    valid_pool = validated_assay[validated_assay["validation_status"].isin(["valid", "borderline"])].copy()

    # NEW: pre-compute cross_kinase_active_count per inchikey (how many kinases have it active).
    active_inchikeys = label_table[label_table["soft_activity_label"] >= 0.8][["inchikey", "uniprot_id"]].drop_duplicates()
    cross_kinase_count_map: dict[str, int] = (
        active_inchikeys.groupby("inchikey")["uniprot_id"].nunique().to_dict()
        if not active_inchikeys.empty
        else {}
    )

    negative_rows = []
    risk_rows = []
    report_rows = []

    for uid, group in label_table.groupby("uniprot_id"):
        actives = group[group["soft_activity_label"] >= 0.8].copy()
        active_fps = [_fp(smiles) for smiles in actives["canonical_smiles"].dropna().astype(str).tolist()]
        active_fps = [fp for fp in active_fps if fp is not None]

        # NEW: collect scaffold hashes from training actives for this kinase.
        active_scaffold_hashes: set[str] = set()
        for smi in actives["canonical_smiles"].dropna().astype(str):
            h = _murcko_scaffold_hash(smi)
            if h:
                active_scaffold_hashes.add(h)

        report = {"uniprot_id": uid, "confirmed_inactive": 0, "cross_kinase_negative": 0, "pseudo_unmeasured": 0}

        confirmed = group[group["soft_activity_label"] <= 0.2].copy()
        for _, row in confirmed.iterrows():
            ck_count = cross_kinase_count_map.get(str(row.get("inchikey", "")), 0)
            neg = _decorate_negative(row, str(uid), "confirmed_inactive", active_fps, active_scaffold_hashes, ck_count)
            negative_rows.append(neg)
            risk_rows.append({
                "uniprot_id": uid,
                "inchikey": row.get("inchikey"),
                "negative_type": "confirmed_inactive",
                "false_negative_risk": neg["false_negative_risk"],
            })
            report["confirmed_inactive"] += 1

        measured_here = set(group["inchikey"].astype(str))
        cross_candidates = valid_pool[
            (valid_pool["uniprot_id"].astype(str) != str(uid))
            & (~valid_pool["inchikey"].astype(str).isin(measured_here))
            & (pd.to_numeric(valid_pool["pIC50"], errors="coerce") <= 5.5)
        ].drop_duplicates("inchikey")
        for _, row in cross_candidates.iterrows():
            ck_count = cross_kinase_count_map.get(str(row.get("inchikey", "")), 0)
            neg = _decorate_negative(row, str(uid), "cross_kinase_negative", active_fps, active_scaffold_hashes, ck_count)
            negative_rows.append(neg)
            risk_rows.append({
                "uniprot_id": uid,
                "inchikey": row.get("inchikey"),
                "negative_type": "cross_kinase_negative",
                "false_negative_risk": neg["false_negative_risk"],
            })
            report["cross_kinase_negative"] += 1

        if "pseudo_label_mean" in group.columns:
            pseudo = group[pd.to_numeric(group["pseudo_label_mean"], errors="coerce").fillna(1.0) <= 0.15].copy()
            for _, row in pseudo.iterrows():
                ck_count = cross_kinase_count_map.get(str(row.get("inchikey", "")), 0)
                neg = _decorate_negative(row, str(uid), "pseudo_unmeasured", active_fps, active_scaffold_hashes, ck_count)
                negative_rows.append(neg)
                risk_rows.append({
                    "uniprot_id": uid,
                    "inchikey": row.get("inchikey"),
                    "negative_type": "pseudo_unmeasured",
                    "false_negative_risk": neg["false_negative_risk"],
                })
                report["pseudo_unmeasured"] += 1
        report_rows.append(report)

    negative_df = pd.DataFrame(negative_rows)
    negative_df.to_parquet(out_dir / "negative_table.parquet", index=False)
    pd.DataFrame(risk_rows).to_csv(out_dir / "false_negative_risk_report.csv", index=False)
    pd.DataFrame(report_rows).to_csv(out_dir / "negative_sampling_report.csv", index=False)
    if not negative_df.empty:
        negative_df[["uniprot_id", "inchikey", "negative_type", "negative_confidence",
                      "false_negative_risk", "triage_tier",
                      "negative_scaffold_in_training_actives", "cross_kinase_active_count",
                      "cross_kinase_active_count_flag"]].assign(
            audit_reason="high_similarity_negatives_retained_with_downweighting_multi_kinase_actives_halved"
        ).to_csv(out_dir / "assumption_audit.csv", index=False)
    else:
        pd.DataFrame(columns=[
            "uniprot_id", "inchikey", "negative_type", "negative_confidence",
            "false_negative_risk", "audit_reason",
        ]).to_csv(out_dir / "assumption_audit.csv", index=False)
    return negative_df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M7 negative sampling")
    parser.add_argument("--labels", default="./pipeline_outputs/m6_labels/label_table.parquet")
    parser.add_argument("--validated", default="./pipeline_outputs/m3_validation/validated_assay.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m7_negatives")
    args = parser.parse_args()

    labels = pd.read_parquet(args.labels)
    validated = pd.read_parquet(args.validated)
    negatives = run_negative_sampling_engine(labels, validated, args.out_dir)
    print(f"rows={len(negatives)}")
