# CHANGES: Added kinase_family_cluster (AGC/TK/CMGC/etc. from registry);
# cross_family_ligand_overlap (fraction of kinase ligands appearing in >=2 other families);
# sparse_data_regime flag (1 if n_unique_ligands < 20).
# PRESERVED: scaffold split logic, information score formula, retention threshold (0.25),
# exclusion logic.

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold

log = logging.getLogger("m4_connectivity")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

# Known kinase family labels; anything else → OTHER.
_KNOWN_FAMILIES = {"AGC", "TK", "CMGC", "CAMK", "CK1", "STE", "TKL", "ATYPICAL", "RGC"}

# Sparse data threshold (must match m8 usage).
SPARSE_LIGAND_THRESHOLD = 20


def _scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "FAILED"
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    return scaffold or "NO_SCAFFOLD"


def _split_from_scaffold(scaffold: str) -> str:
    digest = hashlib.sha256(scaffold.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    if bucket < 0.8:
        return "train"
    if bucket < 0.9:
        return "val"
    return "test"


def _family_column(registry: pd.DataFrame) -> str:
    for candidate in ["sequence_identity_cluster_30", "family_split_cluster", "kinase_group", "kinase_family", "target"]:
        if candidate in registry.columns:
            return candidate
    raise RuntimeError("registry lacks any family clustering column")


def _normalize_family_label(raw: Any) -> str:
    """Map raw registry family label to a canonical uppercase label.

    Unknown / missing → 'OTHER'.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return "OTHER"
    label = str(raw).strip().upper()
    return label if label in _KNOWN_FAMILIES else "OTHER"


def _lookup_kinase_family_cluster(uid: str, registry: pd.DataFrame) -> str:
    """Return the canonical kinase family cluster for a UniProt ID.

    Checks columns: kinase_family_cluster, kinase_family, kinase_group, family.
    Falls back to 'OTHER' if none found.
    """
    rows = registry[registry["uniprot_id"].astype(str) == str(uid)]
    if rows.empty:
        return "OTHER"
    for col in ["kinase_family_cluster", "kinase_family", "kinase_group", "family"]:
        if col in rows.columns:
            val = rows.iloc[0][col]
            label = _normalize_family_label(val)
            if label:
                return label
    return "OTHER"


def _kinase_score(group: pd.DataFrame, ligand_kinase_counts: pd.Series) -> dict[str, float]:
    n_ligands = max(int(group["inchikey"].nunique()), 1)
    n_scaffolds = max(int(group["scaffold"].nunique()), 1)
    mean_conf = float(pd.to_numeric(group["label_confidence"], errors="coerce").fillna(0.5).mean())
    mean_unc = float(pd.to_numeric(group["uncertainty_overall"], errors="coerce").fillna(0.5).mean())
    reuse = group["inchikey"].drop_duplicates().map(ligand_kinase_counts).fillna(1)
    mean_reuse = float(reuse.mean()) if len(reuse) else 1.0
    diversity = np.log1p(n_scaffolds) * np.log1p(n_ligands)
    evidence_strength = mean_conf * (1.0 - min(mean_unc, 0.95))
    coverage = np.log1p(mean_reuse)
    raw_score = float(diversity * max(coverage, 0.5) * max(evidence_strength, 0.05))
    shrinkage = float(n_ligands / (n_ligands + 10.0))
    posterior = raw_score * shrinkage + 0.35 * (1.0 - shrinkage)
    return {
        "n_unique_ligands": n_ligands,
        "n_unique_scaffolds": n_scaffolds,
        "mean_confidence": mean_conf,
        "mean_uncertainty": mean_unc,
        "mean_reuse": mean_reuse,
        "raw_information_score": raw_score,
        "shrunken_information_score": posterior,
    }


def _compute_cross_family_ligand_overlap(
    uid: str,
    ligand_set: set[str],
    family: str,
    uid_to_family: dict[str, str],
    uid_to_ligands: dict[str, set[str]],
) -> float:
    """Fraction of this kinase's ligands that appear in >= 2 other kinase families.

    Args:
        uid: Current kinase UniProt ID.
        ligand_set: Set of InChIKeys for this kinase.
        family: This kinase's family label.
        uid_to_family: Map from uniprot_id → family label.
        uid_to_ligands: Map from uniprot_id → set of InChIKeys.

    Returns float in [0, 1]. Returns 0.0 if ligand_set is empty.
    """
    if not ligand_set:
        return 0.0
    cross_count = 0
    for lig in ligand_set:
        families_with_lig: set[str] = set()
        for other_uid, other_ligs in uid_to_ligands.items():
            if other_uid == uid:
                continue
            if lig in other_ligs:
                families_with_lig.add(uid_to_family.get(other_uid, "OTHER"))
        if len(families_with_lig) >= 2:
            cross_count += 1
    return float(cross_count) / float(len(ligand_set))


def run_connectivity_stage(
    validated_assay: pd.DataFrame,
    registry: pd.DataFrame,
    out_dir: str | Path,
    min_information_score: float = 0.25,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score and retain kinases by ligand diversity and evidence strength.

    Adds columns:
      - kinase_family_cluster (canonical family: AGC / TK / OTHER / …)
      - cross_family_ligand_overlap (fraction of ligands shared with >=2 other families)
      - sparse_data_regime (1 if n_unique_ligands < 20)

    Writes:
      - connectivity_report.csv
      - retained_kinases.csv
      - excluded_kinases.csv
      - scaffold_overlap.parquet
      - scaffold_split_assignments.parquet
      - protein_family_split_assignments.csv
      - assumption_audit.csv

    Raises RuntimeError if no rows are usable or no kinases retained.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_like = validated_assay[validated_assay["validation_status"].isin(["valid", "borderline"])].copy()
    if valid_like.empty:
        raise RuntimeError("Connectivity stage received no usable rows")

    valid_like["scaffold"] = valid_like["canonical_smiles"].astype(str).map(_scaffold)
    valid_like["scaffold_split"] = valid_like["scaffold"].map(_split_from_scaffold)
    family_col = _family_column(registry)
    valid_like = valid_like.merge(registry[["uniprot_id", family_col]].drop_duplicates(), on="uniprot_id", how="left")
    valid_like[family_col] = valid_like[family_col].fillna("UNKNOWN_FAMILY")

    valid_like.groupby(["scaffold", "scaffold_split"]).agg(
        n_kinases=("uniprot_id", "nunique"), n_rows=("inchikey", "count")
    ).reset_index().to_parquet(out_dir / "scaffold_overlap.parquet", index=False)
    valid_like[["uniprot_id", "inchikey", "scaffold", "scaffold_split", family_col]].drop_duplicates().to_parquet(
        out_dir / "scaffold_split_assignments.parquet", index=False
    )

    # Pre-build lookup tables for cross-family overlap computation.
    uid_to_family: dict[str, str] = {}
    uid_to_ligands: dict[str, set[str]] = {}
    for uid, grp in valid_like.groupby("uniprot_id"):
        uid_to_family[str(uid)] = _lookup_kinase_family_cluster(str(uid), registry)
        uid_to_ligands[str(uid)] = set(grp["inchikey"].dropna().astype(str))

    ligand_kinase_counts = valid_like.groupby("inchikey")["uniprot_id"].nunique()
    rows: list[dict[str, Any]] = []
    for uid, group in valid_like.groupby("uniprot_id"):
        score_bits = _kinase_score(group, ligand_kinase_counts)
        weak_support = score_bits["n_unique_ligands"] < 5 or score_bits["n_unique_scaffolds"] < 3
        retain = score_bits["shrunken_information_score"] >= min_information_score

        # NEW columns.
        family_cluster = uid_to_family.get(str(uid), "OTHER")
        cross_family_overlap = _compute_cross_family_ligand_overlap(
            uid=str(uid),
            ligand_set=uid_to_ligands.get(str(uid), set()),
            family=family_cluster,
            uid_to_family=uid_to_family,
            uid_to_ligands=uid_to_ligands,
        )
        sparse_data_regime = int(score_bits["n_unique_ligands"] < SPARSE_LIGAND_THRESHOLD)

        rows.append(
            {
                "uniprot_id": uid,
                **score_bits,
                "weak_support_mode": int(weak_support),
                "retain": int(retain),
                "retention_reason": (
                    "retained_weak_support" if retain and weak_support
                    else ("retained_standard_support" if retain else "excluded_information_too_low")
                ),
                "feature_depth_tier": (
                    "minimal" if weak_support else ("reduced" if score_bits["n_unique_scaffolds"] < 10 else "full")
                ),
                # NEW:
                "kinase_family_cluster": family_cluster,
                "cross_family_ligand_overlap": cross_family_overlap,
                "sparse_data_regime": sparse_data_regime,
            }
        )

    connectivity = pd.DataFrame(rows)
    retained = connectivity[connectivity["retain"] == 1].merge(registry, on="uniprot_id", how="left")
    excluded = connectivity[connectivity["retain"] == 0].merge(registry, on="uniprot_id", how="left")
    if retained.empty:
        raise RuntimeError("No kinases retained after shrinkage-based connectivity scoring")

    connectivity.to_csv(out_dir / "connectivity_report.csv", index=False)
    retained.to_csv(out_dir / "retained_kinases.csv", index=False)
    excluded.to_csv(out_dir / "excluded_kinases.csv", index=False)
    valid_like[[family_col, "scaffold_split"]].drop_duplicates().to_csv(
        out_dir / "protein_family_split_assignments.csv", index=False
    )
    connectivity[["uniprot_id", "retain", "weak_support_mode", "shrunken_information_score",
                  "retention_reason", "kinase_family_cluster", "sparse_data_regime"]].assign(
        audit_reason="sparse_kinases_receive_shrinkage_not_hard_exclusion"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    return retained, excluded


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M4 connectivity layer")
    parser.add_argument("--validated", default="./pipeline_outputs/m3_validation/validated_assay.parquet")
    parser.add_argument("--registry", required=True)
    parser.add_argument("--out-dir", default="./pipeline_outputs/m4_connectivity")
    parser.add_argument("--min-score", type=float, default=0.25)
    args = parser.parse_args()

    validated = pd.read_parquet(args.validated)
    registry_df = pd.read_csv(args.registry)
    kept, dropped = run_connectivity_stage(validated, registry_df, args.out_dir, args.min_score)
    print(f"retained={len(kept)} excluded={len(dropped)}")
