# CHANGES: Added tanimoto_to_nearest_train (NaN placeholder, filled in m16);
# scaffold_id (sha256[:8] of Murcko scaffold); activity_cliff_pair_flag (1 if this molecule
# is part of an activity cliff pair: pIC50 diff > 1.5, Tanimoto > 0.6 within kinase).
# All new features stored in HDF5 group. Core_features fallback preserved.
# PRESERVED: conformer generation, MMFF minimization, strict failure reporting.

from __future__ import annotations

import hashlib
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

log = logging.getLogger("m9_ligand_features")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

FP_BITS = 2048
FP_RADIUS = 2
N_CONFORMERS = 8

# Activity cliff thresholds.
_CLIFF_PIC50_DELTA = 1.5
_CLIFF_TANIMOTO_THRESHOLD = 0.6


def _core_features(mol: Chem.Mol) -> dict[str, np.ndarray]:
    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, FP_BITS)
    fp_arr = np.zeros(FP_BITS, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, fp_arr)
    physchem = np.array(
        [
            Descriptors.ExactMolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            rdMolDescriptors.CalcNumRotatableBonds(mol),
        ],
        dtype=np.float32,
    )
    return {"fingerprint": fp_arr, "physchem": physchem}


def _murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) or ""
    except Exception:
        return ""


def _scaffold_id(smiles: str) -> str:
    """Return 8-char sha256 of Murcko scaffold SMILES. Empty string if invalid."""
    scaffold = _murcko_scaffold_smiles(smiles)
    if not scaffold:
        return ""
    return hashlib.sha256(scaffold.encode("utf-8")).hexdigest()[:8]


def _conformer_features(smiles: str) -> tuple[dict[str, np.ndarray], list[str]]:
    warnings: list[str] = []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid_smiles")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=N_CONFORMERS, params=params))
    if not conf_ids:
        warnings.append("no_conformers_embedded")
    strain = []
    desc = []
    for conf_id in conf_ids:
        props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94")
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, props, confId=int(conf_id)) if props is not None else None
        if ff is None:
            strain.append(np.nan)
            warnings.append("mmff_failed")
        else:
            ff.Minimize(maxIts=200)
            strain.append(float(ff.CalcEnergy()))
        conf = mol_h.GetConformer(int(conf_id))
        coords = np.asarray(conf.GetPositions(), dtype=np.float32)
        desc.append([Descriptors.MolLogP(mol), Descriptors.TPSA(mol), float(np.std(coords))])
    core = _core_features(mol)
    if not desc:
        return {
            **core,
            "descriptor_mean": np.full(3, np.nan, dtype=np.float32),
            "descriptor_max": np.full(3, np.nan, dtype=np.float32),
            "strain_energy": np.array([], dtype=np.float32),
            "strain_energy_mean": np.array([np.nan], dtype=np.float32),
            "n_conformers": np.array([0], dtype=np.int32),
            "feature_quality": np.array([0.5], dtype=np.float32),
            "ligand_feature_flags": np.array([1, 0, 1], dtype=np.int32),
            # NEW: placeholders even when conformers fail.
            "tanimoto_to_nearest_train": np.array([np.nan], dtype=np.float32),
            "scaffold_id_bytes": np.frombuffer(b"\x00" * 8, dtype=np.uint8),
            "activity_cliff_pair_flag": np.array([0], dtype=np.int32),
        }, warnings
    desc_arr = np.asarray(desc, dtype=np.float32)
    strain_arr = np.asarray(strain, dtype=np.float32)
    quality = 1.0 if len(conf_ids) >= 3 and not np.all(np.isnan(strain_arr)) else 0.7
    return {
        **core,
        "descriptor_mean": np.nanmean(desc_arr, axis=0).astype(np.float32),
        "descriptor_max": np.nanmax(desc_arr, axis=0).astype(np.float32),
        "strain_energy": strain_arr,
        "strain_energy_mean": np.array([np.nanmean(strain_arr)], dtype=np.float32),
        "n_conformers": np.array([len(conf_ids)], dtype=np.int32),
        "feature_quality": np.array([quality], dtype=np.float32),
        "ligand_feature_flags": np.array([1, int(len(conf_ids) > 0), int(not np.all(np.isnan(strain_arr)))], dtype=np.int32),
        # NEW: placeholders filled at build time; tanimoto_to_nearest_train filled in m16.
        "tanimoto_to_nearest_train": np.array([np.nan], dtype=np.float32),
        "scaffold_id_bytes": np.frombuffer(b"\x00" * 8, dtype=np.uint8),  # filled below per call
        "activity_cliff_pair_flag": np.array([0], dtype=np.int32),  # filled in _worker
    }, warnings


def _activity_cliff_pair_flag(
    inchikey: str,
    smiles: str,
    pic50: float,
    kinase_group: pd.DataFrame,
) -> int:
    """Return 1 if this molecule is part of an activity cliff pair within the kinase group.

    Cliff pair: |pIC50 diff| > 1.5 AND Tanimoto > 0.6.
    Returns 0 on any failure.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or np.isnan(pic50):
        return 0
    query_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, FP_RADIUS, FP_BITS)
    for _, nb in kinase_group.iterrows():
        if nb.get("inchikey") == inchikey:
            continue
        try:
            nb_pic50 = float(nb.get("pIC50_mean", nb.get("pIC50", float("nan"))))
        except (TypeError, ValueError):
            continue
        if np.isnan(nb_pic50) or abs(pic50 - nb_pic50) <= _CLIFF_PIC50_DELTA:
            continue
        nb_mol = Chem.MolFromSmiles(str(nb.get("canonical_smiles") or ""))
        if nb_mol is None:
            continue
        nb_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(nb_mol, FP_RADIUS, FP_BITS)
        if DataStructs.TanimotoSimilarity(query_fp, nb_fp) > _CLIFF_TANIMOTO_THRESHOLD:
            return 1
    return 0


def _worker(smiles: str, inchikey: str, scaffold_str: str, cliff_flag: int):
    """Compute conformer and core features for one molecule.

    Args:
        smiles: Canonical SMILES.
        inchikey: Molecule identifier.
        scaffold_str: 8-char scaffold ID.
        cliff_flag: Pre-computed activity cliff flag (0/1).
    """
    try:
        features, warnings = _conformer_features(smiles)
        # Write scaffold_id and cliff flag (tanimoto_to_nearest_train stays NaN until m16).
        scaffold_bytes = scaffold_str.encode("utf-8")[:8].ljust(8, b"\x00")
        features["scaffold_id_bytes"] = np.frombuffer(scaffold_bytes, dtype=np.uint8).copy()
        features["activity_cliff_pair_flag"] = np.array([cliff_flag], dtype=np.int32)
        return inchikey, True, features, warnings
    except Exception as exc:
        return inchikey, False, {}, [str(exc)]


def build_ligand_feature_store(
    training_table: pd.DataFrame,
    out_dir: str | Path,
    max_workers: Optional[int] = None,
    strict: bool = False,
) -> str:
    """Build per-molecule feature store in HDF5 format.

    Adds (new):
      - tanimoto_to_nearest_train: NaN placeholder (float32 scalar); filled in m16.
      - scaffold_id_bytes: 8-byte scaffold hash (uint8 array).
      - activity_cliff_pair_flag: 1 if molecule is in a cliff pair (int32 scalar).

    Writes:
      - ligand_features.h5
      - feature_build_log.csv
      - missing_feature_report.csv
      - assumption_audit.csv

    Raises RuntimeError if training_table is empty. Raises RuntimeError if strict=True
    and any molecules fail featurization.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if training_table.empty:
        raise RuntimeError("Ligand feature stage requires non-empty training table")

    molecules = training_table[["inchikey", "canonical_smiles"]].dropna().drop_duplicates("inchikey")

    # Pre-compute scaffold IDs and activity cliff flags (require pIC50 + kinase context).
    # Build a lightweight per-kinase lookup for cliff detection.
    has_kinase = "uniprot_id" in training_table.columns and "pIC50" in training_table.columns
    cliff_flag_map: dict[str, int] = {}
    scaffold_id_map: dict[str, str] = {}
    for _, row in molecules.iterrows():
        scaffold_id_map[row["inchikey"]] = _scaffold_id(str(row["canonical_smiles"]))

    if has_kinase:
        for uid, grp in training_table.groupby("uniprot_id"):
            for _, row in grp.iterrows():
                ik = str(row.get("inchikey", ""))
                if ik in cliff_flag_map:
                    continue
                try:
                    pic50 = float(row.get("pIC50_mean", row.get("pIC50", float("nan"))))
                except (TypeError, ValueError):
                    pic50 = float("nan")
                cliff_flag_map[ik] = _activity_cliff_pair_flag(
                    inchikey=ik,
                    smiles=str(row.get("canonical_smiles") or ""),
                    pic50=pic50,
                    kinase_group=grp[["inchikey", "canonical_smiles", "pIC50_mean", "pIC50"]],
                )

    feature_path = out_dir / "ligand_features.h5"
    build_rows = []
    missing_rows = []
    workers = max_workers or min(8, os.cpu_count() or 4)

    with h5py.File(feature_path, "w") as handle:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    _worker,
                    row["canonical_smiles"],
                    row["inchikey"],
                    scaffold_id_map.get(row["inchikey"], ""),
                    cliff_flag_map.get(row["inchikey"], 0),
                ): row["inchikey"]
                for _, row in molecules.iterrows()
            }
            for future in as_completed(futures):
                inchikey, success, features, warnings = future.result()
                build_rows.append({"inchikey": inchikey, "success": success, "warnings": "|".join(warnings)})
                if success:
                    grp = handle.create_group(inchikey)
                    for key, value in features.items():
                        grp.create_dataset(key, data=value, compression="gzip", compression_opts=4)
                    grp.attrs["warnings"] = json.dumps(warnings)
                    grp.attrs["feature_provenance"] = "rdkit_conformer_ensemble_with_core_fallback"
                    grp.attrs["scaffold_id"] = scaffold_id_map.get(inchikey, "")
                    grp.attrs["tanimoto_to_nearest_train_filled"] = "false"  # sentinel for m16
                else:
                    missing_rows.append({"inchikey": inchikey, "reason": "|".join(warnings)})

    pd.DataFrame(build_rows).to_csv(out_dir / "feature_build_log.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(out_dir / "missing_feature_report.csv", index=False)
    pd.DataFrame(build_rows).assign(
        audit_reason="core_features_preserved_even_when_conformers_partial_tanimoto_placeholder_filled_in_m16"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    if strict and missing_rows:
        raise RuntimeError(f"{len(missing_rows)} molecules failed featurization")
    return str(feature_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M9 ligand features")
    parser.add_argument("--training", default="./pipeline_outputs/m8_sampling/final_training_table.parquet")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m9_ligand_features")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    table = pd.read_parquet(args.training)
    path = build_ligand_feature_store(table, args.out_dir, max_workers=args.workers, strict=args.strict)
    print(path)
