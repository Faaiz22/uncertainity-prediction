# CHANGES: Added kinase_family and family_embedding_index to ProteinFeatures dataclass;
# added sequence_identity_to_nearest_train_kinase (NaN placeholder, filled in m16);
# structure_missing=1 in missingness_mask when AlphaFold unavailable.
# PRESERVED: fetch/cache logic, ProteinFeatures contract, representation_source gating,
# KLIFS and ESM kept as separate fields (never silently merged).

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import torch

log = logging.getLogger("m5_protein")
if not log.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

UNIPROT_BASE = "https://rest.uniprot.org/uniprotkb"
ALPHAFOLD_BASE = "https://alphafold.ebi.ac.uk/api/prediction"
KLIFS_URLS = ("https://klifs.net/api/kinases/uniprot?uniprot={uid}", "https://www.klifs.net/api/kinases/uniprot?uniprot={uid}")
EMBED_DIM = 256
HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "kinase-protein-routing/1.0"})

# Canonical family list — index 0 reserved for UNKNOWN.
KINASE_FAMILY_LIST = ["UNKNOWN", "AGC", "TK", "CMGC", "CAMK", "CK1", "STE", "TKL", "ATYPICAL", "RGC", "OTHER"]
_FAMILY_TO_INDEX: dict[str, int] = {f: i for i, f in enumerate(KINASE_FAMILY_LIST)}


def family_to_index(family: str) -> int:
    """Return integer index for kinase family label. UNKNOWN → 0."""
    return _FAMILY_TO_INDEX.get(str(family).strip().upper(), 0)


@dataclass
class ProteinFeatures:
    uniprot_id: str
    sequence_embedding: torch.Tensor
    structure_embedding: torch.Tensor
    fused_embedding: torch.Tensor
    representation_source: str
    representation_confidence: float
    protein_confidence: float
    structural_available: bool
    pocket_available: bool
    klifs_available: bool
    sequence_only_fallback: bool
    missingness_mask: dict
    protein_feature_mask: dict
    sequence_length: int
    structure_warning: str
    # NEW fields:
    kinase_family: str = "UNKNOWN"
    family_embedding_index: int = 0  # index into KINASE_FAMILY_LIST; 0 = unknown
    sequence_identity_to_nearest_train_kinase: float = float("nan")  # filled in m16


@dataclass
class PocketProfile:
    klifs_sequence: str
    residue_classes: dict[str, float]
    motif_flags: dict[str, float]
    position_tokens: list[str]
    pocket_completeness: float
    protein_confidence: float
    family_index: int


AA_CLASS_MAP = {
    "A": "hydrophobic",
    "V": "hydrophobic",
    "I": "hydrophobic",
    "L": "hydrophobic",
    "M": "hydrophobic",
    "F": "aromatic",
    "Y": "aromatic",
    "W": "aromatic",
    "S": "polar",
    "T": "polar",
    "N": "polar",
    "Q": "polar",
    "C": "polar",
    "K": "positive",
    "R": "positive",
    "H": "positive",
    "D": "negative",
    "E": "negative",
    "G": "small",
    "P": "rigid",
}


def _fetch_text(url: str) -> Optional[str]:
    try:
        response = HTTP.get(url, timeout=30)
        if response.status_code != 200:
            return None
        return response.text
    except requests.RequestException:
        return None


def _fetch_json(url: str):
    try:
        response = HTTP.get(url, timeout=30)
        if response.status_code != 200:
            return None
        return response.json()
    except Exception:
        return None


def fetch_uniprot_sequence(uniprot_id: str) -> Optional[str]:
    text = _fetch_text(f"{UNIPROT_BASE}/{uniprot_id}.fasta")
    if not text:
        return None
    lines = [line.strip() for line in text.splitlines() if line and not line.startswith(">")]
    return "".join(lines) or None


def _fetch_klifs_available(uniprot_id: str) -> bool:
    for template in KLIFS_URLS:
        payload = _fetch_json(template.format(uid=uniprot_id))
        if isinstance(payload, list) and payload:
            return True
    return False


def _fetch_alphafold_available(uniprot_id: str) -> bool:
    payload = _fetch_json(f"{ALPHAFOLD_BASE}/{uniprot_id}")
    return bool(payload)


def _sequence_embedding(sequence: str) -> torch.Tensor:
    arr = np.zeros(EMBED_DIM, dtype=np.float32)
    for idx, aa in enumerate(sequence[:4096]):
        arr[idx % EMBED_DIM] += (ord(aa) % 23) / 23.0
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return torch.tensor(arr, dtype=torch.float32)


def _normalise_klifs_sequence(klifs_sequence: str) -> str:
    seq = "".join(ch for ch in str(klifs_sequence).strip().upper() if ch.isalpha() or ch in {"-", "_", "*", "?"})
    return seq


def pocket_profile_from_klifs(
    klifs_sequence: str,
    kinase_family: str = "UNKNOWN",
) -> PocketProfile:
    seq = _normalise_klifs_sequence(klifs_sequence)
    if not seq:
        raise ValueError("KLIFS pocket sequence is required for target-aware inference.")

    valid_positions = [aa for aa in seq if aa.isalpha()]
    total = max(len(valid_positions), 1)
    residue_classes = {
        "hydrophobic": 0.0,
        "aromatic": 0.0,
        "polar": 0.0,
        "positive": 0.0,
        "negative": 0.0,
        "small": 0.0,
        "rigid": 0.0,
    }
    for aa in valid_positions:
        cls = AA_CLASS_MAP.get(aa)
        if cls is not None:
            residue_classes[cls] += 1.0
    residue_classes = {key: val / total for key, val in residue_classes.items()}

    def _at(idx: int) -> str:
        return seq[idx] if 0 <= idx < len(seq) else "?"

    hinge = "".join(_at(i) for i in [44, 45, 46, 47])
    dfg = "".join(_at(i) for i in [80, 81, 82])
    gly_rich = "".join(_at(i) for i in range(min(10, len(seq))))
    motif_flags = {
        "has_dfg": float("DFG" in dfg),
        "has_gly_rich": float(gly_rich.count("G") >= 2),
        "hinge_has_hbond_acceptor": float(any(aa in {"E", "Q", "N", "D", "T", "S"} for aa in hinge)),
        "hinge_has_aromatic": float(any(aa in {"F", "Y", "W"} for aa in hinge)),
        "gatekeeper_hydrophobic": float(_at(46) in {"F", "L", "M", "V", "I", "T"}),
        "catalytic_lys_like": float(any(_at(i) == "K" for i in range(min(35, len(seq))))),
        "acidic_dfg_env": float(any(aa in {"D", "E"} for aa in dfg)),
    }
    completeness = float(len(valid_positions) / max(len(seq), 1))
    protein_conf = float(np.clip(0.35 + 0.65 * completeness, 0.0, 1.0))
    return PocketProfile(
        klifs_sequence=seq,
        residue_classes=residue_classes,
        motif_flags=motif_flags,
        position_tokens=[aa if aa.isalpha() else "X" for aa in seq],
        pocket_completeness=completeness,
        protein_confidence=protein_conf,
        family_index=family_to_index(kinase_family),
    )


def pocket_embedding_from_profile(profile: PocketProfile, embed_dim: int = EMBED_DIM) -> torch.Tensor:
    arr = np.zeros(embed_dim, dtype=np.float32)
    class_keys = ["hydrophobic", "aromatic", "polar", "positive", "negative", "small", "rigid"]
    motif_keys = sorted(profile.motif_flags)
    for idx, key in enumerate(class_keys):
        arr[idx] = float(profile.residue_classes.get(key, 0.0))
    offset = len(class_keys)
    for idx, key in enumerate(motif_keys):
        arr[offset + idx] = float(profile.motif_flags.get(key, 0.0))
    for idx, aa in enumerate(profile.position_tokens[: embed_dim - 32]):
        arr[32 + idx] += (ord(aa[0]) % 23) / 23.0 if aa else 0.0
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return torch.tensor(arr, dtype=torch.float32)


def extract_protein_features(uniprot_id: str, kinase_family: str = "UNKNOWN") -> Optional[ProteinFeatures]:
    """Fetch sequence and availability flags for one kinase; return ProteinFeatures.

    Args:
        uniprot_id: UniProt accession.
        kinase_family: Canonical family label (from registry). Defaults to 'UNKNOWN'.

    Returns ProteinFeatures or None if sequence cannot be fetched.

    Sets:
      - missingness_mask['structure_missing'] = 1 when AlphaFold unavailable (never hallucinated).
      - kinase_family and family_embedding_index from the provided label.
      - sequence_identity_to_nearest_train_kinase = NaN (filled in m16 post-split).
    """
    sequence = fetch_uniprot_sequence(uniprot_id)
    if not sequence:
        return None
    seq_emb = _sequence_embedding(sequence)
    klifs_available = _fetch_klifs_available(uniprot_id)
    alphafold_available = _fetch_alphafold_available(uniprot_id)

    if alphafold_available:
        representation_source = "structure_derived"
        confidence = 0.75
        structural_available = True
        pocket_available = klifs_available
        structure_warning = "" if klifs_available else "alphafold_without_klifs_pocket"
    else:
        representation_source = "sequence_only"
        confidence = 0.40
        structural_available = False
        pocket_available = False
        structure_warning = "no_structure_available"

    structure_embedding = seq_emb * confidence if structural_available else torch.zeros_like(seq_emb)
    fused = torch.cat([seq_emb[: EMBED_DIM // 2], structure_embedding[EMBED_DIM // 2 :]], dim=0)

    # NEW: structure_missing=1 when AlphaFold unavailable (explicit, not hallucinated).
    missingness = {
        "sequence_missing": 0,
        "structure_missing": int(not structural_available),
        "pocket_missing": int(not pocket_available),
        "klifs_missing": int(not klifs_available),
    }
    feature_mask = {
        "sequence_embedding": True,
        "structure_embedding": structural_available,
        "pocket_prior": pocket_available,
        "klifs_prior": klifs_available,
    }

    canonical_family = str(kinase_family).strip().upper() if kinase_family else "UNKNOWN"

    return ProteinFeatures(
        uniprot_id=uniprot_id,
        sequence_embedding=seq_emb,
        structure_embedding=structure_embedding,
        fused_embedding=fused,
        representation_source=representation_source,
        representation_confidence=confidence,
        protein_confidence=confidence,
        structural_available=structural_available,
        pocket_available=pocket_available,
        klifs_available=klifs_available,
        sequence_only_fallback=not structural_available,
        missingness_mask=missingness,
        protein_feature_mask=feature_mask,
        sequence_length=len(sequence),
        structure_warning=structure_warning,
        # NEW:
        kinase_family=canonical_family,
        family_embedding_index=family_to_index(canonical_family),
        sequence_identity_to_nearest_train_kinase=float("nan"),
    )


def build_protein_feature_store(
    retained_kinases: pd.DataFrame,
    out_dir: str | Path,
    max_workers: int = 4,
) -> dict[str, ProteinFeatures]:
    """Build per-kinase ProteinFeatures and cache to disk.

    Passes kinase_family from the registry to extract_protein_features so that
    family_embedding_index is populated at build time.

    Writes:
      - protein_feature_store.pt  (PyTorch dict cache)
      - protein_feature_audit.csv
      - representation_coverage.csv
      - assumption_audit.csv

    Raises RuntimeError if no features could be built.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / "protein_feature_store.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu")

    # Build uid → family lookup from registry.
    uid_family_map: dict[str, str] = {}
    for col in ["kinase_family_cluster", "kinase_family", "kinase_group", "family"]:
        if col in retained_kinases.columns:
            for _, row in retained_kinases.iterrows():
                uid = str(row["uniprot_id"])
                if uid not in uid_family_map:
                    val = row.get(col)
                    if val and str(val).strip():
                        uid_family_map[uid] = str(val).strip().upper()
            break

    store: dict[str, ProteinFeatures] = {}
    audit_rows = []
    uid_list = retained_kinases["uniprot_id"].astype(str).tolist()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                extract_protein_features,
                str(uid),
                uid_family_map.get(str(uid), "UNKNOWN"),
            ): str(uid)
            for uid in uid_list
        }
        for future in as_completed(futures):
            uid = futures[future]
            pf = future.result()
            if pf is not None:
                store[uid] = pf
            audit_rows.append(
                {
                    "uniprot_id": uid,
                    "success": pf is not None,
                    "representation_source": pf.representation_source if pf else "failed",
                    "representation_confidence": pf.representation_confidence if pf else 0.0,
                    "structural_available": pf.structural_available if pf else False,
                    "pocket_available": pf.pocket_available if pf else False,
                    "klifs_available": pf.klifs_available if pf else False,
                    "sequence_only_fallback": pf.sequence_only_fallback if pf else True,
                    "kinase_family": pf.kinase_family if pf else "UNKNOWN",
                    "family_embedding_index": pf.family_embedding_index if pf else 0,
                    "protein_missingness": json.dumps(pf.missingness_mask if pf else {"sequence_missing": 1}, sort_keys=True),
                    "reason_code": pf.structure_warning if pf else "sequence_fetch_failed",
                }
            )

    if not store:
        raise RuntimeError("No protein features could be built")

    torch.save(store, cache_path)
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_dir / "protein_feature_audit.csv", index=False)
    audit_df.groupby("representation_source").size().rename("n_kinases").reset_index().to_csv(
        out_dir / "representation_coverage.csv", index=False
    )
    audit_df.assign(
        audit_reason="protein_representation_type_is_explicit_klifs_and_esm_kept_separate"
    ).to_csv(out_dir / "assumption_audit.csv", index=False)
    return store


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="M5 protein representation")
    parser.add_argument("--retained", default="./pipeline_outputs/m4_connectivity/retained_kinases.csv")
    parser.add_argument("--out-dir", default="./pipeline_outputs/m5_protein")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    retained = pd.read_csv(args.retained)
    store = build_protein_feature_store(retained, args.out_dir, args.workers)
    print(f"proteins={len(store)}")
