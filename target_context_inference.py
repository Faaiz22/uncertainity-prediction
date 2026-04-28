from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from m5_protein_representation import PocketProfile, pocket_profile_from_klifs
from training_layer import HAS_RDKIT, _descriptor_vector, _mol_from_smiles

try:
    from rdkit.Chem import Lipinski, rdMolDescriptors
except Exception:
    Lipinski = None
    rdMolDescriptors = None


@dataclass
class LigandPocketCompatibility:
    interaction_score: float
    pic50_shift: float
    probability_shift: float
    rationale: dict[str, float]
    profile: PocketProfile


def ligand_interaction_signature(smiles: str) -> dict[str, float]:
    mol = _mol_from_smiles(smiles, use_rdkit=HAS_RDKIT)
    if mol is None or not HAS_RDKIT or Lipinski is None or rdMolDescriptors is None:
        text = str(smiles)
        return {
            "hbond_donors": float(text.count("N") + text.count("O")) / max(len(text), 1),
            "hbond_acceptors": float(text.count("N") + text.count("O") + text.count("S")) / max(len(text), 1),
            "aromatic_fraction": float(text.count("c") + text.count("n")) / max(len(text), 1),
            "halogen_fraction": float(sum(text.count(x) for x in ["F", "Cl", "Br", "I"])) / max(len(text), 1),
            "charge_bias": float(text.count("+") - text.count("-")) / max(len(text), 1),
            "lipophilic_bias": float(text.count("C")) / max(len(text), 1),
            "ring_density": float(sum(ch.isdigit() for ch in text)) / max(len(text), 1),
        }
    desc = _descriptor_vector(mol)
    mol_logp = float(desc[1])
    return {
        "hbond_donors": float(Lipinski.NumHDonors(mol)),
        "hbond_acceptors": float(Lipinski.NumHAcceptors(mol)),
        "aromatic_fraction": float(rdMolDescriptors.CalcNumAromaticRings(mol)) / max(float(Lipinski.RingCount(mol)), 1.0),
        "halogen_fraction": float(sum(atom.GetSymbol() in {"F", "Cl", "Br", "I"} for atom in mol.GetAtoms())) / max(float(mol.GetNumAtoms()), 1.0),
        "charge_bias": float(sum(atom.GetFormalCharge() for atom in mol.GetAtoms())),
        "lipophilic_bias": max(mol_logp, 0.0),
        "ring_density": float(Lipinski.RingCount(mol)) / max(float(mol.GetNumAtoms()), 1.0),
    }


def score_ligand_against_klifs(
    smiles: str,
    klifs_sequence: str,
    kinase_family: str = "UNKNOWN",
) -> LigandPocketCompatibility:
    profile = pocket_profile_from_klifs(klifs_sequence, kinase_family=kinase_family)
    ligand = ligand_interaction_signature(smiles)
    residues = profile.residue_classes
    motifs = profile.motif_flags

    hinge_hbond = min(ligand["hbond_donors"] + ligand["hbond_acceptors"], 8.0) / 8.0 * motifs["hinge_has_hbond_acceptor"]
    hydrophobic_match = np.clip(ligand["lipophilic_bias"] / 5.0, 0.0, 1.5) * residues["hydrophobic"] * (1.0 + 0.3 * motifs["gatekeeper_hydrophobic"])
    aromatic_match = ligand["aromatic_fraction"] * (0.6 * residues["aromatic"] + 0.4 * motifs["hinge_has_aromatic"])
    electrostatic_match = np.clip(
        0.5 + 0.5 * (
            max(ligand["charge_bias"], 0.0) * residues["negative"]
            + max(-ligand["charge_bias"], 0.0) * residues["positive"]
        ),
        0.0,
        1.0,
    )
    type_ii_like = np.clip(ligand["ring_density"] * 3.0 + ligand["halogen_fraction"], 0.0, 1.0) * motifs["has_dfg"]
    gly_loop_match = residues["small"] * motifs["has_gly_rich"] * np.clip(ligand["hbond_acceptors"] / 6.0, 0.0, 1.0)
    completeness_bonus = profile.pocket_completeness

    raw_score = (
        0.24 * hinge_hbond
        + 0.24 * hydrophobic_match
        + 0.16 * aromatic_match
        + 0.12 * electrostatic_match
        + 0.14 * type_ii_like
        + 0.05 * gly_loop_match
        + 0.05 * completeness_bonus
    )
    interaction_score = float(np.clip(raw_score, 0.0, 1.0))
    pic50_shift = float((interaction_score - 0.5) * 2.2)
    probability_shift = float((interaction_score - 0.5) * 0.55)
    rationale = {
        "hinge_hbond_match": float(hinge_hbond),
        "hydrophobic_match": float(hydrophobic_match),
        "aromatic_match": float(aromatic_match),
        "electrostatic_match": float(electrostatic_match),
        "type_ii_like_match": float(type_ii_like),
        "gly_loop_match": float(gly_loop_match),
        "pocket_completeness": float(profile.pocket_completeness),
    }
    return LigandPocketCompatibility(
        interaction_score=interaction_score,
        pic50_shift=pic50_shift,
        probability_shift=probability_shift,
        rationale=rationale,
        profile=profile,
    )


def blend_target_context(
    ligand_only_pic50: float,
    ligand_only_prob: float,
    compatibility: LigandPocketCompatibility,
) -> dict[str, Any]:
    weight = float(np.clip(0.25 + 0.5 * compatibility.profile.pocket_completeness, 0.25, 0.75))
    target_pic50 = float(np.clip(ligand_only_pic50 + weight * compatibility.pic50_shift, 3.0, 12.0))
    target_prob = float(np.clip(ligand_only_prob + weight * compatibility.probability_shift, 0.0, 1.0))
    ranked_contributors = sorted(
        [
            {
                "feature": key,
                "contribution": float(value),
                "direction": "supports binding" if value >= 0.15 else "weak support",
            }
            for key, value in compatibility.rationale.items()
        ],
        key=lambda item: item["contribution"],
        reverse=True,
    )
    dominant_risks = []
    if compatibility.rationale.get("hinge_hbond_match", 0.0) < 0.1:
        dominant_risks.append("Weak hinge-binding evidence")
    if compatibility.rationale.get("type_ii_like_match", 0.0) < 0.1:
        dominant_risks.append("No convincing DFG/type-II compatibility")
    if compatibility.rationale.get("hydrophobic_match", 0.0) < 0.15:
        dominant_risks.append("Hydrophobic pocket match is limited")
    return {
        "target_aware_pic50": target_pic50,
        "target_aware_probability": target_prob,
        "target_context_weight": weight,
        "interaction_score": compatibility.interaction_score,
        "interaction_rationale": compatibility.rationale,
        "ranked_contributors": ranked_contributors,
        "dominant_risks": dominant_risks,
        "pocket_summary": {
            "pocket_completeness": compatibility.profile.pocket_completeness,
            "protein_confidence": compatibility.profile.protein_confidence,
            "motif_flags": compatibility.profile.motif_flags,
            "residue_classes": compatibility.profile.residue_classes,
            "family_index": compatibility.profile.family_index,
        },
    }
