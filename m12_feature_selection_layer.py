"""
m12_feature_selection_layer — manifest system for reversible feature selection.

Pure library: no file-level run_* API, no argparse.
All logic is called from m13.

Key additions vs original:
  - reversible_mask_version in FamilySelectionManifest (schema versioning)
  - trust_generalization and gnn_embedding recognised as feature families
  - LearnableFeatureGate unchanged
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn

MANIFEST_VERSION = 4   # bumped from 3 to reflect new feature-family taxonomy

# Recognised feature families (used in _infer_feature_family in m13).
RECOGNISED_FAMILIES = {
    "sparse_fingerprint",
    "tabular",
    "protein_summary",
    "uncertainty_or_missingness",
    "interaction_summary",
    "trust_generalization",   # NEW
    "gnn_embedding",          # NEW
    "structural_context",
    "kinase_metadata",
    "other",
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class FamilySelectionManifest:
    view_name:              str
    model_families:         list[str]
    feature_names:          list[str]
    selected_feature_names: list[str]
    selected_indices:       list[int]
    feature_families:       list[str]
    source_modules:         list[str]
    selection_reasons:      list[str]
    group_selection_stats:  dict[str, Any] = field(default_factory=dict)
    selection_method:       str            = "family_aware"
    reversible_mask:        bool           = True
    reversible_mask_version: int           = MANIFEST_VERSION   # NEW — tracks schema version
    version:                int            = MANIFEST_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FeatureSelectionBundle:
    manifests: dict[str, FamilySelectionManifest]
    version:   int = MANIFEST_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "version":   self.version,
            "manifests": {
                name: manifest.to_dict()
                for name, manifest in self.manifests.items()
            },
        }


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def save_manifest(manifest: FamilySelectionManifest, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest.to_dict(), fh, indent=2)


def load_manifest(path: str | Path) -> FamilySelectionManifest:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    # Back-compat: older manifests may not have reversible_mask_version.
    payload.setdefault("reversible_mask_version", 3)
    return FamilySelectionManifest(**payload)


def save_bundle(bundle: FeatureSelectionBundle, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(bundle.to_dict(), fh, indent=2)


def load_bundle(path: str | Path) -> FeatureSelectionBundle:
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    manifests = {}
    for key, m in payload["manifests"].items():
        m.setdefault("reversible_mask_version", 3)
        manifests[key] = FamilySelectionManifest(**m)
    return FeatureSelectionBundle(manifests=manifests, version=payload.get("version", MANIFEST_VERSION))


# ---------------------------------------------------------------------------
# Masking helpers
# ---------------------------------------------------------------------------

def apply_manifest_mask(X: np.ndarray, selected_indices: list[int]) -> np.ndarray:
    """Zero-out non-selected features (reversible — original array unchanged)."""
    out = np.zeros_like(X)
    if selected_indices:
        out[:, selected_indices] = X[:, selected_indices]
    return out


def masked_feature_names(
    feature_names: list[str],
    selected_indices: list[int],
) -> list[str]:
    selected_set = set(selected_indices)
    return [
        name if idx in selected_set else f"MASKED::{name}"
        for idx, name in enumerate(feature_names)
    ]


def slice_manifest_block(X: np.ndarray, selected_indices: list[int]) -> np.ndarray:
    if not selected_indices:
        raise ValueError("selected_indices is empty")
    return X[:, sorted(selected_indices)]


# ---------------------------------------------------------------------------
# Learnable gate (used by neural model in m15)
# ---------------------------------------------------------------------------

class LearnableFeatureGate(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        l1_lambda: float = 1e-4,
        init_bias: float = 0.0,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.l1_lambda   = float(l1_lambda)
        self.logits      = nn.Parameter(torch.full((feature_dim,), float(init_bias)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.logits)

    def regularization_loss(self) -> torch.Tensor:
        return self.l1_lambda * torch.abs(torch.sigmoid(self.logits)).sum()

    def effective_mask(self, threshold: float = 0.5) -> torch.Tensor:
        return (torch.sigmoid(self.logits) >= threshold).float()

    def selected_indices(self, threshold: float = 0.5) -> list[int]:
        return (
            self.effective_mask(threshold)
            .nonzero(as_tuple=False)
            .squeeze(-1)
            .tolist()
        )


# ---------------------------------------------------------------------------
# Manifest builder
# ---------------------------------------------------------------------------

def build_family_manifest(
    view_name:             str,
    model_families:        list[str],
    feature_names:         list[str],
    selected_indices:      list[int],
    feature_families:      Optional[list[str]] = None,
    source_modules:        Optional[list[str]] = None,
    selection_reasons:     Optional[list[str]] = None,
    group_selection_stats: Optional[dict[str, Any]] = None,
    selection_method:      str = "family_aware_selection",
) -> FamilySelectionManifest:
    family_labels = feature_families or ["other"] * len(feature_names)
    sources       = source_modules   or ["unknown"] * len(feature_names)
    reasons       = selection_reasons or ["selected"] * len(feature_names)
    selected_set  = set(selected_indices)

    selected_names   = [n for i, n in enumerate(feature_names) if i in selected_set]
    selected_families = [family_labels[i] for i in range(len(feature_names)) if i in selected_set]
    selected_sources  = [sources[i]       for i in range(len(feature_names)) if i in selected_set]
    selected_reasons  = [reasons[i]       for i in range(len(feature_names)) if i in selected_set]

    return FamilySelectionManifest(
        view_name=view_name,
        model_families=model_families,
        feature_names=feature_names,
        selected_feature_names=selected_names,
        selected_indices=sorted(selected_indices),
        feature_families=selected_families,
        source_modules=selected_sources,
        selection_reasons=selected_reasons,
        group_selection_stats=group_selection_stats or {},
        selection_method=selection_method,
    )
