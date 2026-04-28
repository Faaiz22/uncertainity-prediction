"""
m15_model_layer — neural and classical model definitions.

Additions vs original:
  - KinaseFamilyEmbedding module (32-dim, index 0 = unknown)
  - GNNBranch stub (accepts pre-computed GNN embeddings, gated by gnn_active flag)
  - ligand_only_mode and protein_shuffle_mode config flags for ablations/shortcut audit
  - log_var always returned from classical adapters as NaN array (honesty contract)
  - pocket_completeness forwarded to interaction block
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from m12_feature_selection_layer import LearnableFeatureGate
from m14_interaction_layer import (
    InteractionLayerConfig,
    ResidualCrossAttentionBlock,
    attention_summary_to_tabular,
    build_klifs_position_weights,
)

PIC50_MIN = 3.0
PIC50_MAX = 12.0
N_KINASE_FAMILIES = 12   # UNKNOWN + 10 named + OTHER


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------

@dataclass
class ModelLayerConfig:
    ligand_fp_dim:      int   = 1024
    ligand_desc_dim:    int   = 6
    ligand_extended_dim: int  = 6
    protein_dim:        int   = 256
    missingness_dim:    int   = 8
    hidden_dim:         int   = 256
    n_heads:            int   = 4
    dropout:            float = 0.1
    n_tasks:            int   = 1
    fp_l1_lambda:       float = 1e-4
    # NEW flags
    use_family_embedding: bool = True
    gnn_dim:              int  = 256   # dimension of pre-computed GNN embedding
    ligand_only_mode:     bool = False
    protein_shuffle_mode: bool = False


class ResidualMLP(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.block(x))


class BoundedHeteroscedasticHead(nn.Module):
    def __init__(self, dim: int, n_tasks: int) -> None:
        super().__init__()
        self.mean_head    = nn.Linear(dim, n_tasks)
        self.log_var_head = nn.Linear(dim, n_tasks)

    def forward(
        self,
        x: torch.Tensor,
        uncertainty_prior: "Optional[torch.Tensor]" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor]":
        mean    = PIC50_MIN + (PIC50_MAX - PIC50_MIN) * torch.sigmoid(self.mean_head(x))
        log_var = torch.clamp(self.log_var_head(x), min=-6.0, max=3.0)
        if uncertainty_prior is not None:
            log_var = torch.clamp(
                log_var + uncertainty_prior.unsqueeze(-1) * 1.5, min=-6.0, max=3.0
            )
        return mean, log_var


# ---------------------------------------------------------------------------
# NEW: kinase-family embedding
# ---------------------------------------------------------------------------

class KinaseFamilyEmbedding(nn.Module):
    """32-dim embedding per kinase family.  Index 0 = UNKNOWN (zero-initialised)."""

    def __init__(
        self,
        num_families: int = N_KINASE_FAMILIES,
        embed_dim:    int = 32,
        l2_lambda:    float = 1e-4,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.l2_lambda = l2_lambda
        self.embedding = nn.Embedding(num_families + 1, embed_dim, padding_idx=0)
        nn.init.zeros_(self.embedding.weight[0])   # index 0 = UNKNOWN stays zero

    def forward(self, family_index: torch.Tensor) -> torch.Tensor:
        return self.embedding(family_index)

    def regularization_loss(self) -> torch.Tensor:
        # Exclude padding index from regularisation.
        return self.l2_lambda * self.embedding.weight[1:].pow(2).sum()


# ---------------------------------------------------------------------------
# NEW: GNN branch stub
# ---------------------------------------------------------------------------

class GNNBranch(nn.Module):
    """Projects pre-computed GNN embeddings into hidden_dim space.

    Gated by gnn_active batch flag: samples where gnn_active=0 contribute zeros.
    Falls back gracefully when no GNN checkpoint was built.
    """

    def __init__(self, gnn_dim: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(gnn_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        gnn_embedding: torch.Tensor,
        gnn_active:    torch.Tensor,
    ) -> torch.Tensor:
        out = self.proj(gnn_embedding)
        return out * gnn_active.float().unsqueeze(-1)


# ---------------------------------------------------------------------------
# Primary neural model
# ---------------------------------------------------------------------------

class RoutedNeuralMultitaskModel(nn.Module):
    def __init__(self, config: ModelLayerConfig) -> None:
        super().__init__()
        self.config = config
        hidden      = config.hidden_dim

        self.fp_gate   = LearnableFeatureGate(config.ligand_fp_dim, config.fp_l1_lambda)
        self.fp_proj   = nn.Sequential(nn.Linear(config.ligand_fp_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.desc_proj = nn.Sequential(nn.Linear(config.ligand_desc_dim,     hidden // 4), nn.SiLU())
        self.ext_proj  = nn.Sequential(nn.Linear(config.ligand_extended_dim, hidden // 8), nn.SiLU())
        self.seq_proj  = nn.Linear(config.protein_dim, hidden)
        self.struct_proj = nn.Linear(config.protein_dim, hidden)
        self.missing_proj = nn.Sequential(nn.Linear(config.missingness_dim, hidden // 8), nn.SiLU())
        self.unc_proj  = nn.Sequential(nn.Linear(3, hidden // 8), nn.SiLU())

        # NEW: optional branches.
        self.family_embedding = (
            KinaseFamilyEmbedding() if config.use_family_embedding else None
        )
        family_dim = 32 if config.use_family_embedding else 0

        self.gnn_branch = GNNBranch(config.gnn_dim, hidden // 4, config.dropout)

        ligand_dim = hidden + hidden // 4 + hidden // 8 + hidden // 4  # fp + desc + ext + gnn
        self.interaction = ResidualCrossAttentionBlock(
            InteractionLayerConfig(
                ligand_dim=ligand_dim,
                protein_dim=hidden,
                hidden_dim=hidden,
                n_heads=config.n_heads,
                dropout=config.dropout,
            )
        )

        fusion_in = hidden + hidden // 8 + hidden // 8 + family_dim
        self.fusion = ResidualMLP(fusion_in, config.dropout)
        self.head   = BoundedHeteroscedasticHead(fusion_in, config.n_tasks)

        self.register_buffer(
            "klifs_position_weights", build_klifs_position_weights(length=85)
        )

    def gate_regularization_loss(self) -> torch.Tensor:
        loss = self.fp_gate.regularization_loss()
        if self.family_embedding is not None:
            loss = loss + self.family_embedding.regularization_loss()
        return loss

    def forward(
        self, batch: "dict[str, torch.Tensor | list[str]]"
    ) -> "dict[str, torch.Tensor]":
        fp = self.fp_gate(batch["fingerprint"])

        gnn_emb    = batch.get("gnn_embedding",
                               torch.zeros(fp.shape[0], self.config.gnn_dim, device=fp.device))
        gnn_active = batch.get("gnn_active",
                               torch.zeros(fp.shape[0], dtype=torch.float32, device=fp.device))
        gnn_out    = self.gnn_branch(gnn_emb, gnn_active)

        lig = torch.cat(
            [
                self.fp_proj(fp),
                self.desc_proj(batch["descriptor_mean"]),
                self.ext_proj(batch["descriptor_max"])
                    * batch["ligand_extended_active"].float().unsqueeze(-1),
                gnn_out,
            ],
            dim=-1,
        ).unsqueeze(1)

        seq_emb       = batch["sequence_embedding"]
        struct_emb    = batch["structure_embedding"]
        has_structure = batch["has_structure"].float().unsqueeze(-1).unsqueeze(-1)

        protein_tokens = (
            has_structure       * F.silu(self.struct_proj(struct_emb))
            + (1.0 - has_structure) * F.silu(self.seq_proj(seq_emb))
        )
        protein_tokens = protein_tokens * batch["protein_active"].float().unsqueeze(-1).unsqueeze(-1)

        # NEW: ligand-only mode zeros protein branch.
        if self.config.ligand_only_mode:
            protein_tokens = torch.zeros_like(protein_tokens)

        # NEW: protein-shuffle mode shuffles protein tokens across batch (shortcut audit).
        if self.config.protein_shuffle_mode:
            idx            = torch.randperm(protein_tokens.shape[0], device=protein_tokens.device)
            protein_tokens = protein_tokens[idx]

        triage_index = batch.get(
            "triage_tier_index", torch.zeros(fp.shape[0], device=fp.device)
        )
        uncertainty_inputs = torch.stack(
            [
                batch["uncertainty_overall"],
                batch["protein_confidence"],
                triage_index.float() / 3.0,
            ],
            dim=-1,
        )

        pocket_completeness = batch.get("pocket_completeness", None)

        interaction_vec, attn, interaction_summary = self.interaction(
            lig,
            protein_tokens,
            protein_mask=batch["pocket_mask"],
            position_weights=self.klifs_position_weights,
            interaction_enabled=batch["interaction_eligible"],
            structurally_grounded=batch["has_structure"].bool(),
            pocket_completeness=pocket_completeness,
        )

        # NEW: kinase-family embedding.
        family_vec = torch.tensor([], device=fp.device)
        if self.family_embedding is not None and "kinase_family_index" in batch:
            family_vec = self.family_embedding(batch["kinase_family_index"])

        fused_parts = [
            interaction_vec,
            self.missing_proj(batch["missingness_mask"]),
            self.unc_proj(uncertainty_inputs),
        ]
        if family_vec.numel() > 0:
            fused_parts.append(family_vec)

        fused = torch.cat(fused_parts, dim=-1)
        fused = self.fusion(fused)
        mean, log_var = self.head(fused, uncertainty_prior=batch["uncertainty_overall"])

        branch_norms = torch.stack(
            [
                self.fp_proj(fp).norm(dim=-1),
                protein_tokens.mean(dim=1).norm(dim=-1),
                interaction_vec.norm(dim=-1),
            ],
            dim=-1,
        )
        diagnostics = {
            "ligand_only_collapse_flag":  (branch_norms[:, 1] < 1e-4).float(),
            "interaction_collapse_flag":  interaction_summary["collapse_warning"],
            "interaction_bypassed_flag":  interaction_summary.get(
                "interaction_bypassed_flag",
                torch.zeros(fp.shape[0], device=fp.device),
            ),
        }
        return {
            "mean":               mean,
            "log_var":            log_var,
            "attention":          attn,
            "interaction_summary": attention_summary_to_tabular(interaction_summary),
            "branch_norms":       branch_norms,
            "diagnostics":        diagnostics,
        }


# ---------------------------------------------------------------------------
# Classical model adapters
# ---------------------------------------------------------------------------

class BaseModelAdapter:
    family:         str
    preferred_view: str

    def fit(
        self,
        train_bundle: "dict[str, Any]",
        val_bundle:   "Optional[dict[str, Any]]" = None,
    ) -> None:
        raise NotImplementedError

    def predict(self, bundle: "dict[str, Any]") -> "dict[str, np.ndarray]":
        raise NotImplementedError


def _nan_log_var(n: int) -> np.ndarray:
    """Always return a log_var array so callers don't need to branch."""
    return np.full(n, np.nan, dtype=np.float32)


class RandomForestAdapter(BaseModelAdapter):
    family         = "random_forest"
    preferred_view = "tree_tabular_view"

    def __init__(self, random_state: int = 42) -> None:
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        self.regressor  = RandomForestRegressor(
            n_estimators=400, random_state=random_state,
            n_jobs=1, min_samples_leaf=2,
        )
        self.classifier = RandomForestClassifier(
            n_estimators=400, random_state=random_state,
            n_jobs=1, min_samples_leaf=2, class_weight="balanced_subsample",
        )

    def fit(self, train_bundle, val_bundle=None):
        X, y, w = train_bundle["X"], train_bundle["y_reg"], train_bundle.get("sample_weight")
        self.regressor.fit(X, y, sample_weight=w)
        y_bin = train_bundle.get("y_clf")
        if y_bin is not None and len(np.unique(y_bin)) > 1:
            self.classifier.fit(X, y_bin, sample_weight=w)

    def predict(self, bundle):
        X           = bundle["X"]
        tree_preds  = np.stack([t.predict(X) for t in self.regressor.estimators_], axis=0)
        y_pred      = self.regressor.predict(X)
        clf_prob    = (
            self.classifier.predict_proba(X)[:, 1]
            if hasattr(self.classifier, "classes_")
            else np.full(len(X), np.nan)
        )
        return {
            "y_pred":        y_pred,
            "y_pred_proba":  clf_prob,
            "log_var":       _nan_log_var(len(X)),    # honesty contract
            "aleatoric_std": np.full(len(X), np.std(y_pred - np.mean(y_pred)) + 1e-6),
            "epistemic_std": tree_preds.std(axis=0),
            "total_std":     tree_preds.std(axis=0),
        }


class XGBoostAdapter(BaseModelAdapter):
    family         = "xgboost"
    preferred_view = "tree_tabular_view"

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.backend      = "xgboost"
        try:
            from xgboost import XGBClassifier, XGBRegressor  # type: ignore
            self.regressor  = XGBRegressor(
                n_estimators=600, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                objective="reg:squarederror", random_state=random_state,
            )
            self.classifier = XGBClassifier(
                n_estimators=600, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                objective="binary:logistic", eval_metric="logloss",
                random_state=random_state,
            )
        except Exception:
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
            self.backend    = "sklearn_gradient_boosting"
            self.regressor  = GradientBoostingRegressor(random_state=random_state)
            self.classifier = GradientBoostingClassifier(random_state=random_state)

    def fit(self, train_bundle, val_bundle=None):
        X, y, w = train_bundle["X"], train_bundle["y_reg"], train_bundle.get("sample_weight")
        if self.backend == "xgboost" and val_bundle is not None:
            self.regressor.fit(X, y, sample_weight=w,
                               eval_set=[(val_bundle["X"], val_bundle["y_reg"])], verbose=False)
        else:
            self.regressor.fit(X, y, sample_weight=w)
        y_bin = train_bundle.get("y_clf")
        if y_bin is not None and len(np.unique(y_bin)) > 1:
            if self.backend == "xgboost" and val_bundle is not None:
                self.classifier.fit(X, y_bin, sample_weight=w,
                                    eval_set=[(val_bundle["X"], val_bundle["y_clf"])], verbose=False)
            else:
                self.classifier.fit(X, y_bin, sample_weight=w)

    def predict(self, bundle):
        X      = bundle["X"]
        y_pred = self.regressor.predict(X)
        clf_prob = (
            self.classifier.predict_proba(X)[:, 1]
            if hasattr(self.classifier, "predict_proba") and hasattr(self.classifier, "classes_")
            else np.full(len(X), np.nan)
        )
        scale = np.std(y_pred - np.mean(y_pred)) + 1e-6
        return {
            "y_pred":        y_pred,
            "y_pred_proba":  clf_prob,
            "log_var":       _nan_log_var(len(X)),    # honesty contract
            "aleatoric_std": np.full(len(X), scale),
            "epistemic_std": np.full(len(X), scale * 0.5),
            "total_std":     np.full(len(X), scale * 1.1),
        }


class LinearBaselineAdapter(BaseModelAdapter):
    family         = "linear_baseline"
    preferred_view = "linear_view"

    def __init__(self, random_state: int = 42) -> None:
        from sklearn.linear_model import ElasticNet, LogisticRegression
        self.regressor  = ElasticNet(alpha=0.01, l1_ratio=0.5,
                                     random_state=random_state, max_iter=5000)
        self.classifier = LogisticRegression(max_iter=1000, class_weight="balanced",
                                             random_state=random_state)

    def fit(self, train_bundle, val_bundle=None):
        X, y, w = train_bundle["X"], train_bundle["y_reg"], train_bundle.get("sample_weight")
        self.regressor.fit(X, y, sample_weight=w)
        y_bin = train_bundle.get("y_clf")
        if y_bin is not None and len(np.unique(y_bin)) > 1:
            self.classifier.fit(X, y_bin, sample_weight=w)

    def predict(self, bundle):
        X      = bundle["X"]
        y_pred = self.regressor.predict(X)
        clf_prob = (
            self.classifier.predict_proba(X)[:, 1]
            if hasattr(self.classifier, "classes_")
            else np.full(len(X), np.nan)
        )
        unc = np.full(len(X), np.std(y_pred - np.mean(y_pred)) + 1e-6)
        return {
            "y_pred":        y_pred,
            "y_pred_proba":  clf_prob,
            "log_var":       _nan_log_var(len(X)),    # honesty contract
            "aleatoric_std": unc,
            "epistemic_std": unc * 0.25,
            "total_std":     unc,
        }


def build_model_adapter(
    model_family: str,
    random_state: int = 42,
) -> BaseModelAdapter:
    if model_family == "random_forest":
        return RandomForestAdapter(random_state)
    if model_family == "xgboost":
        return XGBoostAdapter(random_state)
    if model_family == "linear_baseline":
        return LinearBaselineAdapter(random_state)
    raise KeyError(f"Unsupported classical model family: {model_family}")
