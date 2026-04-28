"""
m14_interaction_layer — cross-attention interaction block between ligand and protein tokens.

Pure PyTorch — no file IO, no argparse.

Additions vs original:
  - interaction_bypassed_flag in forward output (1 when interaction_enabled=False for sample)
  - pocket_completeness input: disables interaction when < 0.5
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class InteractionLayerConfig:
    ligand_dim:                 int
    protein_dim:                int
    hidden_dim:                 int   = 256
    n_heads:                    int   = 4
    dropout:                    float = 0.1
    pooling:                    str   = "mean"
    entropy_collapse_threshold: float = 0.35

    def __post_init__(self) -> None:
        if self.hidden_dim % self.n_heads != 0:
            raise ValueError("hidden_dim must be divisible by n_heads")
        if self.pooling not in {"mean", "max", "attention"}:
            raise ValueError(f"Unknown pooling mode: {self.pooling}")


def build_klifs_position_weights(
    length: int = 85,
    device: "torch.device | None" = None,
) -> torch.Tensor:
    weights   = torch.ones(length, dtype=torch.float32, device=device)
    priorities = {44: 1.6, 45: 1.4, 46: 1.4, 47: 1.4, 48: 1.4, 80: 1.5, 81: 1.5}
    for idx, val in priorities.items():
        if 0 <= idx < length:
            weights[idx] = val
    return weights


class _AttentionPool(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1)
        )

    def forward(
        self, x: torch.Tensor, mask: "torch.Tensor | None" = None
    ) -> torch.Tensor:
        score = self.proj(x).squeeze(-1)
        if mask is not None:
            score = score.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(score, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        return (attn.unsqueeze(-1) * x).sum(dim=1)


class ResidualCrossAttentionBlock(nn.Module):
    def __init__(self, config: InteractionLayerConfig) -> None:
        super().__init__()
        self.config  = config
        self.d_head  = config.hidden_dim // config.n_heads

        self.q_proj       = nn.Linear(config.ligand_dim,  config.hidden_dim, bias=False)
        self.k_proj       = nn.Linear(config.protein_dim, config.hidden_dim, bias=False)
        self.v_proj       = nn.Linear(config.protein_dim, config.hidden_dim, bias=False)
        self.out_proj     = nn.Linear(config.hidden_dim,  config.hidden_dim, bias=False)
        self.residual_proj = nn.Linear(config.ligand_dim, config.hidden_dim, bias=False)
        self.norm1        = nn.LayerNorm(config.hidden_dim)
        self.norm2        = nn.LayerNorm(config.hidden_dim)
        self.ffn          = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim * 4),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim * 4, config.hidden_dim),
            nn.Dropout(config.dropout),
        )
        self.dropout      = nn.Dropout(config.dropout)
        self.output_proj  = nn.Linear(config.hidden_dim * 2, config.hidden_dim)
        self.pool         = (
            _AttentionPool(config.hidden_dim) if config.pooling == "attention" else None
        )
        self.protein_summary = nn.Linear(config.protein_dim, config.hidden_dim, bias=False)

    def _split(self, tensor: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = tensor.shape
        return (
            tensor.view(batch, seq, self.config.n_heads, self.d_head)
            .transpose(1, 2)
        )

    def forward(
        self,
        ligand_tokens:         torch.Tensor,
        protein_tokens:        torch.Tensor,
        protein_mask:          "torch.Tensor | None" = None,
        position_weights:      "torch.Tensor | None" = None,
        interaction_enabled:   "torch.Tensor | None" = None,
        structurally_grounded: "torch.Tensor | None" = None,
        pocket_completeness:   "torch.Tensor | None" = None,
    ) -> "tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]":
        """Forward pass.

        Args:
            pocket_completeness: float tensor [batch] — fraction of 85 KLIFS positions
                non-null for each sample.  When < 0.5, interaction is disabled for that
                sample regardless of interaction_enabled.

        Returns:
            fused               — [batch, hidden_dim]
            attn                — attention weights
            summary             — dict with entropy, collapse_warning, bypass_flag, etc.
        """
        batch_size, n_lig, _ = ligand_tokens.shape
        _, n_prot, _         = protein_tokens.shape

        if interaction_enabled is None:
            interaction_enabled = torch.ones(
                batch_size, dtype=torch.bool, device=ligand_tokens.device
            )
        if structurally_grounded is None:
            structurally_grounded = interaction_enabled

        # NEW: disable interaction for samples with insufficient pocket coverage.
        if pocket_completeness is not None:
            poor_pocket = (pocket_completeness < 0.5).to(ligand_tokens.device)
            interaction_enabled = interaction_enabled & (~poor_pocket)

        interaction_bypassed = (~interaction_enabled).float()   # NEW

        query  = self._split(self.q_proj(ligand_tokens))
        key    = self._split(self.k_proj(protein_tokens))
        value  = self._split(self.v_proj(protein_tokens))
        logits = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.d_head)

        if position_weights is not None:
            logits = logits + (
                position_weights.to(logits.device)
                .clamp(min=1e-4)
                .log()
                .view(1, 1, 1, n_prot)
            )
        if protein_mask is not None:
            logits = logits.masked_fill(
                ~protein_mask.unsqueeze(1).unsqueeze(2), float("-inf")
            )

        attn     = torch.softmax(logits, dim=-1)
        attn     = torch.nan_to_num(attn, nan=0.0)
        attended = (
            torch.matmul(self.dropout(attn), value)
            .transpose(1, 2)
            .contiguous()
            .view(batch_size, n_lig, self.config.hidden_dim)
        )
        attended = self.out_proj(attended)
        hidden   = self.norm1(self.residual_proj(ligand_tokens) + self.dropout(attended))
        hidden   = self.norm2(hidden + self.ffn(hidden))

        if self.config.pooling == "max":
            pooled = hidden.max(dim=1).values
        elif self.pool is not None:
            pooled = self.pool(hidden)
        else:
            pooled = hidden.mean(dim=1)

        if protein_mask is not None:
            mask           = protein_mask.float().unsqueeze(-1)
            protein_summary = (
                (protein_tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            )
        else:
            protein_summary = protein_tokens.mean(dim=1)

        fused = self.output_proj(
            torch.cat([pooled, F.silu(self.protein_summary(protein_summary))], dim=-1)
        )
        # Zero out the interaction output for bypassed samples.
        fused = fused * interaction_enabled.float().unsqueeze(-1)

        entropy          = (
            -(attn.clamp(min=1e-8) * attn.clamp(min=1e-8).log())
            .sum(dim=-1)
            .mean(dim=(-1, -2))
        )
        collapse_warning = (
            (entropy < self.config.entropy_collapse_threshold)
            & structurally_grounded.bool()
        )
        trivial_attention = (
            (attn.max(dim=-1).values.mean(dim=(-1, -2)) > 0.98)
            & structurally_grounded.bool()
        )

        summary = {
            "interaction_entropy":         entropy,
            "collapse_warning":            collapse_warning.float(),
            "trivial_attention_warning":   trivial_attention.float(),
            "structurally_grounded":       structurally_grounded.float(),
            "interaction_bypassed_flag":   interaction_bypassed,   # NEW
        }
        return fused, attn, summary


def attention_summary_to_tabular(
    summary: "dict[str, torch.Tensor]",
) -> "dict[str, torch.Tensor]":
    return {
        "interaction_entropy_mean":    summary["interaction_entropy"],
        "interaction_collapse_flag":   summary["collapse_warning"],
        "interaction_trivial_flag":    summary["trivial_attention_warning"],
        "interaction_structural_flag": summary["structurally_grounded"],
        "interaction_bypassed_flag":   summary["interaction_bypassed_flag"],  # NEW
    }
