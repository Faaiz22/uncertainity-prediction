from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


def _clip01(value: Any, default: float = 0.5) -> float:
    try:
        val = float(value)
    except (TypeError, ValueError):
        return default
    if np.isnan(val):
        return default
    return float(np.clip(val, 0.0, 1.0))


def assay_context_to_uncertainty(assay_type: str, atp_unknown: bool = False, is_cell_based: bool = False) -> float:
    base = 0.20
    assay_text = str(assay_type or "").lower()
    if "unknown" in assay_text or not assay_text:
        base += 0.10
    if atp_unknown:
        base += 0.10
    if is_cell_based:
        base += 0.10
    return float(min(base, 1.0))


def chembl_confidence_to_target_uncertainty(confidence_score: Any) -> float:
    try:
        score = float(confidence_score)
    except (TypeError, ValueError):
        return 0.40
    return float(max(0.05, min(0.50, (9.0 - score) / 10.0)))


def measurement_relation_to_censoring_uncertainty(relation: str) -> float:
    relation = str(relation or "").strip()
    return 0.05 if relation in {"", "="} else 0.25


def censoring_fraction_to_uncertainty(censored_fraction: Any, total_count: Any | None = None) -> float:
    try:
        frac = float(censored_fraction)
    except (TypeError, ValueError):
        return 0.25
    if total_count is not None:
        try:
            total = float(total_count)
        except (TypeError, ValueError):
            total = 0.0
        if total > 0:
            frac = frac / total
    return float(np.clip(frac, 0.0, 1.0))


def replicate_std_to_normalised_variance(replicate_std: Any) -> float:
    try:
        std = float(replicate_std)
    except (TypeError, ValueError):
        return 0.25
    if np.isnan(std):
        return 0.25
    return float(np.clip(std / 2.0, 0.0, 1.0))


def pic50_to_normalised_outlier_penalty(pic50_value: Any) -> float:
    try:
        val = float(pic50_value)
    except (TypeError, ValueError):
        return 0.25
    if np.isnan(val):
        return 0.25
    if val < 3.0 or val > 11.0:
        return 0.60
    if val < 4.0 or val > 10.0:
        return 0.35
    return 0.10


@dataclass
class DataPointUncertainty:
    measurement_uncertainty: float = 0.20
    assay_context_uncertainty: float = 0.20
    target_assignment_uncertainty: float = 0.20
    censoring_uncertainty: float = 0.05
    outlier_uncertainty: float = 0.0
    outlier_penalty: float = 0.0
    replicate_variance: float = 0.0
    note: str = ""
    provenance: dict[str, Any] = field(default_factory=dict)
    module: str = ""

    def update(self, module: str | None = None, note: str | None = None, provenance: dict[str, Any] | None = None, **kwargs: Any) -> None:
        if module is not None:
            self.module = str(module)
        if note is not None:
            self.note = str(note)
        if provenance is not None:
            self.provenance = provenance
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, _clip01(value) if "uncertainty" in key else value)

    def overall_uncertainty(self) -> float:
        values = [
            self.measurement_uncertainty,
            self.assay_context_uncertainty,
            self.target_assignment_uncertainty,
            self.censoring_uncertainty,
            self.outlier_uncertainty,
            self.outlier_penalty,
            self.replicate_variance,
        ]
        return float(np.clip(np.mean(values), 0.0, 1.0))

    def label_weight(self) -> float:
        return float(np.clip(1.0 - self.overall_uncertainty(), 0.05, 1.0))

    @property
    def confidence_tier(self) -> str:
        overall = self.overall_uncertainty()
        if overall <= 0.25:
            return "high"
        if overall <= 0.50:
            return "medium"
        return "low"

    def to_dict(self) -> dict[str, Any]:
        return {
            "measurement_uncertainty": self.measurement_uncertainty,
            "assay_context_uncertainty": self.assay_context_uncertainty,
            "target_assignment_uncertainty": self.target_assignment_uncertainty,
            "censoring_uncertainty": self.censoring_uncertainty,
            "outlier_uncertainty": self.outlier_uncertainty,
            "outlier_penalty": self.outlier_penalty,
            "replicate_variance": self.replicate_variance,
            "note": self.note,
            "provenance": self.provenance,
            "module": self.module,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, raw: Any) -> "DataPointUncertainty":
        if isinstance(raw, cls):
            return raw
        if not raw:
            return cls()
        try:
            payload = json.loads(raw) if isinstance(raw, str) else dict(raw)
        except Exception:
            return cls()
        return cls(
            measurement_uncertainty=_clip01(payload.get("measurement_uncertainty"), 0.20),
            assay_context_uncertainty=_clip01(payload.get("assay_context_uncertainty"), 0.20),
            target_assignment_uncertainty=_clip01(payload.get("target_assignment_uncertainty"), 0.20),
            censoring_uncertainty=_clip01(payload.get("censoring_uncertainty"), 0.05),
            outlier_uncertainty=_clip01(payload.get("outlier_uncertainty"), 0.0),
            outlier_penalty=_clip01(payload.get("outlier_penalty"), 0.0),
            replicate_variance=_clip01(payload.get("replicate_variance"), 0.0),
            note=str(payload.get("note", "")),
            provenance=payload.get("provenance", {}) if isinstance(payload.get("provenance", {}), dict) else {},
            module=str(payload.get("module", "")),
        )


def attach_dpu_columns(record_or_df: Any, dpu: DataPointUncertainty | None = None, dpu_col: str = "dpu_json") -> Any:
    if isinstance(record_or_df, dict):
        dpu_obj = dpu if dpu is not None else DataPointUncertainty.from_json(record_or_df.get(dpu_col))
        record_or_df[dpu_col] = dpu_obj.to_json()
        record_or_df["uncertainty_overall"] = dpu_obj.overall_uncertainty()
        record_or_df["triage_tier"] = dpu_obj.confidence_tier
        record_or_df["provenance"] = json.dumps(dpu_obj.provenance, sort_keys=True) if isinstance(dpu_obj.provenance, dict) else str(dpu_obj.provenance)
        return record_or_df

    df = record_or_df.copy()
    if dpu is not None:
        df[dpu_col] = dpu.to_json()
        df["uncertainty_overall"] = dpu.overall_uncertainty()
        df["triage_tier"] = dpu.confidence_tier
        df["provenance"] = json.dumps(dpu.provenance, sort_keys=True) if isinstance(dpu.provenance, dict) else str(dpu.provenance)
        return df

    if dpu_col not in df.columns:
        df[dpu_col] = DataPointUncertainty().to_json()
    dpu_series = df[dpu_col].apply(DataPointUncertainty.from_json)
    df["uncertainty_overall"] = dpu_series.apply(lambda x: x.overall_uncertainty())
    df["triage_tier"] = dpu_series.apply(lambda x: x.confidence_tier)
    if "provenance" not in df.columns:
        df["provenance"] = dpu_series.apply(lambda x: json.dumps(x.provenance, sort_keys=True) if isinstance(x.provenance, dict) else str(x.provenance))
    return df
