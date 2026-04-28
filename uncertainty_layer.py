from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def _clip01(value: float) -> float:
    return float(np.clip(value, 0.0, 1.0))


@dataclass
class InferenceUncertainty:
    epistemic: float
    aleatoric: float
    out_of_domain: float
    data_quality: float
    calibration_penalty: float = 0.0
    boundary_ambiguity: float = 0.0

    @property
    def overall(self) -> float:
        return _clip01(
            0.18 * self.epistemic
            + 0.12 * self.aleatoric
            + 0.38 * self.out_of_domain
            + 0.12 * self.data_quality
            + 0.10 * self.calibration_penalty
            + 0.10 * self.boundary_ambiguity
        )

    @property
    def confidence_label(self) -> str:
        score = self.overall
        if score <= 0.25:
            return "high confidence"
        if score <= 0.50:
            return "moderate confidence"
        if score <= 0.75:
            return "cautious"
        return "high uncertainty"

    def to_dict(self) -> dict[str, Any]:
        return {
            "epistemic": self.epistemic,
            "aleatoric": self.aleatoric,
            "out_of_domain": self.out_of_domain,
            "data_quality": self.data_quality,
            "calibration_penalty": self.calibration_penalty,
            "boundary_ambiguity": self.boundary_ambiguity,
            "overall": self.overall,
            "confidence_label": self.confidence_label,
        }


def estimate_uncertainty(
    reg_predictions: np.ndarray,
    clf_probabilities: np.ndarray,
    neighbor_similarity: float,
    neighbor_uncertainty: float,
    calibration_error: float = 0.15,
    mean_probability: float | None = None,
) -> InferenceUncertainty:
    reg_predictions = np.asarray(reg_predictions, dtype=float)
    clf_probabilities = np.asarray(clf_probabilities, dtype=float)

    if mean_probability is None:
        mean_probability = float(np.mean(clf_probabilities)) if clf_probabilities.size else 0.5

    reg_spread = float(np.std(reg_predictions))
    clf_spread = float(np.std(clf_probabilities))
    epistemic = _clip01(max(reg_spread / 1.5, (1.0 - float(neighbor_similarity)) * 0.55))
    aleatoric = _clip01(max(clf_spread * 2.0, 1.0 - abs(float(mean_probability) - 0.5) * 2.0))
    out_of_domain = _clip01(1.0 - float(neighbor_similarity))
    data_quality = _clip01(float(neighbor_uncertainty))
    calibration_penalty = _clip01(float(calibration_error) / 0.35)
    boundary_ambiguity = _clip01(1.0 - abs(float(mean_probability) - 0.5) * 2.0)

    return InferenceUncertainty(
        epistemic=epistemic,
        aleatoric=aleatoric,
        out_of_domain=out_of_domain,
        data_quality=data_quality,
        calibration_penalty=calibration_penalty,
        boundary_ambiguity=boundary_ambiguity,
    )
