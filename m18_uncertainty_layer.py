from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from uncertainty_layer import estimate_uncertainty


def build_m18_uncertainty_report(
    prediction_path: str | Path = "outputs_m15/random_forest_predictions.parquet",
    training_table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    out_dir: str | Path = "outputs_m18",
) -> dict[str, Any]:
    pred_df = pd.read_parquet(prediction_path)
    train_df = pd.read_parquet(training_table_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    neighbor_uncertainty = float(pd.to_numeric(train_df.get("uncertainty_overall", 0.5), errors="coerce").fillna(0.5).mean())
    epistemic_source = pd.to_numeric(pred_df.get("epistemic_std", 0.0), errors="coerce").fillna(0.0)
    aleatoric_source = pd.to_numeric(pred_df.get("aleatoric_std", 0.0), errors="coerce").fillna(0.0)

    rows: list[dict[str, Any]] = []
    for _, row in pred_df.head(250).iterrows():
        reg_predictions = np.asarray(
            [
                float(row.get("y_pred", np.nan)),
                float(row.get("y_pred", np.nan)) + float(row.get("epistemic_std", 0.0)),
                float(row.get("y_pred", np.nan)) - float(row.get("epistemic_std", 0.0)),
            ],
            dtype=float,
        )
        clf_probs = np.asarray(
            [
                float(row.get("y_pred_proba", 0.5)),
                min(1.0, float(row.get("y_pred_proba", 0.5)) + 0.05),
                max(0.0, float(row.get("y_pred_proba", 0.5)) - 0.05),
            ],
            dtype=float,
        )
        unc = estimate_uncertainty(
            reg_predictions=reg_predictions,
            clf_probabilities=clf_probs,
            neighbor_similarity=max(0.0, 1.0 - float(row.get("epistemic_std", 0.0))),
            neighbor_uncertainty=neighbor_uncertainty,
        )
        rows.append(
            {
                "inchikey": row.get("inchikey"),
                "model_family": row.get("model_family"),
                "overall_uncertainty": unc.overall,
                "confidence_label": unc.confidence_label,
                "epistemic_component": unc.epistemic,
                "aleatoric_component": unc.aleatoric,
                "ood_component": unc.out_of_domain,
                "data_quality_component": unc.data_quality,
            }
        )

    report_df = pd.DataFrame(rows)
    report_df.to_csv(out_dir / "uncertainty_report.csv", index=False)
    summary = {
        "module": "m18_uncertainty_layer",
        "n_rows_profiled": int(len(report_df)),
        "mean_epistemic_std_from_m15": float(epistemic_source.mean()),
        "mean_aleatoric_std_from_m15": float(aleatoric_source.mean()),
        "mean_overall_uncertainty": float(report_df["overall_uncertainty"].mean()) if not report_df.empty else None,
    }
    (out_dir / "uncertainty_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_m18_uncertainty_report(), indent=2))
