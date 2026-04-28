from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from experiments_layer import run_surrogate_experiments


def run_m19b_evaluation(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    artifact_path: str | Path = "outputs_m17/smiles_surrogate_bundle.joblib",
    out_dir: str | Path = "outputs_m19b",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = run_surrogate_experiments(table_path=table_path, artifact_path=artifact_path, out_dir=out_dir)

    metrics_path = out_dir / "surrogate_metrics.csv"
    metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
    wrapped: dict[str, Any] = {
        "module": "m19b_evaluation_layer",
        "evaluation_outputs": {
            "metrics_csv": str(metrics_path),
            "fold_predictions_csv": str(out_dir / "fold_predictions.csv"),
            "per_kinase_metrics_csv": str(out_dir / "per_kinase_metrics.csv"),
            "bootstrap_ci_csv": str(out_dir / "bootstrap_confidence_intervals.csv"),
            "uncertainty_alignment_csv": str(out_dir / "uncertainty_alignment.csv"),
        },
        "headline": metrics.to_dict(orient="records"),
        **summary,
    }
    (out_dir / "m19b_evaluation_summary.json").write_text(json.dumps(wrapped, indent=2), encoding="utf-8")
    return wrapped


if __name__ == "__main__":
    print(json.dumps(run_m19b_evaluation(), indent=2))
