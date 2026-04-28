from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from dataloader_layer import prepare_surrogate_training_frame


def build_m16_dataset_summary(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    out_dir: str | Path = "outputs_m16",
) -> dict[str, Any]:
    bundle = prepare_surrogate_training_frame(table_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle.frame.head(50).to_csv(out_dir / "surrogate_dataset_preview.csv", index=False)
    summary = {
        "module": "m16_dataloader_layer",
        "input_table": str(table_path),
        "n_rows": bundle.summary["n_rows"],
        "n_unique_smiles": bundle.summary["n_unique_smiles"],
        "n_unique_scaffolds": bundle.summary.get("n_unique_scaffolds"),
        "n_unique_kinases": bundle.summary.get("n_unique_kinases"),
        "split_counts": bundle.summary["split_counts"],
        "activity_counts": bundle.summary["activity_counts"],
        "benchmark_rows": bundle.summary.get("benchmark_rows"),
        "deployment_rows": bundle.summary.get("deployment_rows"),
        "scientific_goal": "cross_kinase_generalization_and_off_target_reasoning",
        "deployment_goal": "single_smiles_screening_with_domain_warnings",
        "upstream_dependencies": [
            "outputs_m10/final_training_table_temporal.parquet",
            "outputs_m15/model_metrics.csv",
        ],
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(build_m16_dataset_summary(), indent=2))
