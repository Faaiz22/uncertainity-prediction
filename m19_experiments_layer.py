from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from experiments_layer import run_surrogate_experiments


def run_m19_experiments(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    artifact_path: str | Path = "outputs_m17/smiles_surrogate_bundle.joblib",
    out_dir: str | Path = "outputs_m19",
) -> dict[str, Any]:
    summary = run_surrogate_experiments(table_path=table_path, artifact_path=artifact_path, out_dir=out_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapped = {"module": "m19_experiments_layer", **summary}
    (out_dir / "m19_experiment_summary.json").write_text(json.dumps(wrapped, indent=2), encoding="utf-8")
    return wrapped


if __name__ == "__main__":
    print(json.dumps(run_m19_experiments(), indent=2))
