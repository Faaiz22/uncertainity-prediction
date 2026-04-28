from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from training_layer import train_smiles_surrogate


def run_m17_training(
    table_path: str | Path = "outputs_m10/final_training_table_temporal.parquet",
    out_dir: str | Path = "outputs_m17",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = train_smiles_surrogate(table_path=table_path, artifact_dir=out_dir)
    summary = {
        "module": "m17_training_layer",
        **artifacts.summary,
        "artifact_dir": str(out_dir),
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_m17_training(), indent=2))
