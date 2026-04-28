from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from results_exporter_layer import export_llm_ready_results


def run_m20_results_export(
    pipeline_metrics_path: str | Path = "outputs_m15/model_metrics.csv",
    surrogate_summary_path: str | Path = "outputs_m19/surrogate_summary.json",
    out_dir: str | Path = "outputs_m20",
) -> dict[str, Any]:
    conclusion = export_llm_ready_results(
        pipeline_metrics_path=pipeline_metrics_path,
        surrogate_summary_path=surrogate_summary_path,
        out_dir=out_dir,
    )
    wrapped = {"module": "m20_results_exporter_layer", **conclusion}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(out_dir, "m20_wrapped_summary.json").write_text(json.dumps(wrapped, indent=2), encoding="utf-8")
    return wrapped


if __name__ == "__main__":
    print(json.dumps(run_m20_results_export(), indent=2))
