from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


def export_llm_ready_results(
    pipeline_metrics_path: str | Path = "outputs_m15/model_metrics.csv",
    surrogate_summary_path: str | Path = "outputs_m19/surrogate_summary.json",
    out_dir: str | Path = "outputs_final_report",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline_metrics = pd.read_csv(pipeline_metrics_path) if Path(pipeline_metrics_path).exists() else pd.DataFrame()
    surrogate_summary = json.loads(Path(surrogate_summary_path).read_text(encoding="utf-8")) if Path(surrogate_summary_path).exists() else {}

    best_pipeline = None
    if not pipeline_metrics.empty and "rmse" in pipeline_metrics.columns:
        best_pipeline = pipeline_metrics.sort_values("rmse", ascending=True).iloc[0].to_dict()
    elif not pipeline_metrics.empty:
        best_pipeline = pipeline_metrics.iloc[0].to_dict()

    conclusion = {
        "executive_summary": {
            "pipeline_status": "complete",
            "best_available_classical_model": best_pipeline,
            "scientific_benchmark_model": {
                "goal": "cross_kinase_generalization_and_off_target_reasoning",
                "reference_metrics_source": str(pipeline_metrics_path),
            },
            "deployment_surrogate_model": surrogate_summary,
            "single_conclusion": (
                "The project should treat kinase-aware cross-kinase benchmarking as the primary scientific result. "
                "The ligand-only single-SMILES model is a secondary deployment layer and must be accompanied by "
                "calibration, uncertainty, and applicability-domain warnings."
            ),
        },
        "llm_interpretation_guide": [
            "Use kinase-aware and cross-kinase metrics for the scientific claims of the project.",
            "Use the ligand-only surrogate only for user-facing SMILES inference and screening triage.",
            "High uncertainty or low scaffold support means the result should not guide real decisions.",
        ],
    }

    (out_dir / "llm_ready_results.json").write_text(json.dumps(conclusion, indent=2), encoding="utf-8")
    (out_dir / "llm_ready_results.md").write_text(
        "\n".join(
            [
                "# Final Conclusion",
                "",
                conclusion["executive_summary"]["single_conclusion"],
                "",
                "## Interpretation Guide",
                *[f"- {line}" for line in conclusion["llm_interpretation_guide"]],
            ]
        ),
        encoding="utf-8",
    )
    return conclusion
