from __future__ import annotations

from experiments_layer import run_surrogate_experiments
from results_exporter_layer import export_llm_ready_results
from training_layer import train_smiles_surrogate


def main() -> None:
    artifacts = train_smiles_surrogate()
    print("trained", artifacts.summary)
    summary = run_surrogate_experiments(artifact_path=artifacts.artifact_path)
    print("experiments", summary)
    conclusion = export_llm_ready_results()
    print("final_report", conclusion["executive_summary"]["single_conclusion"])


if __name__ == "__main__":
    main()
