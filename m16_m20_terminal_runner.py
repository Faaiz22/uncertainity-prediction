from __future__ import annotations

from m16_dataloader_layer import build_m16_dataset_summary
from m17_training_layer import run_m17_training
from m18_uncertainty_layer import build_m18_uncertainty_report
from m19_experiments_layer import run_m19_experiments
from m19b_evaluation_layer import run_m19b_evaluation
from m20_results_exporter_layer import run_m20_results_export


def main() -> None:
    print("m16", build_m16_dataset_summary())
    print("m17", run_m17_training())
    print("m18", build_m18_uncertainty_report())
    print("m19", run_m19_experiments())
    print("m19b", run_m19b_evaluation())
    print("m20", run_m20_results_export())


if __name__ == "__main__":
    main()
