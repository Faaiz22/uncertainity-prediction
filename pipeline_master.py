#!/usr/bin/env python3
"""
Master pipeline runner for local kinase dataset processing.

Pipeline stages (NO SYNTHETIC DATA):
1. m0_data_loader: Load Excel → standardize → filter by constraints
2. m1_fetch_layer_local: Transform to pipeline format with uncertainties
3. m2_normalization_layer: Standardize SMILES, compute descriptors
4. m3_validation_layer: Validate chemistry, compute similarity
5. m4_connectivity_layer: Scaffold analysis, family clustering
6. m5_protein_representation: Protein embeddings (mock for local data)
7. m6_label_engine_local: Assign activity labels, enforce constraints
8. m7_negative_sampling: Generate negatives (ONLY from experimental data)
9. m8_sampling_layer_local: Final training table with weights
10. m9_ligand_features: 3D conformer generation, molecular features

Constraints enforced throughout:
- Per kinase: 15-20 actives, 40-50 inactives
- Ratio: 1:2 (active:inactive) = 0.33
- NO synthetic/fake data - only real experimental records
"""

import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
log = logging.getLogger("pipeline_master")


def main():
    excel_file = Path("c:/Users/ASUS/Downloads/Final/FINAL DATSET.xlsx")
    base_output = Path("c:/Users/ASUS/Downloads/Final/outputs")
    
    if not excel_file.exists():
        log.error(f"Excel file not found: {excel_file}")
        return False
    
    log.info("="*80)
    log.info("KINASE DATASET PROCESSING PIPELINE (LOCAL DATA - NO SYNTHETIC)")
    log.info("="*80)
    
    stages = [
        ("m0_data_loader", "Load & standardize Excel data, apply constraints"),
        ("m1_fetch_layer_local", "Transform to pipeline format with uncertainties"),
        ("m2_normalization_layer", "Standardize SMILES & compute molecular descriptors"),
        ("m3_validation_layer", "Validate chemistry & compute similarity metrics"),
        ("m4_connectivity_layer", "Scaffold analysis & family clustering"),
        ("m5_protein_representation", "Protein sequence/structure representations"),
        ("m6_label_engine_local", "Assign activity labels with constraint enforcement"),
        ("m7_negative_sampling", "Generate negatives (real data only)"),
        ("m8_sampling_layer_local", "Create training table with sample weights"),
        ("m9_ligand_features", "3D conformer generation & feature extraction"),
    ]
    
    log.info("\nPipeline stages:")
    for i, (stage, desc) in enumerate(stages, 1):
        log.info(f"  {i:2d}. {stage:30s} - {desc}")
    
    log.info("\n" + "="*80)
    log.info("NOTE: Run each stage's command sequentially in terminal")
    log.info("="*80)
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
