#!/usr/bin/env python3
"""End-to-end NequIP training + per-composition testing."""

import os
import subprocess
import time
from pathlib import Path
import pandas as pd
import yaml

from constants import DEFAULT_ELEMENTS, DEFAULT_PROJECT
from config_generator import generate_train_config
from arg_parser import parse_args
from utils import run_cmd, write_yaml, find_latest_checkpoint, newest_metrics_after

# --------------
# main routine
# --------------
def main():
    args = parse_args()

    mapper = Path(args.mapper).resolve()
    input_dataset = Path(args.input).resolve()
    base_dir = Path(args.base_dir).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    chosen_comps = list(args.chosen_comps)
    test_comps = list(args.test_comps)
    project = args.project
    elements = list(args.elements)

    # resolve subset script path
    if args.subset_script:
        subset_script = Path(args.subset_script).resolve()
    else:
        subset_script = (Path(__file__).resolve().parent / "utils" / "create_subset.py")
    if not subset_script.exists():
        raise FileNotFoundError(
            f"Subset script not found at {subset_script}. "
            "Pass --subset-script to point to your create_subset.py."
        )

    chosen_path = base_dir / "chosen.extxyz"
    test_path = base_dir / "test.extxyz"  # Changed from test_dir
    outputs_root = base_dir / "outputs"

    # ------------------------
    # 1) create subset (opt.)
    # ------------------------
    if not args.skip_train:
        run_cmd([
            "python", str(subset_script),
            "--mapper", str(mapper),
            "--input", str(input_dataset),
            "--chosen-out", str(chosen_path),
            "--test-out", str(test_path),
            "--comps", *chosen_comps,
            "--test-comps", *test_comps,
        ])
        if not chosen_path.exists():
            raise FileNotFoundError(f"Expected {chosen_path} after subset creation.")
        if not test_path.exists():
            raise FileNotFoundError(f"Expected test file {test_path}")

    # label used in logging & test names
    chosen_label = "_".join(chosen_comps)

    # ------------------------
    # 2) write train+test config
    # ------------------------
    if not args.skip_train:
        config_yaml = base_dir / "config.yaml"
        config = generate_train_config(chosen_comps, elements, test_path)
        write_yaml(config, config_yaml)

    # ------------------------
    # 3) run training and testing
    # ------------------------
    if not args.skip_train:
        run_cmd(["nequip-train", "--config-path", str(base_dir), "--config-name", "config"], cwd=str(base_dir))

    if args.train_only:
        print("Train-only requested; skipping results processing.")
        return

    # ------------------------
    # 4) process results
    # ------------------------
    best_ckpt = find_latest_checkpoint(outputs_root, pattern="best.ckpt")
    latest_run = best_ckpt.parent

    # Analyze predictions
    from analyze_predictions import analyze_predictions
    predictions_file = latest_run / "test_predictions_dataset0.xyz"
    if predictions_file.exists():
        print("\nAnalyzing model predictions...")
        results_df = analyze_predictions(
            predictions_file, 
            latest_run,
            training_compositions=chosen_comps,
            append=True  # Always append to keep history
        )
        
        # Log summary statistics
        print("\nSummary of Results:")
        print("Training compositions:", ', '.join(chosen_comps))
        print(f"Average Force RMSE: {results_df['mean_force_rmse_eVA'].mean():.6f} eV/Å")
        print(f"Average Energy Error: {results_df['mean_energy_error_eV_per_atom'].mean():.6f} eV/atom")
        
        # Print separate statistics for in-training vs out-of-training compositions
        if 'in_training' in results_df.columns:
            print("\nBreakdown by training status:")
            for in_train in [True, False]:
                subset = results_df[results_df['in_training'] == in_train]
                if not subset.empty:
                    status = "In-training" if in_train else "Out-of-training"
                    print(f"\n{status} compositions:")
                    print(f"Average Force RMSE: {subset['mean_force_rmse_eVA'].mean():.6f} eV/Å")
                    print(f"Average Energy Error: {subset['mean_energy_error_eV_per_atom'].mean():.6f} eV/atom")
    print(f"Using checkpoint: {best_ckpt}")
    
    # Look for prediction files
    predictions = list(latest_run.glob("test_predictions_dataset*.xyz"))
    if not predictions:
        print("⚠️ No prediction files found")
        return

    print(f"✅ All done. Predictions saved to:")
    for p in predictions:
        print(f"  {p}")

if __name__ == "__main__":
    main()
