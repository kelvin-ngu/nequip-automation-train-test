from ase.io import read
from ase.formula import Formula
import numpy as np
from collections import defaultdict
import pandas as pd
from pathlib import Path

def analyze_predictions(predictions_file: Path, output_dir: Path, 
                     training_compositions: list = None, 
                     append: bool = True) -> pd.DataFrame:
    """Analyze NequIP predictions and calculate per-composition errors.
    
    Args:
        predictions_file: Path to the predictions xyz file
        output_dir: Directory to save the results CSV
        training_compositions: List of compositions used for training
        append: If True, append results to existing CSV file instead of overwriting
        
    Returns:
        DataFrame containing the analysis results
    """
    # Load all frames
    frames = read(predictions_file, index=":")

    # Hashmaps to store errors per composition
    force_rmses_by_comp = defaultdict(list)
    energy_errors_by_comp = defaultdict(list)

    for atoms in frames:
        # Determine composition key
        comp = str(Formula(atoms.get_chemical_formula(mode="hill")))  # e.g. "Mo12S72W24"
        print(f"Analyzing frame with composition: {comp}")

        # Extract predictions & reference
        f_pred = atoms.get_forces()
        f_ref  = atoms.arrays["original_dataset_forces"]
        e_pred = atoms.get_potential_energy()
        e_ref  = atoms.info["original_dataset_energy"]

        # Compute errors
        force_rmse = np.sqrt(np.mean((f_pred - f_ref)**2))
        energy_err = (e_pred - e_ref) / len(atoms)

        # Store by composition
        force_rmses_by_comp[comp].append(force_rmse)
        energy_errors_by_comp[comp].append(energy_err)

    # Compute averages and save to CSV
    records = []
    for comp in sorted(force_rmses_by_comp):
        records.append({
            "composition": comp,
            "mean_force_rmse_eVA": np.mean(force_rmses_by_comp[comp]),
            "std_force_rmse_eVA": np.std(force_rmses_by_comp[comp]),
            "mean_energy_error_eV_per_atom": np.mean(energy_errors_by_comp[comp]),
            "std_energy_error_eV_per_atom": np.std(energy_errors_by_comp[comp]),
            "num_frames": len(force_rmses_by_comp[comp]),
        })

    df = pd.DataFrame(records)
    
    # Add metadata about the run
    from datetime import datetime
    df['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    df['prediction_file'] = str(predictions_file)
    
    # Add training composition information
    if training_compositions:
        df['training_compositions'] = ','.join(sorted(training_compositions))
        # Mark if test composition was in training set
        df['in_training'] = df['composition'].apply(lambda x: x in training_compositions)
    
    # Save results
    csv_path = output_dir / "composition_errors.csv"
    
    if append and csv_path.exists():
        # Read existing CSV and append new results
        existing_df = pd.read_csv(csv_path)
        combined_df = pd.concat([existing_df, df], ignore_index=True)
        combined_df.to_csv(csv_path, index=False)
        print(f"\n✅ Appended new results to: {csv_path}")
    else:
        # Create new CSV
        df.to_csv(csv_path, index=False)
        print(f"\n✅ Created new results file: {csv_path}")
    
    print("\n=== Latest Composition-wise Averages ===")
    print(df.to_string(index=False))
    
    return df


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Analyze NequIP predictions by composition")
    parser.add_argument("predictions", type=Path, help="Path to predictions file")
    parser.add_argument("--output-dir", type=Path, default=Path.cwd(),
                       help="Directory to save results (default: current directory)")
    parser.add_argument("--training-comps", nargs="+", 
                       help="List of compositions used for training")
    parser.add_argument("--append", action="store_true",
                       help="Append to existing CSV instead of overwriting")
    args = parser.parse_args()
    
    analyze_predictions(args.predictions, args.output_dir, 
                       training_compositions=args.training_comps,
                       append=args.append)
