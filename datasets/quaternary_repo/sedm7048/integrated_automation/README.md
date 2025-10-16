# NequIP Training Automation

Automates end-to-end NequIP model training and per-composition testing workflows.

## Installation

Requirements:
- Python 3.7+
- NequIP
- PyTorch
- Weights & Biases (wandb)

## Basic Usage

```bash
python main.py \
    --mapper /path/to/mapper.json \
    --input /path/to/dataset.extxyz \
    --base-dir /path/to/output_dir \
    --chosen-comps Mo12S72W24 Mo24S72W12 \
    --test-comps Mo12S72W24 Mo24S72W12 Mo18S72W18
```

## Arguments

Required:
- `--mapper`: Path to JSON file mapping compositions to dataset indices
- `--input`: Path to input .extxyz dataset file
- `--base-dir`: Output directory for all generated files
- `--chosen-comps`: Space-separated list of compositions for training
- `--test-comps`: Space-separated list of compositions to test on

Optional:
- `--project`: wandb project name (default: "transferability_test")
- `--elements`: Space-separated list of chemical symbols (default: Mo S Se W)
- `--subset-script`: Path to create_subset.py (defaults to ./utils/create_subset.py)
- `--skip-train`: Skip training phase, test using existing checkpoint
- `--train-only`: Run training only, skip testing phase

## Example Workflows

### Standard Training and Testing

Train on two compositions and test on three:
```bash
python main.py \
    --mapper /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/utils/MoWSSe_allxyT_mapper.json \
    --input /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/training/MoWSSe_allxyT.extxyz \
    --base-dir /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/integrated_automation/experiment/Mo12S72W24 \
    --chosen-comps Mo12S72W24 \
    --test-comps Mo12S72W24 Mo24S72W12 Mo18S72W18 \
    --project my_experiment \
    --subset-script /data/oums-ml-dft-md-good/sedm7048/datasets/quaternary_repo/sedm7048/integrated_automation/create_subset.py
```

### Training Only

Train model without testing phase:
```bash
python main.py \
    --mapper data/mapper.json \
    --input data/full_dataset.extxyz \
    --base-dir outputs/training_only \
    --chosen-comps Mo12S72W24 Mo24S72W12 \
    --test-comps Mo12S72W24 \
    --train-only
```

### Testing Only

Test existing model on new compositions:
```bash
python main.py \
    --mapper data/mapper.json \
    --input data/full_dataset.extxyz \
    --base-dir outputs/existing_model \
    --chosen-comps Mo12S72W24 \
    --test-comps Mo18S72W18 S72W36 Mo36S72 \
    --skip-train
```

## Output Structure

```
base-dir/
├── chosen.extxyz           # Training dataset
├── test.extxyz            # Combined test dataset
├── config.yaml            # NequIP configuration
└── outputs/              # Training outputs
    └── latest/
        ├── best.ckpt    # Best model checkpoint
        ├── test_predictions_dataset0.xyz  # Model predictions
        └── results/
            └── test_metrics.yaml  # Test metrics
```
