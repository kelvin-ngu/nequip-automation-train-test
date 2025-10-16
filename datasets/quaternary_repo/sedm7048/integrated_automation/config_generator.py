from pathlib import Path
from typing import List, Dict, Any

from constants import (
    CUTOFF_RADIUS,
    MODEL_DEFAULTS,
    ENERGY_SHIFTS,
    DEFAULT_PROJECT
)

def generate_train_config(chosen_comps: List[str], elements: List[str], test_path: Path) -> Dict[str, Any]:
    """Generate complete NequIP configuration including testing.
    
    Args:
        chosen_comps: List of compositions used for training
        elements: List of chemical elements in the system
        test_path: Path to combined test.extxyz file
    
    Returns:
        Dictionary containing full NequIP configuration
    """
    chosen_label = "_".join(chosen_comps)
    
    return {
        "run": ["train", "val", "test"],  # Modified to include test
        "cutoff_radius": CUTOFF_RADIUS,
        "num_layers": MODEL_DEFAULTS["num_layers"],
        "l_max": MODEL_DEFAULTS["l_max"],
        "num_features": MODEL_DEFAULTS["num_features"],
        "chemical_symbols": elements,
        "model_type_names": "${chemical_symbols}",
        "monitored_metric": "val0_epoch/weighted_sum",
        "data": {
            "_target_": "nequip.data.datamodule.ASEDataModule",
            "seed": 456,
            "split_dataset": {
                "file_path": "chosen.extxyz",
                "train": 0.9,
                "val": 0.1,
            },
            "test_file_path": str(test_path),  # Add test dataset
            "transforms": [
                {"_target_": "nequip.data.transforms.ChemicalSpeciesToAtomTypeMapper",
                 "chemical_symbols": "${chemical_symbols}"},
                {"_target_": "nequip.data.transforms.NeighborListTransform",
                 "r_max": "${cutoff_radius}"},
            ],
            "train_dataloader": {
                "_target_": "torch.utils.data.DataLoader",
                "batch_size": 1,
                "num_workers": 1,
                "shuffle": True,
            },
            "val_dataloader": {
                "_target_": "torch.utils.data.DataLoader",
                "batch_size": MODEL_DEFAULTS["batch_size"],
                "num_workers": "${data.train_dataloader.num_workers}",
            },
            "test_dataloader": {
                "_target_": "torch.utils.data.DataLoader",
                "batch_size": MODEL_DEFAULTS["batch_size"],
                "num_workers": MODEL_DEFAULTS["num_workers"],
                "shuffle": False,
            },
            "stats_manager": {
                "_target_": "nequip.data.CommonDataStatisticsManager",
                "dataloader_kwargs": {"batch_size": MODEL_DEFAULTS["batch_size"]},
                "type_names": "${model_type_names}",
            },
        },
        "trainer": {
            "_target_": "lightning.Trainer",
            "accelerator": "gpu",
            "devices": 1,
            "enable_checkpointing": True,
            "max_epochs": 5000,
            "max_time": "03:00:00:00",
            "log_every_n_steps": 20,
            "logger": [{
                "_target_": "lightning.pytorch.loggers.wandb.WandbLogger",
                "project": f"{DEFAULT_PROJECT}",
                "name": f"{chosen_label}",
                "save_dir": "${hydra:runtime.output_dir}",
                "tags": chosen_comps,
            }],
            "callbacks": [
                {"_target_": "lightning.pytorch.callbacks.EarlyStopping",
                 "monitor": "${monitored_metric}",
                 "mode": "min",
                 "min_delta": 1e-3,
                 "patience": 20},
                {"_target_": "lightning.pytorch.callbacks.ModelCheckpoint",
                 "monitor": "${monitored_metric}",
                 "mode": "min",
                 "dirpath": "${hydra:runtime.output_dir}",
                 "filename": "best",
                 "save_last": True},
                {"_target_": "lightning.pytorch.callbacks.LearningRateMonitor",
                 "logging_interval": "epoch"},
                {"_target_": "nequip.train.callbacks.TestTimeXYZFileWriter",
                 "out_file": "${hydra:runtime.output_dir}/test_predictions",
                 "output_fields_from_original_dataset": ["total_energy", "forces"],
                 "chemical_symbols": "${chemical_symbols}"},
            ],
        },
        "training_module": _get_training_module_config(elements),
    }

def _get_training_module_config(elements: List[str]) -> Dict[str, Any]:
    """Generate training module configuration section."""
    return {
        "_target_": "nequip.train.EMALightningModule",
        "ema_decay": 0.99,
        "loss": {
            "_target_": "nequip.train.EnergyForceLoss",
            "per_atom_energy": True,
            "coeffs": {"total_energy": 1.0, "forces": 1.0},
        },
        "val_metrics": {
            "_target_": "nequip.train.EnergyForceMetrics",
            "coeffs": {"total_energy_mae": 1.0, "forces_mae": 1.0},
        },
        "train_metrics": "${training_module.val_metrics}",
        "test_metrics": "${training_module.val_metrics}",
        "optimizer": {"_target_": "torch.optim.Adam", "lr": 0.0005},
        "lr_scheduler": {
            "scheduler": {
                "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                "factor": 0.5,
                "patience": 20,
                "threshold": 0.2,
                "min_lr": 1e-6,
            },
            "monitor": "${monitored_metric}",
            "interval": "epoch",
            "frequency": 1,
        },
        "model": {
            "_target_": "nequip.model.NequIPGNNModel",
            "compile_mode": "compile",
            "seed": 456,
            "model_dtype": "float32",
            "type_names": "${model_type_names}",
            "r_max": "${cutoff_radius}",
            "num_bessels": 8,
            "bessel_trainable": False,
            "polynomial_cutoff_p": 6,
            "num_layers": "${num_layers}",
            "l_max": "${l_max}",
            "parity": True,
            "num_features": "${num_features}",
            "radial_mlp_depth": 2,
            "radial_mlp_width": 64,
            "avg_num_neighbors": "${training_data_stats:num_neighbors_mean}",
            "per_type_energy_scales": "${training_data_stats:per_type_forces_rms}",
            "per_type_energy_shifts": ENERGY_SHIFTS,
            "per_type_energy_scales_trainable": False,
            "per_type_energy_shifts_trainable": False,
            "pair_potential": {
                "_target_": "nequip.nn.pair_potential.ZBL",
                "units": "metal",
                "chemical_species": "${chemical_symbols}",
            },
        },
    }
