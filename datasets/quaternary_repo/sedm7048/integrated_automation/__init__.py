"""NequIP training automation package."""

import os
import sys
from pathlib import Path

# Add package directory to path for relative imports
package_dir = Path(__file__).resolve().parent
if str(package_dir) not in sys.path:
    sys.path.append(str(package_dir))

__version__ = "0.1.0"

# Local imports
from .main import main
from .arg_parser import parse_args
from .config_generator import generate_train_config
from .constants import DEFAULT_ELEMENTS, DEFAULT_PROJECT
from .utils import run_cmd, write_yaml, find_latest_checkpoint  # Added missing utils

__all__ = [
    "main",
    "parse_args",
    "generate_train_config",
    "DEFAULT_ELEMENTS",
    "DEFAULT_PROJECT",
    # Add utility functions for external use
    "run_cmd",
    "write_yaml",
    "find_latest_checkpoint",
]
