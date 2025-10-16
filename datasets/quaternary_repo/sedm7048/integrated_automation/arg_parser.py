import argparse
from pathlib import Path
from argparse import Namespace

from constants import DEFAULT_ELEMENTS, DEFAULT_PROJECT

def parse_args() -> Namespace:
    """Parse and validate command line arguments."""
    parser = argparse.ArgumentParser(description="Automate NequIP training + per-composition testing.")
    parser.add_argument("--mapper", required=True, help="Path to mapper JSON for subset creation")
    parser.add_argument("--input", required=True, help="Path to input .extxyz dataset")
    parser.add_argument("--base-dir", required=True, help="Base directory for all outputs")
    parser.add_argument("--chosen-comps", nargs="+", required=True, help="Compositions used for training")
    parser.add_argument("--test-comps", nargs="+", required=True, help="Compositions to test")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help="wandb project name")
    parser.add_argument("--elements", nargs="+", default=DEFAULT_ELEMENTS, help="Chemical symbols")
    parser.add_argument("--subset-script", default=None,
                       help="Path to create_subset.py (defaults to ./utils/create_subset.py)")
    parser.add_argument("--skip-train", action="store_true", help="Skip training; test using existing best.ckpt")
    parser.add_argument("--train-only", action="store_true", help="Run training only; skip tests")
    
    return parser.parse_args()
