# -----------------
# helper utilities
# -----------------
import os
import subprocess
from pathlib import Path
import yaml

def run_cmd(cmd, cwd=None):
    """Execute shell command with proper error handling."""
    print(f"\n>>> Running: {' '.join(map(str, cmd))}")
    subprocess.run(cmd, check=True, cwd=cwd)


def write_yaml(obj, path: Path):
    """Write dictionary to YAML file, creating parent dirs if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(obj, f, sort_keys=False)
    print(f"Wrote {path}")


def find_latest_checkpoint(root: Path, pattern="best.ckpt") -> Path:
    """Find most recent checkpoint file matching pattern under root."""
    ckpts = list(root.glob(f"**/{pattern}"))
    if not ckpts:
        raise FileNotFoundError(f"No {pattern} found under {root}")
    return max(ckpts, key=os.path.getmtime)


def newest_metrics_after(root: Path, since_ts: float) -> Path | None:
    """Find newest results/test_metrics.yaml under root with mtime >= since_ts."""
    candidates = [p for p in root.glob("**/results/test_metrics.yaml")
                  if os.path.getmtime(p) >= since_ts]
    if not candidates:
        return None
    return max(candidates, key=os.path.getmtime)
