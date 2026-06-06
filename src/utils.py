"""
EzNutri MLOps — Shared Utilities
"""

import json
import os
import glob
import re
from pathlib import Path
from datetime import datetime


def get_latest_model_path(models_dir: str) -> str | None:
    """Return the path of the highest-versioned model_vN.keras in models_dir."""
    pattern = os.path.join(models_dir, "model_v*.keras")
    files   = glob.glob(pattern)
    if not files:
        return None

    def _version(path: str) -> int:
        m = re.search(r"model_v(\d+)\.keras", path)
        return int(m.group(1)) if m else 0

    return max(files, key=_version)


def get_next_version(models_dir: str) -> int:
    """Return the next model version number (max existing + 1, or 1 if none)."""
    pattern = os.path.join(models_dir, "model_v*.keras")
    files   = glob.glob(pattern)
    if not files:
        return 1
    versions = []
    for f in files:
        m = re.search(r"model_v(\d+)\.keras", f)
        if m:
            versions.append(int(m.group(1)))
    return max(versions) + 1


def get_class_names(dataset_dir: str) -> list[str]:
    """Return sorted list of class names (subdirectory names in dataset_dir)."""
    return sorted([
        d for d in os.listdir(dataset_dir)
        if os.path.isdir(os.path.join(dataset_dir, d))
        and not d.startswith(".")
    ])


def save_json(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def print_header(title: str) -> None:
    width = 60
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width)


def print_ok(msg: str) -> None:
    print(f"  ✓  {msg}")


def print_warn(msg: str) -> None:
    print(f"  ⚠  {msg}")


def print_fail(msg: str) -> None:
    print(f"  ✗  {msg}")
