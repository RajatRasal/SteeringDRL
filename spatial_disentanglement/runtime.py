"""Helpers for running the spatial project from the repository root."""

from __future__ import annotations

import os
import sys
from pathlib import Path


SPATIAL_ROOT = Path(__file__).resolve().parent
REPOSITORY_ROOT = SPATIAL_ROOT.parent


def enter_spatial_root(path_options=("--params", "--weight", "--test_slots", "--save_path")):
    """Keep legacy project-relative paths working for root-launched modules."""
    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))
    args = sys.argv[1:]
    index = 0
    while index < len(args):
        arg = args[index]
        option, separator, value = arg.partition("=")
        if option in path_options:
            value_index = index if separator else index + 1
            if not separator and value_index >= len(args):
                index += 1
                continue
            raw_value = value if separator else args[value_index]
            candidate = Path(raw_value).expanduser()
            if not candidate.is_absolute():
                from_repository = REPOSITORY_ROOT / candidate
                from_spatial = SPATIAL_ROOT / candidate
                if from_repository.exists():
                    candidate = from_repository
                else:
                    candidate = from_spatial
            if separator:
                args[index] = f"{option}={candidate.resolve()}"
            else:
                args[value_index] = str(candidate.resolve())
                index = value_index
        index += 1
    sys.argv[1:] = args
    os.chdir(SPATIAL_ROOT)
