"""Centralized pathlib path resolver for the IoT Sitting Posture AI pipeline.

Resolves project roots dynamically using ``Path(__file__).resolve()``, upward
marker discovery, and optional environment overrides so every training, audit,
export, and dataset-packaging script works regardless of the current working
directory (CWD) or folder depth.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Iterable


def find_upward(start: Path, marker: str) -> Path | None:
    """Walk up from *start* until a directory containing *marker* is found."""
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / marker).exists():
            return candidate
    return None


def ensure_sys_path(*dirs: Path) -> None:
    """Idempotently prepend resolved directory paths to ``sys.path``."""
    for d in dirs:
        s = str(Path(d).resolve())
        if s not in sys.path:
            sys.path.insert(0, s)


def require_path(path: Path, hint: str = "") -> Path:
    """Return resolved *path* if it exists, otherwise raise an informative error."""
    p = Path(path).resolve()
    if not p.exists():
        extra = f" ({hint})" if hint else ""
        raise FileNotFoundError(f"Required path not found: {p}{extra}")
    return p


def resolve_first_existing(candidates: Iterable[Path], description: str = "file") -> Path:
    """Return the first existing resolved path from *candidates*."""
    checked: list[Path] = []
    for c in candidates:
        p = Path(c).expanduser().resolve()
        checked.append(p)
        if p.exists():
            return p
    searched = "\n  - ".join(str(p) for p in checked)
    raise FileNotFoundError(f"Could not locate {description}. Searched:\n  - {searched}")


def _resolve_ai_root() -> Path:
    env_ai = os.environ.get("IOT_AI_ROOT")
    if env_ai:
        return Path(env_ai).expanduser().resolve()
    here = Path(__file__).resolve().parent
    return find_upward(here, "datasets") or here


def _resolve_report_root(ai_root: Path) -> Path:
    env_rep = os.environ.get("IOT_REPORT_ROOT")
    if env_rep:
        return Path(env_rep).expanduser().resolve()
    found = find_upward(ai_root, "02_Phan_Mem")
    return found if found is not None else ai_root.parent


def _resolve_rpi_system_dir(report_root: Path) -> Path:
    env_rpi = os.environ.get("IOT_RPI_DIR")
    if env_rpi:
        return Path(env_rpi).expanduser().resolve()
    for candidate in (
        report_root / "02_Phan_Mem" / "rpi5_posture_system",
        report_root / "rpi5_posture_system",
    ):
        if candidate.exists():
            return candidate.resolve()
    return (report_root / "02_Phan_Mem" / "rpi5_posture_system").resolve()


AI_ROOT: Path = _resolve_ai_root()
REPORT_ROOT: Path = _resolve_report_root(AI_ROOT)

DATASETS_DIR: Path = AI_ROOT / "datasets"
KAGGLE_DIR: Path = AI_ROOT / "kaggle_datasets"
PAPERS_DIR: Path = AI_ROOT / "papers"
SRC1_DIR: Path = AI_ROOT / "src_direction1"
SRC2_DIR: Path = AI_ROOT / "src_direction2"

HARDWARE_DIR: Path = REPORT_ROOT / "01_Phan_Cung"
SOFTWARE_DIR: Path = REPORT_ROOT / "02_Phan_Mem"
SECURITY_DIR: Path = REPORT_ROOT / "03_Bao_Mat"
RPI_SYSTEM_DIR: Path = _resolve_rpi_system_dir(REPORT_ROOT)
RPI_MODELS_DIR: Path = RPI_SYSTEM_DIR / "models"


if __name__ == "__main__":
    for name in (
        "REPORT_ROOT",
        "AI_ROOT",
        "DATASETS_DIR",
        "SRC1_DIR",
        "SRC2_DIR",
        "KAGGLE_DIR",
        "RPI_SYSTEM_DIR",
        "RPI_MODELS_DIR",
    ):
        p = globals()[name]
        status = "OK" if p.exists() else "MISSING"
        print(f"{name:16s} [{status:7s}] -> {p}")
