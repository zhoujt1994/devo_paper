"""Locations used by every figure script. No absolute path appears anywhere else.

REPO        root of this repository
SRC         source_data/   tables that the scripts read (in the repository)
LARGE       large_data/    large inputs that are not in the repository (see source_data/LARGE_FILES.md);
                           override with the environment variable DEVO_PAPER_LARGE
OUT         panels/        where the scripts write; override with DEVO_PAPER_OUT

Used only by the scripts under pipeline/ (data preparation, training, inference, scoring):
DATA        data/          downloaded public data sets; override with DEVO_PAPER_DATA
WORK        work/          intermediate files, checkpoints and predictions; override with DEVO_PAPER_WORK
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "source_data"
LARGE = Path(os.environ.get("DEVO_PAPER_LARGE", REPO / "large_data"))
OUT = Path(os.environ.get("DEVO_PAPER_OUT", REPO / "panels"))
DATA = Path(os.environ.get("DEVO_PAPER_DATA", REPO / "data"))
WORK = Path(os.environ.get("DEVO_PAPER_WORK", REPO / "work"))


def out(group, name):
    """Path of an output file, panels/<group>/<name>; the folder is created."""
    p = OUT / group / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
