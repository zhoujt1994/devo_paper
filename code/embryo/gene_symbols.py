"""Human to mouse gene symbols, for the axis labels of mouse panels.

The gene panel shared by the three species (1,925 genes) is stored with human symbols. The table
`source_data/embryo/human_to_mouse_1925.json` maps every panel gene to its mouse ortholog (from the
homology table HOM_AllOrganism.rpt of Mouse Genome Informatics). Where a human gene has several mouse
orthologs, the mouse symbol that equals the human symbol without regard to case is used, otherwise the
alphabetically first one.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.paths import SRC

_D = None


def to_mouse(x):
    """Map one human symbol or a list of them to mouse symbols. An unmapped symbol is returned unchanged."""
    global _D
    if _D is None:
        with open(SRC / "embryo" / "human_to_mouse_1925.json") as fh:
            _D = json.load(fh)["map"]
    if isinstance(x, str):
        return _D.get(x, x)
    return [to_mouse(g) for g in x]
