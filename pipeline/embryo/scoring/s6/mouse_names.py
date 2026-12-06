"""Mouse gene symbol of a panel gene (module; used by build_fate_tables.py, step 3 of methods/2_16_fate_attribution.md).

Input: pipeline/embryo/configs_eval/panel_human_mouse.tsv (two columns without header: panel symbol, mouse symbol; 1,925 rows
in the order of the gene panel). Output: the function `mm`.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

_pm = pd.read_csv(P.CONFIGS / 'panel_human_mouse.tsv', sep='\t', header=None, names=['h', 'm'])
_D = dict(zip(_pm.h.str.upper(), _pm.m))


def mm(g):
    """'SOX2' -> 'Sox2'; 'ID1, MSX1' -> 'Id1, Msx1'; a symbol that is not in the table is returned capitalised."""
    return ', '.join(_D.get(x.strip().upper(), x.strip()[:1] + x.strip()[1:].lower()) for x in str(g).split(','))
