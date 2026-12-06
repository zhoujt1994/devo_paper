"""
Utility of methods/5_00_data_and_software.md and methods/6_00_data_and_software.md: compare recomputed tables with the tables of source_data/.

For every file of source_data/<group>/, the file of the same name is searched in the table folders of the run directory
$DEVO_PAPER_WORK/<group>/ (and, for the tables that drawing scripts write, in panels/ or $DEVO_PAPER_OUT). CSV files: same shape and columns, text
columns equal, numeric columns compared by the largest absolute difference; when the rows differ only in order, the rows are sorted
by all columns first and this is reported. NPZ files: every array compared the same way. JSON files: parsed and compared.
A file that is absent from the run directory is reported as `missing` (its step was not run).

Command  python compare_tables.py {aging|lung}
Input    source_data/<group>/, $DEVO_PAPER_WORK/<group>/{tables, results}/..., panels/Figure*/
Output   printed report; $DEVO_PAPER_WORK/<group>/tables/compare_with_source_data.tsv
"""
import os, sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import WORK, SRC, OUT
import numpy as np, pandas as pd

GROUP = sys.argv[1]
DIRS = {'aging': ['tables/aging', 'tables/supp_niche', 'tables/regional', 'results/niche_ig/aging', 'results/niche_ig/aging/celltype',
                  'results/niche_ig/aging/composition'],
        'lung': ['tables/lung', 'tables/supp_general', 'tables/alpha_sweep']}[GROUP]
PANELS = {'aging': ['FigureS14'], 'lung': ['Figure6', 'FigureS17']}[GROUP]
W = WORK / GROUP
CAND = [W / d for d in DIRS] + [OUT / p for p in PANELS]


def arr_diff(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape: return f'shape {a.shape} vs {b.shape}', np.nan
    if a.dtype.kind in 'fiub' and b.dtype.kind in 'fiub':
        a, b = a.astype(float), b.astype(float)
        if not np.array_equal(np.isnan(a), np.isnan(b)): return 'NaN pattern differs', np.nan
        return 'numeric', float(np.nanmax(np.abs(a - b))) if a.size and not np.isnan(a).all() else 0.0
    return ('text equal', 0.0) if np.array_equal(a.astype(str), b.astype(str)) else ('text differs', np.nan)


def csv_diff(p, q):
    a, b = pd.read_csv(p), pd.read_csv(q)
    if a.shape != b.shape or list(a.columns) != list(b.columns): return f'shape or columns differ {a.shape} vs {b.shape}', np.nan, 0
    note = ''
    for attempt in range(2):
        worst, bad = 0.0, []
        for c in a.columns:
            kind, d = arr_diff(a[c].values, b[c].values)
            if np.isnan(d): bad.append(f'{c}: {kind}')
            else: worst = max(worst, d)
        if not bad or attempt: break
        cols = list(a.columns)                         # same rows in another order: sort both by text columns, then all columns
        key = [c for c in cols if a[c].dtype == object] + [c for c in cols if a[c].dtype != object]
        a = a.sort_values(key).reset_index(drop=True); b = b.sort_values(key).reset_index(drop=True); note = 'rows sorted; '
    n = int(sum(a[c].dtype != object for c in a.columns) * len(a))
    return (note + ('; '.join(bad) if bad else 'ok')), (np.nan if bad else worst), n


rows = []
for f in sorted(os.listdir(SRC / GROUP)):
    hit = [d / f for d in CAND if (d / f).exists()]
    if not hit: rows.append(dict(table=f, status='missing', max_abs_diff=np.nan, n_values=0, where='')); continue
    q = hit[0]; p = SRC / GROUP / f
    if f.endswith('.csv'): note, d, n = csv_diff(p, q)
    elif f.endswith('.npz'):
        za, zb = np.load(p, allow_pickle=True), np.load(q, allow_pickle=True); d, n, notes = 0.0, 0, []
        if sorted(za.files) != sorted(zb.files): note, d = 'keys differ', np.nan
        else:
            for k in za.files:
                kind, dk = arr_diff(za[k], zb[k]); n += int(np.asarray(za[k]).size)
                if np.isnan(dk): notes.append(f'{k}: {kind}'); d = np.nan
                elif not np.isnan(d): d = max(d, dk)
            note = '; '.join(notes) if notes else 'ok'
    elif f.endswith('.json'):
        same = json.load(open(p)) == json.load(open(q)); note, d, n = ('ok' if same else 'content differs'), (0.0 if same else np.nan), 0
    else: note, d, n = 'not compared', np.nan, 0
    rows.append(dict(table=f, status=note, max_abs_diff=d, n_values=n, where=str(q.relative_to(W) if W in q.parents else q.relative_to(OUT.parent))))
R = pd.DataFrame(rows); os.makedirs(W / 'tables', exist_ok=True); R.to_csv(W / 'tables' / 'compare_with_source_data.tsv', sep='\t', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 200); pd.set_option('display.max_colwidth', 90); print(R.to_string(index=False))
print(f"\n{(R.status != 'missing').sum()} of {len(R)} tables compared; {(R.status == 'missing').sum()} missing; "
      f"largest difference {R.max_abs_diff.max()}")
