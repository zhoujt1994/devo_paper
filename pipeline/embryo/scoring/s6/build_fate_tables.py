"""Tables of Figure S6 from the fate attribution runs (step 3 of methods/2_16_fate_attribution.md). CPU only.

1. fate_<branch>_genes_s<seed>.csv: the gene table of fate_ig.py with the mouse symbol added as second column.
2. fate_literature_check.csv: for known regulators of each branch, the direction from the literature (+1 = fate A), the real
   priming (Spearman correlation of source expression with the fraction of descendants of fate A), the signed IG of Devo
   scaled by the largest IG importance of the branch, the rank of the IG importance among the 1,925 genes, whether the gene
   is a readout gene, and the call: `weak` if |scaled IG| < 0.05, `agree` if its sign equals the literature direction,
   else `opposite`. IG and priming are means of the three seeds.
3. raw_ps7.25/: copies of ig_s<seed>.npz and perturb_s<seed>.csv of branch ps7.25.

The table function is the one of the original figure script; the figure itself is drawn by
code/embryo/plot_figS6_fate_attribution.py. The mouse symbol column is added here.

Inputs  (S6 = eval_paths.SCORES/s6)
  S6/fate/<branch>/genes_s{42,1,2}.csv, S6/fate/ps7.25/{ig,perturb}_s{42,1,2}.*   (steps 1 and 2 of methods/2_16_fate_attribution.md)
  pipeline/embryo/configs_eval/panel_human_mouse.tsv
Outputs
  S6/tables/fate_<branch>_genes_s<seed>.csv, S6/tables/fate_literature_check.csv, S6/tables/raw_ps7.25/
  -> source_data/embryo/fate_attribution/

    python build_fate_tables.py
"""
import io
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402
from mouse_names import mm  # noqa: E402

S6 = P.SCORES / 's6'
R = os.environ.get('S6_FATE_DIR', str(S6 / 'fate'))          # results of fate_ig.py and fate_perturb.py
OUT = os.environ.get('S6_TABLE_DIR', str(S6 / 'tables'))
SEEDS = ['42', '1', '2']

# branch: (title, fate A, fate B, [(gene, literature direction +1 = fate A, short evidence)])
LIT = {
 'ps7.25': ('E7.25 primitive streak', 'NE', 'mesoderm', [
    ('SOX2', +1, 'Takemoto 2011'), ('POU3F1', +1, 'Zhu 2014'), ('SP5', -1, 'Dunty 2014'), ('SNAI1', -1, 'Carver 2001'),
    ('LEF1', -1, 'Galceran 1999'), ('NKD1', -1, 'Wnt target; Liu 1999'), ('ID1', -1, 'BMP4 target; Winnier 1995'), ('MSX1', -1, 'BMP4 target; Winnier 1995')]),
 'cle8.0': ('E8.0 caudal lateral epiblast', 'NMP', 'spinal cord', [
    ('SP5', +1, 'Dunty 2014'), ('LEF1', +1, 'Wnt effector; Galceran 1999'), ('NKD1', +1, 'Wnt target'), ('WNT5A', +1, 'Yamaguchi 1999'),
    ('CDX1', +1, 'Young 2009'), ('SOX2', -1, 'Takemoto 2011'), ('PAX6', -1, 'Briscoe 2000'), ('IRX3', -1, 'Briscoe 2000')]),
 'nc8.55': ('E8.55 neural crest', 'PNS glia', 'osteoblast', [
    ('NGFR', +1, 'Schwann precursor; Jessen 2005'), ('MPZ', +1, 'Schwann; Jessen 2005'), ('PRRX1', -1, 'NC mesenchyme'), ('TWIST1', -1, 'Soo 2002'),
    ('CDH11', -1, 'osteoblast cadherin'), ('PDGFRA', -1, 'Tallquist 2003'), ('RUNX2', -1, 'Komori 1997')]),
 'splM8.0': ('E8.0 splanchnic mesoderm', 'SHF', 'FHF', [
    ('ISL1', +1, 'Cai 2003'), ('OSR1', +1, 'posterior SHF'), ('MYL4', -1, 'FHF differentiates first'), ('TNNI1', -1, 'FHF differentiates first'),
    ('ACTC1', -1, 'FHF differentiates first')])}
WEAK = .05


def table(t):
    D = sum(pd.read_csv(f'{R}/{t}/genes_s{s}.csv').set_index('gene')[['IG_signed', 'IG_imp', 'priming_rho']] for s in ['42', '1', '2']) / 3
    D['ro'] = pd.read_csv(f'{R}/{t}/genes_s42.csv').set_index('gene').in_readout; mx = D.IG_imp.max()
    rows = []
    for g, d, ev in LIT[t][3]:
        ig = D.loc[g, 'IG_signed'] / mx
        call = 'weak' if abs(ig) < WEAK else ('agree' if np.sign(ig) == d else 'opposite')
        rows.append(dict(gene=g, lit=d, prim=D.loc[g, 'priming_rho'], ig=ig, rank=int(D.IG_imp.rank(ascending=False)[g]), ro=bool(D.loc[g, 'ro']), call=call, ev=ev))
    return pd.DataFrame(rows)


def with_mouse(df):
    """Add the mouse symbol as the column after `gene`."""
    df = df.copy()
    df.insert(1, 'mouse', [mm(g) for g in df.gene])
    return df


if __name__ == '__main__':
    os.makedirs(f'{OUT}/raw_ps7.25', exist_ok=True)
    for t in LIT:
        for s in SEEDS:
            with_mouse(pd.read_csv(f'{R}/{t}/genes_s{s}.csv')).to_csv(f'{OUT}/fate_{t}_genes_s{s}.csv', index=False)
    # The original table was written without the mouse symbol and the symbol was added to the written file, so the numbers of
    # the stored file passed through one csv write and read (pandas default parser). The same two steps are done here.
    _buf = io.StringIO(); pd.concat([table(t).assign(branch=t) for t in LIT]).to_csv(_buf, index=False); _buf.seek(0)
    L = with_mouse(pd.read_csv(_buf))
    L.to_csv(f'{OUT}/fate_literature_check.csv', index=False)
    for s in SEEDS:
        for f in (f'ig_s{s}.npz', f'perturb_s{s}.csv'):
            shutil.copyfile(f'{R}/ps7.25/{f}', f'{OUT}/raw_ps7.25/{f}')
    print(L[['branch', 'gene', 'lit', 'prim', 'ig', 'rank', 'call']].round(2).to_string())
    print(f'wrote {OUT}: {len(LIT) * len(SEEDS)} gene tables, fate_literature_check.csv ({len(L)} rows), raw_ps7.25/')
