"""Steps 2 and 4 of methods/5_02_aging_training_rollout_pairing_rule.md and step 1 of
methods/5_03_aging_change_accuracy_single_genes.md: age genes (ranked on the training mice) and scores of the rollouts on them.

Ranking: per group (cell type x subregion, at least 20 cells in a section, at least 5 training sections per batch) and gene, the
Spearman rho between section age and the group mean, computed within each batch over its training sections and averaged over the
two batches. The global ranking is the median |rho| over groups; the top 50 genes are the age genes of Figure 5.
With DEVO_AG_RANK_ONLY=1 the script writes the ranking and stops (step 2 of methods/5_02_*.md; step 3 of methods/5_02_*.md needs the ranking for its dump).
Scores (step 4 of methods/5_02_*.md and step 1 of methods/5_03_*.md): for every arm in DEVO_AG_ARMS, rollout, target and group of niche_means.pkl, the Pearson r over genes
between mean(pred) - mean(start) and mean(real target section) - mean(start), for all genes, the global top 50 and the top 50 of
the group ('sec|...'), and the same against the chained real cells ('chain|...'). Linear-regression rows are taken from the first arm.

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy, meta.json, meta.parquet}; <IN>/<arm>/niche_means.pkl (step 3 of methods/5_02_*.md)
Output  <IN>/age_gene_ranking.csv, <IN>/aging_gene_groups.csv, <IN>/aging_gene_summary.csv   (IN = results/aging_rollout_h5ct)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import json, pickle
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon

R = os.environ.get('DEVO_AG_DATA_ROOT', f'{WORK}/datasets/aging_h5ct_fwd'); IN = os.environ.get('DEVO_AG_IN', 'results/aging_rollout_h5ct')
K = int(os.environ.get('DEVO_AG_K', '50')); MIN_CELLS = 20
ARMS = os.environ.get('DEVO_AG_ARMS', 'aug,noaug,nosp,nosp_rand').split(',')
SUF = os.environ.get('DEVO_AG_SUFFIX', '')                          # output name suffix, so other arm sets don't overwrite
META = json.load(open(f'{R}/meta.json')); NICHES = META['celltypes']; HELD = set(META['heldout_sections'])
secs = pd.DataFrame(META['sections']).T
X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet')
mouse = M.mouse_id.astype(str).values; niche = M.niche.astype(str).values

# ── gene selection on training sections ─────────────────────────────────────
train = [s for s in secs.index if s not in HELD]
means = {}
for s in train:
    idx = np.where(mouse == s)[0]; nn = niche[idx]
    for g in np.unique(nn):
        if (nn == g).sum() >= MIN_CELLS: means[(s, g)] = np.asarray(X[idx[nn == g]]).mean(0)
RHO = {}
for g in NICHES:
    rb = []
    for b in ('A', 'B'):
        ss = [s for s in train if secs.batch[s] == b and (s, g) in means]
        if len(ss) < 5: continue
        Y = np.stack([means[(s, g)] for s in ss]); age = secs.age[ss].astype(float).values
        r = np.array([spearmanr(age, Y[:, j])[0] if Y[:, j].std() > 0 else 0. for j in range(Y.shape[1])])
        rb.append(np.nan_to_num(r))
    if len(rb) == 2: RHO[g] = (rb[0] + rb[1]) / 2
glob = np.argsort(-np.median(np.abs(np.stack(list(RHO.values()))), 0))[:K]
SETS = {'all genes': None, f'global top-{K}': lambda g: glob, f'niche top-{K}': lambda g: np.argsort(-np.abs(RHO[g]))[:K]}
genes = np.array(META['genes'])
print(f"{len(RHO)} niches with an age ranking; global top-{K}: {', '.join(genes[glob[:25]])} ...")
print(f"median |rho| of the global set {np.median(np.abs(np.stack(list(RHO.values()))), 0)[glob].mean():.2f} "
      f"vs all genes {np.median(np.abs(np.stack(list(RHO.values()))), 0).mean():.2f}")
pd.DataFrame({'gene': genes, 'median_abs_rho': np.median(np.abs(np.stack(list(RHO.values()))), 0)}).sort_values(
    'median_abs_rho', ascending=False).to_csv(f'{IN}/age_gene_ranking.csv', index=False)
if os.environ.get('DEVO_AG_RANK_ONLY') == '1': raise SystemExit(0)   # ranking only (needed by 134's map dump before any rollout exists)


def pcc(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


# ── rescoring ───────────────────────────────────────────────────────────────
rows = []
for arm in ARMS:
    for r in pickle.load(open(f'{IN}/{arm}/niche_means.pkl', 'rb')):
        if r['model'].startswith('DEVO') or (arm == ARMS[0] and r['model'].startswith('LR')):
            if r['niche'] not in RHO: continue
            d = dict(start=str(r['start']), target=str(r['target']), steps=r['steps'], model=r['model'].replace(' EMA rollout', ''), niche=r['niche'])
            for nm, f in SETS.items():
                j = slice(None) if f is None else f(r['niche'])
                d[f'sec|{nm}'] = pcc((r['pred'] - r['start_mean'])[j], (r['real'] - r['start_mean'])[j])
                d[f'chain|{nm}'] = pcc((r['pred'] - r['start_mean'])[j], (r['chain'] - r['start_mean'])[j])
            rows.append(d)
D = pd.DataFrame(rows); D.to_csv(f'{IN}/aging_gene_groups{SUF}.csv', index=False)
ORDER = [f'DEVO {a}' for a in ARMS] + ['LR rollout']
out = []
for (st, tg), g in D.groupby(['start', 'target'], sort=False):
    W = {m: g[g.model == m].set_index('niche') for m in ORDER if (g.model == m).any()}
    j = sorted(set.intersection(*[set(w.index) for w in W.values()]))
    for met in [c for c in D if '|' in c]:
        r = dict(rollout=f'{st}->{tg}', steps=g.steps.iloc[0], n=len(j), metric=met)
        for m, w in W.items(): r[m] = w.loc[j, met].mean()
        for m in ('DEVO nosp', 'DEVO nosp_rand'):
            if m in W: r[f'p {m.split()[1]} vs LR'] = wilcoxon(W[m].loc[j, met], W['LR rollout'].loc[j, met]).pvalue
        for a_, b_ in (('DEVO nosp_rand', 'DEVO nosp'), ('DEVO aug', 'DEVO nosp')):
            if a_ in W and b_ in W: r[f'p {a_.split()[1]} vs {b_.split()[1]}'] = wilcoxon(W[a_].loc[j, met], W[b_].loc[j, met]).pvalue
        out.append(r)
O = pd.DataFrame(out); O.to_csv(f'{IN}/aging_gene_summary{SUF}.csv', index=False)
pd.set_option('display.width', 250)
for met, o in O.groupby('metric', sort=False):
    print(f'\n== {met}'); print(o.drop(columns='metric').round(3).to_string(index=False))
