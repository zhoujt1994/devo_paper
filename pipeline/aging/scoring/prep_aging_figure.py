"""Step 3 of methods/5_03_aging_change_accuracy_single_genes.md: tables of Figure 5B to E and G and of Figure S14A and B.

Models: Devo spatial (run aging_h5ct_latent_sp_ot50, EMA weights), Devo no spatial (aging_h5ct_latent_nosp_ot50), Linear sc
(step 2 of methods/5_03_*.md; pooled fit for section-level scores and maps, fit per cell type for scores per group) and the linear regression of step 3 of methods/5_02_*.md
(kept in the tables and tests, not drawn).
  a_rollout_dpcc.csv, b_group_dpcc.csv   change accuracy per rollout and per (rollout, group) from the scores of step 1 of methods/5_03_*.md
  ab_tests.csv                           two-sided Wilcoxon signed-rank tests of Devo spatial against each other model
  d_trajectories.csv                     real and predicted group means of the 50 age genes along the two long rollouts (start
                                         mice 7 and 57), groups with at least 20 cells in every section of the rollout
  e_traj_gene_r.csv                      per (rollout, group, age gene), Pearson r over the ages of the rollout between predicted and
                                         real group means, and against the real linear trend
  f_slope_agreement.csv                  per (rollout, group), Pearson r over age genes between predicted and real age slopes
  e_traj_group_median_r.csv, e_trend_group_median_r.csv, ef_tests.csv, e_residual_check.csv, c_maps_57.npz, meta.json

Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/; results/aging_rollout_h5ct/{age_gene_ranking.csv, aging_gene_groups.csv,
        aging_h5ct_latent_{sp,nosp}_ot50/rollout_dump.pkl} (steps 2 and 3 of methods/5_02_*.md and step 1 of methods/5_03_*.md); tables/aging/linsc_* (step 2 of methods/5_03_*.md)
Output  $DEVO_PAPER_WORK/aging/tables/aging/   -> source_data/aging/
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, json, pickle
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.chdir(WORK)
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); IN = 'results/aging_rollout_h5ct'; OUT = 'tables/aging'
os.makedirs(OUT, exist_ok=True)
META = json.load(open(f'{R}/meta.json')); GENES = META['genes']; secs = pd.DataFrame(META['sections']).T; HELD = set(META['heldout_sections'])
AGE = secs.age.astype(float).to_dict()
X = np.load(f'{R}/X.npy', mmap_mode='r'); XY = np.load(f'{R}/xy.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); mouse = M.mouse_id.astype(str).values; niche = M.niche.astype(str).values
REG = pd.read_csv(f'{R}/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)
ARM = {'DEVO spatial': 'sp_ot50', 'DEVO no-spatial': 'nosp_ot50'}
KEY = {'DEVO spatial': 'DEVO aging_h5ct_latent_sp_ot50 EMA rollout', 'DEVO no-spatial': 'DEVO aging_h5ct_latent_nosp_ot50 EMA rollout', 'LR': 'LR rollout',
       'Linear sc': 'Linear sc rollout'}
MODELS = ['LR', 'Linear sc', 'DEVO no-spatial', 'DEVO spatial']; BASES = ['Linear sc', 'LR', 'DEVO no-spatial']
LONG = {'7': ['11', '14', '19', '30', '33', '38', '42', '46'], '57': ['61', '70', '75', '80', '86', '93']}
AGEG = pd.read_csv(f'{IN}/age_gene_ranking.csv').gene.values[:50]                      # ranked on this split's training mice
MINR = 20

# ── a, b: section-level Δ-PCC (all genes, top-50 age genes), per (rollout, group) and per rollout ──
A = pd.read_csv(f'{IN}/aging_gene_groups.csv', dtype={'start': str, 'target': str})
A = A[A.model.isin({f'DEVO aging_h5ct_latent_{v}': k for k, v in ARM.items()} | {'LR rollout': 'LR'})]
A['model'] = A.model.map({**{f'DEVO aging_h5ct_latent_{v}': k for k, v in ARM.items()}, 'LR rollout': 'LR'})
A = A.rename(columns={'sec|all genes': 'all', 'sec|global top-50': 'age'})[['start', 'target', 'steps', 'model', 'niche', 'all', 'age']]
L = pd.read_csv(f'{OUT}/linsc_group_dpcc.csv', dtype={'start': str, 'target': str}).assign(model='Linear sc')     # prep_linsc_aging.py
L = L.merge(A[A.model == 'DEVO spatial'][['start', 'target', 'niche']], on=['start', 'target', 'niche'])           # the figure's groups
A = pd.concat([A, L[L.fit == 'per cell type'].drop(columns='fit')], ignore_index=True)                           # per-group scores: per-cell-type fit
A['held'] = [s in HELD or t in HELD for s, t in zip(A.start, A.target)]
A.to_csv(f'{OUT}/b_group_dpcc.csv', index=False)
roll = pd.concat([A[A.model != 'Linear sc'], L[L.fit == 'pooled'].drop(columns='fit')])                         # section-level scores: pooled fit
roll = roll.groupby(['start', 'target', 'steps', 'model'])[['all', 'age']].mean().reset_index(); roll.to_csv(f'{OUT}/a_rollout_dpcc.csv', index=False)
T = []
for lvl, D in [('rollout', roll.assign(niche='-')), ('group', A)]:
    for g in ['all', 'age']:
        W = D.pivot_table(index=['start', 'target', 'niche'], columns='model', values=g).dropna()
        for b in BASES:
            d = (W['DEVO spatial'] - W[b]).dropna()
            T.append(dict(level=lvl, genes=g, a='DEVO spatial', b=b, n=len(d), mean_a=W['DEVO spatial'].mean(), mean_b=W[b].mean(), diff=d.mean(), wins=int((d > 0).sum()), p=wilcoxon(d).pvalue))
T = pd.DataFrame(T); T.to_csv(f'{OUT}/ab_tests.csv', index=False); print(T.round(4).to_string())

# ── real group means per section (all genes) ─────────────────────────────────
real = {}
for s in secs.index:
    idx = np.where(mouse == s)[0]; nn = niche[idx]; Xs = np.asarray(X[idx])
    real[s] = {g: (Xs[nn == g].mean(0), int((nn == g).sum())) for g in np.unique(nn)}

# ── d, e, f: trajectories along the two long rollouts ───────────────────────
D = {k: pickle.load(open(f'{OUT}/linsc_rollout_dump.pkl' if k == 'Linear sc' else f'{IN}/aging_h5ct_latent_{ARM.get(k, "sp_ot50")}/rollout_dump.pkl', 'rb')) for k in MODELS}
ai = [GENES.index(g) for g in AGEG]
traj, rg, rs = [], [], []
for start, path in LONG.items():
    ages = np.array([AGE[s] for s in path])
    groups = [g for g in D['DEVO spatial']['steps'][(start, KEY['DEVO spatial'], path[0])]['niche_means']
              if all(g in real[s] and real[s][g][1] >= MINR for s in [start] + path)]
    for g in groups:
        Rl = np.stack([real[s][g][0][ai] for s in path]); r0 = real[start][g][0][ai]
        for k in MODELS:
            Pr = np.stack([D[k]['steps'][(start, KEY[k], s)]['niche_means'][g][ai] for s in path])
            fit = np.stack([np.polyval(np.polyfit(ages, Rl[:, j], 1), ages) for j in range(len(ai))], 1)   # real linear age trend
            for j, gene in enumerate(AGEG):
                traj += [dict(start=start, niche=g, gene=gene, model=k, mouse=s, age=AGE[s], held=s in HELD, pred=Pr[t, j], real=Rl[t, j], real_trend=fit[t, j], start_real=r0[j]) for t, s in enumerate(path)]
                ok = Pr[:, j].std() > 0 and Rl[:, j].std() > 0
                rg.append(dict(start=start, niche=g, gene=gene, model=k, r=np.corrcoef(Pr[:, j], Rl[:, j])[0, 1] if ok else np.nan,
                               r_trend=np.corrcoef(Pr[:, j], fit[:, j])[0, 1] if ok else np.nan))
            sp_, sr_ = np.polyfit(ages, Pr, 1)[0], np.polyfit(ages, Rl, 1)[0]                       # age slopes per gene (per month)
            rs.append(dict(start=start, niche=g, model=k, slope_r=np.corrcoef(sp_, sr_)[0, 1], slope_ratio=np.median(np.abs(sp_)) / np.median(np.abs(sr_)),
                           sign_agree=float((np.sign(sp_) == np.sign(sr_)).mean())))
        for j, gene in enumerate(AGEG):                                                             # in-sample reference: straight line through the real points
            rg.append(dict(start=start, niche=g, gene=gene, model='Real linear trend', r=np.corrcoef(fit[:, j], Rl[:, j])[0, 1] if Rl[:, j].std() > 0 else np.nan))
traj = pd.DataFrame(traj); rg = pd.DataFrame(rg); rs = pd.DataFrame(rs)
traj.to_csv(f'{OUT}/d_trajectories.csv', index=False); rg.to_csv(f'{OUT}/e_traj_gene_r.csv', index=False); rs.to_csv(f'{OUT}/f_slope_agreement.csv', index=False)
pd.set_option('display.width', 250)
print(f"trajectory groups: {rs.groupby('start').niche.nunique().to_dict()}, genes {len(AGEG)}")
print('per-gene trajectory r, median over (rollout, group, gene):', rg.groupby('model').r.median().round(3).to_dict())
print('r against the real linear trend, median:', rg.groupby('model').r_trend.median().round(3).to_dict())
print('fraction r > 0:', rg.groupby('model').r.apply(lambda v: (v > 0).mean()).round(3).to_dict())
gm = rg.groupby(['start', 'niche', 'model']).r.median().unstack()                              # one value per (rollout, group)
print('slope r, median over groups:', rs.groupby('model').slope_r.median().round(3).to_dict(), 'slope ratio', rs.groupby('model').slope_ratio.median().round(2).to_dict(),
      'sign agree', rs.groupby('model').sign_agree.median().round(2).to_dict())
sw = rs.pivot_table(index=['start', 'niche'], columns='model', values='slope_r')
T2 = []
gt_ = rg.groupby(['start', 'niche', 'model']).r_trend.median().unstack()
for name, W in [('traj_r (group median over genes)', gm), ('trend_r (group median over genes)', gt_), ('slope_r', sw)]:
    for b in BASES:
        d = (W['DEVO spatial'] - W[b]).dropna()
        T2.append(dict(metric=name, a='DEVO spatial', b=b, n=len(d), mean_a=W['DEVO spatial'].median(), mean_b=W[b].median(), diff=d.median(), wins=int((d > 0).sum()), p=wilcoxon(d).pvalue))
    for st in LONG:
        Ws = W.loc[st]
        for b in BASES:
            d = (Ws['DEVO spatial'] - Ws[b]).dropna(); T2.append(dict(metric=f'{name} | start {st}', a='DEVO spatial', b=b, n=len(d), mean_a=Ws['DEVO spatial'].median(), mean_b=Ws[b].median(), diff=d.median(), wins=int((d > 0).sum()), p=wilcoxon(d).pvalue))
T2 = pd.DataFrame(T2); T2.to_csv(f'{OUT}/ef_tests.csv', index=False); print(T2.round(4).to_string())
gm.reset_index().to_csv(f'{OUT}/e_traj_group_median_r.csv', index=False); gt_.reset_index().to_csv(f'{OUT}/e_trend_group_median_r.csv', index=False)
# memorisation check: does a prediction reproduce a section's own deviation from the real linear trend? per step, training vs held-out mice
Tm = traj[traj.model.isin(MODELS)].assign(pres=lambda d: d.pred - d.real_trend, rres=lambda d: d.real - d.real_trend)
RD = Tm.groupby(['start', 'mouse', 'age', 'held', 'model']).apply(lambda d: np.corrcoef(d.pres, d.rres)[0, 1]).rename('resid_r').reset_index()
RD.to_csv(f'{OUT}/e_residual_check.csv', index=False)
print('residual r, training vs held-out mice:'); print(Tm.groupby(['held', 'model']).apply(lambda d: np.corrcoef(d.pres, d.rres)[0, 1]).unstack().round(3))

# ── c: maps along the batch-B rollout from held-out mouse 57 ────────────────
start, path = '57', LONG['57']; MG = ['C4b', 'Gfap']; SHOW = ['61', '75', '86', '93']
dg = D['DEVO spatial']['genes']; mi = [dg.index(g) for g in MG]; mgi = [GENES.index(g) for g in MG]
sub8 = D['DEVO spatial'][start]['sub_idx']; rng = np.random.RandomState(1)
def reg(s, t):
    r = REG[(REG.src == s) & (REG.tgt == t)].iloc[0]; return np.array([[r.A00, r.A01], [r.A10, r.A11]]), np.array([r.t0, r.t1])
out = dict(genes=MG, ages=[AGE[start]] + [AGE[s] for s in SHOW], mice=[start] + SHOW, xy_start=np.asarray(XY[sub8]), start=np.asarray(X[sub8])[:, mgi])
chain, prev = [], start
for s in path:
    chain.append(reg(prev, s)); prev = s
    if s not in SHOW: continue
    tidx = np.where(mouse == s)[0]; tidx = np.sort(rng.choice(tidx, min(8000, len(tidx)), replace=False)); y = np.asarray(XY[tidx], float)
    for A_, t_ in reversed(chain): y = (y - t_) @ np.linalg.inv(A_).T                               # target frame -> start frame
    out[f'real_xy_{s}'] = y; out[f'real_{s}'] = np.asarray(X[tidx])[:, mgi]
    for k in MODELS: out[f'{k}_{s}'] = D[k]['steps'][(start, KEY[k], s)]['cells'][:, mi].astype(np.float32)
np.savez_compressed(f'{OUT}/c_maps_57.npz', **out)
json.dump(dict(held=sorted(HELD), ages=AGE, long=LONG, age_genes=list(AGEG)), open(f'{OUT}/meta.json', 'w'))
print('->', OUT)
