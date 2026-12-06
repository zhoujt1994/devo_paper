"""Step 2 of methods/4b_03_zebrafish_heldout_combinations.md. Score one test: all its manifests (baselines/manifests_v3/<test>.txt and models/manifests/<test>__*.txt).

Part 1: the common scorer of the embryo benchmark with the zebrafish additions, `analyze_comprehensive_zscape.py --species
zscape` (in this folder), one call per (target, source) pair with every prediction of that pair. Generated expression is
not floored at zero and not re-normalized; CTMAP_FORCE=1 (stored labels are never reused). Cell types: --pca_cache_dir
embedding/ct_lr_cache (the files carry 'lr' -> multinomial logistic regression on the control PCs, step 1 of methods/4b_03_zebrafish_heldout_combinations.md).
Part 2: further metrics per prediction: edist_ctrlpca (energy distance to <= 2,500 measured target cells in the control PCA,
significant PCs; squared Euclidean), cf_ct_acc and ct_lfc_r (1-NN from 300,000 training cells of the held-out set),
r_perp against the plate-matched control@hpf (genes = pseudobulk of that control >= 0.1).

Inputs:  $DEVO_PAPER_WORK/zebrafish/predictions_v3/ (steps 6 to 9 of methods/4b_02_zebrafish_training_and_predictions.md), manifests, $DEVO_PAPER_WORK/zebrafish/embedding/{ctrl_pca.joblib, X_ctrlpca.npy, ct_lr_cache/},
         $DEVO_PAPER_WORK/zebrafish/splits/v3/, $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad
Outputs: $DEVO_PAPER_WORK/zebrafish/scores_v3/ac/<test>.csv, $DEVO_PAPER_WORK/zebrafish/scores_v3/extra/<test>.csv
Usage: python pipeline/zebrafish/scoring/score_v3.py <test>      (resources used: 4 CPU, 20 GB, 10 to 37 min per test)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import sys, os, glob, json, subprocess, tempfile, numpy as np, pandas as pd, joblib
from pynndescent import NNDescent
from scipy.stats import pearsonr
AC = str(Path(__file__).resolve().parent / 'analyze_comprehensive_zscape.py')
test = sys.argv[1]
M = []
for f in [f'{B}/baselines/manifests_v3/{test}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{test}__*.txt')):
    if os.path.exists(f):
        M += [l.strip().split('|') for l in open(f) if l.strip()]
M = pd.DataFrame(M, columns=['tag', 'target', 'source']).drop_duplicates()
env = dict(os.environ, DEVO_NO_CLIP_GEN='1', DEVO_NO_COUNT_DETECT='1', CTMAP_FORCE='1')   # predictions are lognorm; CTMAP_FORCE: cached cell-type labels are never reused
env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')   # the scorer imports zscape_common
env.pop('DEVO_ZSCORE_STATS', None); env.pop('DEVO_LEGACY_FC_RATIO', None)
os.makedirs(f'{B}/scores_v3/ac', exist_ok=True); os.makedirs(f'{B}/scores_v3/extra', exist_ok=True)
parts = []
for (tgt, src), g in M.groupby(['target', 'source']):
    out = tempfile.NamedTemporaryFile(suffix='.csv', delete=False, dir=f'{B}/scores_v3/ac').name
    ms = sorted(g.tag)
    subprocess.run([sys.executable, AC, '--predictions_dir', f'{B}/predictions_v3', '--models', ','.join(ms),
                    '--species', 'zscape', '--pair', f'{tgt}:{src}', '--cond_mode', 'unknown',
                    '--pca_cache_dir', f'{B}/embedding/ct_lr_cache', '--out_csv', out], check=True, cwd=os.path.dirname(AC), env=env)
    d = pd.read_csv(out); os.unlink(out)
    assert set(d.model) == set(ms), (tgt, src, set(ms) - set(d.model))
    d['test'] = test; parts.append(d)
pd.concat(parts, ignore_index=True).to_csv(f'{B}/scores_v3/ac/{test}.csv', index=False)
# ---- extra metrics
m = joblib.load(f'{B}/embedding/ctrl_pca.joblib'); ns = m['n_sig']
a = ZC.adata(); keep = np.isin(np.asarray(a.var_names), m['genes_kept'])
proj = lambda X: m['pca'].transform(m['scaler'].transform(X[:, keep]))[:, :ns].astype(np.float64)
P_all = np.load(f'{B}/embedding/X_ctrlpca.npy', mmap_mode='r'); lab = a.obs['cell_type_broad'].astype(str).values
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
T = pd.read_csv(f'{B}/splits/v3/tests.csv'); hold = T[T.test == test].holdout.iloc[0]
train = json.load(open(f'{B}/splits/v3/{hold}.json'))['train']
rng = np.random.default_rng(0); tr = np.where(np.isin(ZC._A['cid'], train))[0]; tr = np.sort(rng.choice(tr, min(300000, len(tr)), replace=False))
idx = NNDescent(np.ascontiguousarray(P_all[tr, :ns]), n_neighbors=30, random_state=0, n_jobs=-1); idx.prepare()
def ed(x, y):
    mm = lambda u, v: float(((u**2).sum(1)[:, None] + (v**2).sum(1)[None, :] - 2 * u @ v.T).mean()); return 2 * mm(x, y) - mm(x, x) - mm(y, y)
def rperp(p, t, r):
    p = p - p.mean(); t = t - t.mean(); r = r - r.mean(); rr = r @ r; p = p - (p @ r) / rr * r; t = t - (t @ r) / rr * r
    return 0.0 if np.linalg.norm(p) < 1e-9 else float(pearsonr(p, t)[0])
cache, rows = {}, []
for r in M.itertuples():
    base = r.target.split('#')[0]; k, h = base.split('@')
    if r.target not in cache:
        ix = ZC.rows_of(r.target); sub = np.sort(rng.choice(ix, min(2500, len(ix)), replace=False))
        pl = sorted(set(plate[ZC.rows_of(base)]))
        try: cix = ZC.rows_of(f'control@{h}~' + '+'.join(pl))
        except KeyError: cix = ZC.rows_of(f'control@{h}')
        if len(cix) < 300: cix = ZC.rows_of(f'control@{h}')
        cache[r.target] = dict(pc=np.asarray(P_all[sub, :ns], np.float64), pb=np.asarray(a.X[ix].mean(0)).ravel(), lab=lab[ix],
                               cpb=np.asarray(a.X[cix].mean(0)).ravel(), clab=lab[cix])
    R = cache[r.target]; X = np.load(f'{B}/predictions_v3/pred_{r.tag}_{r.target}_unknown.npy'); pc = proj(X)
    plab = lab[tr][idx.query(np.ascontiguousarray(pc.astype(np.float32)), k=1)[0][:, 0]]
    cts = np.union1d(np.unique(R['lab']), np.unique(plab))
    pp = np.array([np.mean(plab == c) for c in cts]); pt = np.array([np.mean(R['lab'] == c) for c in cts]); pc0 = np.array([np.mean(R['clab'] == c) for c in cts])
    lp, lt = np.log2((pp + 1e-3) / (pc0 + 1e-3)), np.log2((pt + 1e-3) / (pc0 + 1e-3))
    ex = R['cpb'] >= 0.1; dp, dt = X.mean(0) - R['cpb'], R['pb'] - R['cpb']
    rows.append(dict(test=test, model=r.tag, target=r.target, source=r.source, ko=k, hpf=int(h), n_gen=len(X), edist_ctrlpca=ed(pc, R['pc']),
                     cf_ct_acc=1 - 0.5 * np.abs(pp - pt).sum(), ct_lfc_r=float(pearsonr(lp, lt)[0]) if k != 'control' and lp.std() > 0 else np.nan,
                     r_perp=rperp(dp[ex], dt[ex], R['cpb'][ex]) if k != 'control' else np.nan))
pd.DataFrame(rows).to_csv(f'{B}/scores_v3/extra/{test}.csv', index=False); print('SCORE_V3_DONE', test, len(M))
