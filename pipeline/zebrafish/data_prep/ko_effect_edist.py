"""
Step 3 of methods/4b_01_zebrafish_atlas_and_designs.md. Effect size of every knockout x stage: energy distance between knockout cells and stage-matched control cells, as a ratio
to a control split-half null, in three spaces (control PCA with significant PCs, the depth-regressed PCA of integrate_umi.py, and the
X_aligned embedding of the atlas). These are the steps `edist` and `edist_agg` of the original quality-control script, with
the spaces and the output name that were used (QC_SPACES=ctrlPCA_sig,pca_umi,X_aligned, QC_TAG=_umi) as defaults.
Step 4 of methods/4b_01_zebrafish_atlas_and_designs.md ranks the knockouts by the mean ratio in space pca_umi.

  edist <hpf>   one stage: 5 control split-half draws by embryo (null), then every knockout against the controls,
                2,000 cells per side, rng seed 10 + hpf           -> embedding/qc/edist_<hpf>_umi.csv
  edist_agg     concatenates the five stages (71 knockout x stage rows per space) -> embedding/qc_ko_vs_ctrl_edist_umi.csv

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, embedding/{ctrl_pca.joblib, X_ctrlpca.npy} (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md), embedding/X_pca_umi.npy (step 3 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/embedding/qc/edist_<hpf>_umi.csv, $DEVO_PAPER_WORK/zebrafish/embedding/qc_ko_vs_ctrl_edist_umi.csv
Usage: for h in 18 24 36 48 72; do python pipeline/zebrafish/data_prep/ko_effect_edist.py edist $h; done
       python pipeline/zebrafish/data_prep/ko_effect_edist.py edist_agg                 (resources used: 8 CPU, 16 GB, 30 s per stage)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, time, numpy as np, pandas as pd, joblib
E = f'{B}/embedding'; Q = f'{E}/qc'
os.makedirs(Q, exist_ok=True)
SEED = 0; t0 = time.time()
step = sys.argv[1]; args = sys.argv[2:]
import anndata as ad
a = ad.read_h5ad(f'{B}/data/zscape_1925_lognorm.h5ad', backed='r'); obs = a.obs
m = joblib.load(f'{E}/ctrl_pca.joblib'); n_sig = m['n_sig']
P = np.load(f'{E}/X_ctrlpca.npy', mmap_mode='r')
def space(sn):
    if sn == 'ctrlPCA_sig': return np.asarray(P[:, :n_sig])
    if sn == 'ctrlPCA_100': return np.asarray(P)
    if sn == 'X_aligned': return np.asarray(a.obsm['X_aligned'], np.float32)
    return np.load(f'{E}/X_{sn}.npy')            # pca_umi from integrate_umi.py
SPACES = os.environ.get('QC_SPACES', 'ctrlPCA_sig,pca_umi,X_aligned').split(',')
TAG = os.environ.get('QC_TAG', '_umi')
ctrl = obs['is_control'].values.astype(bool); emb = obs['embryo'].astype(str).values
hpf = obs['hpf'].values.astype(int)
ko = obs['ko'].astype(str).values; cidx = np.where(ctrl)[0]
if step == 'edist':
    h = int(args[0]); rng = np.random.default_rng(10 + h)
    def ed(x, y):
        mm = lambda u, v: float(((u**2).sum(1)[:, None] + (v**2).sum(1)[None, :] - 2 * u @ v.T).mean())
        return 2 * mm(x, y) - mm(x, x) - mm(y, y)
    draw = lambda ix, n=2000: rng.choice(ix, min(n, len(ix)), replace=False)
    Xs = {sn: space(sn) for sn in SPACES}
    ci = np.where(ctrl & (hpf == h))[0]; ce = np.unique(emb[ci]); nulls = {sn: [] for sn in SPACES}
    for rep in range(5):
        ha = rng.permutation(ce)[:len(ce) // 2]; ia = draw(ci[np.isin(emb[ci], ha)]); ib = draw(ci[~np.isin(emb[ci], ha)])
        for sn, X in Xs.items(): nulls[sn].append(ed(X[ia].astype(np.float64), X[ib].astype(np.float64)))
    rows = []
    for k in sorted(set(ko[(hpf == h) & ~ctrl])):
        ki = np.where((ko == k) & (hpf == h))[0]; ia = draw(ki); ib = draw(ci)
        for sn, X in Xs.items():
            e = ed(X[ia].astype(np.float64), X[ib].astype(np.float64)); nm = float(np.mean(nulls[sn]))
            rows.append(dict(hpf=h, ko=k, space=sn, edist=e, null_ctrl_splithalf=nm, null_max=float(np.max(nulls[sn])), ratio=e / nm, n_ko_cells=len(ki)))
    pd.DataFrame(rows).to_csv(f'{Q}/edist_{h}{TAG}.csv', index=False)
elif step == 'edist_agg':
    D = pd.concat([pd.read_csv(f'{Q}/edist_{h}{TAG}.csv') for h in (18, 24, 36, 48, 72)]); assert len(D) == 71 * len(SPACES)
    D.to_csv(f'{E}/qc_ko_vs_ctrl_edist{TAG}.csv', index=False)
    print(D.pivot_table(index=['ko', 'hpf'], columns='space', values='ratio').round(1).to_string())
    print('spearman of edist across spaces:\n', D.pivot_table(index=['ko', 'hpf'], columns='space', values='edist').corr(method='spearman').round(3).to_string())
else:
    sys.exit(f'unknown step {step}')
print(f'STEP_DONE {step} {"_".join(args)} {time.time()-t0:.0f}s', flush=True)
