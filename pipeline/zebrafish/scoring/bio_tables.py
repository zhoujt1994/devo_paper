"""
Step 3 of methods/4b_05_zebrafish_tissue_defects.md. Cell-level tables of Figure 4G, 4H, 4I and Figure S12A and S12F, for test 7_H4xS2 (later stages predicted from 18-hpf
controls). These are the table-building parts of the functions panel_f, panel_g and panel_h of the original panel script;
the drawing parts are in code/zebrafish/plot_knockout_biology.py.

f  cell-type abundance. Cell types of generated cells are assigned by the rule of the common scorer, as step 2 of methods/4b_03_zebrafish_heldout_combinations.md calls it:
   analyze_comprehensive_zscape.knn_ct_assign_cached with embedding/ct_lr_cache/zscape_<target>.joblib (multinomial logistic regression
   on the control PCs, fitted on the cells of the measured target; DEVO_NO_COUNT_DETECT=1, no clipping). Measured and control
   proportions use the atlas labels (cell_type_broad). Control = plate-matched control@h. log2 fold change with pseudocount
   0.001; a cell type is kept if its proportion exceeds 0.005 in the measured or in the control cells. 'ctrl_tgtstage'
   (plate-matched control cells of the target stage, passed through the same classifier) is the no-effect reference;
   'single_embryo' is each measured embryo against all embryos.
g  depletion per control cell: for every plate-matched control cell at 36 hpf (at most 8,000), k=50 neighbours (pynndescent) in
   the control PCA among control + knockout cells; score = log2 odds of knockout among the neighbours, minus the log2 odds
   expected from the set sizes. Measured = at most 7,500 measured knockout cells; predicted = generated cells (all seeds).
   Negative = depleted in the knockout. Embedding = ALLCools art_of_tsne of the control cells.
h  time course. Generated cells: predictions_tc/ (step 1 of methods/4b_05_zebrafish_tissue_defects.md; Devo lat_sc, held-out set H4, 3 seeds). No measured cells exist at
   20 to 33 hpf, so the per-target classifier of f cannot be used; cell types are assigned by the rule of step 2 of methods/4b_05_zebrafish_tissue_defects.md (1-NN in the
   control PCA against <= 300,000 cells of the training conditions of H4, rng seed 0). Measured fractions use the atlas labels;
   'measured_1nn' passes <= 5,000 measured cells through the same 1-NN rule, as a check of the assignment.


Inputs:  $DEVO_PAPER_WORK/zebrafish/predictions_v3/ and manifests (steps 6 to 9 of methods/4b_02_zebrafish_training_and_predictions.md), predictions_tc/ (step 1 of methods/4b_05_zebrafish_tissue_defects.md),
         embedding/{ctrl_pca.joblib, X_ctrlpca.npy, ct_lr_cache/} (step 2 of methods/4b_01_zebrafish_atlas_and_designs.md and step 1 of methods/4b_03_zebrafish_heldout_combinations.md), splits/v3/H4.json, data/zscape_1925_lognorm.h5ad
Outputs ($DEVO_PAPER_WORK/zebrafish/figure_tables/, stored under the same names in source_data/zebrafish/):
         f: fig5_e_abundance.csv, fig5_e_abundance_r.csv   g: fig5_f_depletion.csv, fig5_f_depletion_r.csv, fig5_f_depletion_ct.csv
         h: fig5_g_timecourse.csv
Usage: python pipeline/zebrafish/scoring/bio_tables.py f g h         (resources used: 8 CPU, 32 GB, 3 min)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import os, re, glob, numpy as np, pandas as pd, joblib
os.environ['DEVO_NO_COUNT_DETECT'] = '1'; os.environ['DEVO_NO_CLIP_GEN'] = '1'
O = f'{B}/figure_tables'; os.makedirs(O, exist_ok=True)
from scipy.stats import pearsonr
from pynndescent import NNDescent
TEST = '7_H4xS2'; EX = ['tbx16+msgn1@36', 'cdx4+cdx1a@36']
def fam_of(tag):
    m = tag.split('_', 3)[3] if tag.startswith('z') else tag
    m = re.sub(r'_s[12](?=$|_)', '', m); return re.sub(r'_d\d$', '', m)
L2 = lambda a, b: np.log2((a + 1e-3) / (b + 1e-3))
a = ZC.adata(); lab = a.obs['cell_type_broad'].astype(str).str.lower().values; germ = a.obs['germ_layer'].astype(str).values
plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values]); emb = ZC._A['emb']
M = []
for f in [f'{B}/baselines/manifests_v3/{TEST}.txt'] + sorted(glob.glob(f'{B}/models/manifests/{TEST}__*.txt')):
    M += [l.strip().split('|') for l in open(f) if l.strip()]
M = pd.DataFrame(M, columns=['tag', 'target', 'source']).drop_duplicates()
M = M[~M.target.str.contains('#') & ~M.tag.str.contains('_es') & ~M.tag.str.contains('_roll')]; M['fam'] = M.tag.map(fam_of)
FAMS = ['lat_sc', 'state', 'cellflow', 'identity', 'ctrl_tgtstage']
n_tag = M[M.fam.isin(FAMS)].groupby(['target', 'fam']).size().unstack(); print(n_tag.to_string()); assert (n_tag[FAMS] == 3).all().all(), 'expected 3 seeds/draws'
load = lambda tag, tgt: np.load(f'{B}/predictions_v3/pred_{tag}_{tgt}_unknown.npy')
def ctrl_of(tgt):
    h = tgt.split('@')[1]; return f'control@{h}~' + '+'.join(sorted(set(plate[ZC.rows_of(tgt)])))
GL = pd.DataFrame(dict(ct=lab, g=germ)).groupby('ct').g.agg(lambda s: s.value_counts().index[0])

def panel_f():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze_comprehensive_zscape as AC
    rows, rr = [], []
    for tgt in sorted(M.target.unique()):
        cache = joblib.load(f'{B}/embedding/ct_lr_cache/zscape_{tgt}.joblib'); ix = ZC.rows_of(tgt); cix = ZC.rows_of(ctrl_of(tgt))
        pm = pd.Series(lab[ix]).value_counts(normalize=True); pc = pd.Series(lab[cix]).value_counts(normalize=True)
        cts = sorted(set(pm[pm > 0.005].index) | set(pc[pc > 0.005].index)); g = lambda s: s.reindex(cts).fillna(0).values
        lm = L2(g(pm), g(pc)); P = {}
        for f in FAMS:
            ps = [g(pd.Series(AC.knn_ct_assign_cached(load(t, tgt), cache)).value_counts(normalize=True)) for t in M[(M.target == tgt) & (M.fam == f)].tag]
            P[f] = L2(np.mean(ps, 0), g(pc))
        E = {e: L2(g(pd.Series(lab[ix][emb[ix] == e]).value_counts(normalize=True)), g(pc)) for e in np.unique(emb[ix])}
        rr.append(dict(target=tgt, n_ct=len(cts), **{f: pearsonr(lm, P[f])[0] for f in FAMS}, single_embryo=np.mean([pearsonr(lm, v)[0] for v in E.values()])))
        for i, c in enumerate(cts):
            rows.append(dict(target=tgt, ct=c, germ_layer=GL.get(c, ''), measured=lm[i], **{f: P[f][i] for f in FAMS},
                             embryo_min=min(v[i] for v in E.values()), embryo_max=max(v[i] for v in E.values())))
    D = pd.DataFrame(rows); R = pd.DataFrame(rr); D.to_csv(f'{O}/fig5_e_abundance.csv', index=False); R.to_csv(f'{O}/fig5_e_abundance_r.csv', index=False)
    print(R.round(2).to_string())

def depletion(Pc, Pk, k=50):
    """score per control cell: log2 odds of knockout among k neighbours in control+knockout, minus the odds expected from set sizes."""
    Z = np.ascontiguousarray(np.vstack([Pc, Pk]).astype(np.float32)); idx = NNDescent(Z, n_neighbors=30, random_state=0, n_jobs=-1); idx.prepare()
    nb = idx.query(np.ascontiguousarray(Pc.astype(np.float32)), k=k + 1)[0][:, 1:]; nk = (nb >= len(Pc)).sum(1)
    return np.log2((nk + 0.5) / (k - nk + 0.5)) - np.log2(len(Pk) / (len(Pc) - 1))

def panel_g():
    from ALLCools.clustering.art_of_tsne import art_of_tsne
    m = joblib.load(f'{B}/embedding/ctrl_pca.joblib'); ns = m['n_sig']; keep = np.isin(np.asarray(a.var_names), m['genes_kept'])
    proj = lambda X: m['pca'].transform(m['scaler'].transform(X[:, keep]))[:, :ns].astype(np.float32)
    P_all = np.load(f'{B}/embedding/X_ctrlpca.npy', mmap_mode='r'); rng = np.random.default_rng(0); out, rr, cc = [], [], []
    for r_, tgt in enumerate(EX):
        cix = ZC.rows_of(ctrl_of(tgt)); cs = np.sort(rng.choice(cix, min(8000, len(cix)), replace=False)); Pc = np.asarray(P_all[cs, :ns], np.float32)
        sub = lambda ix: np.asarray(P_all[np.sort(rng.choice(ix, min(7500, len(ix)), replace=False)), :ns], np.float32)
        S = {'measured': depletion(Pc, sub(ZC.rows_of(tgt))), 'half_A': depletion(Pc, sub(ZC.rows_of(tgt + '#A'))), 'half_B': depletion(Pc, sub(ZC.rows_of(tgt + '#B')))}
        for f in ['lat_sc', 'state', 'cellflow', 'identity']:
            S[f] = depletion(Pc, np.vstack([proj(load(t, tgt)) for t in M[(M.target == tgt) & (M.fam == f)].tag]))
        Z = np.asarray(art_of_tsne(Pc.astype(np.float64)))
        d = pd.DataFrame(dict(target=tgt, x=Z[:, 0], y=Z[:, 1], ct=lab[cs], **S)); out.append(d)
        big = d.ct.value_counts(); big = big[big >= 30].index; C = d[d.ct.isin(big)].groupby('ct')[list(S)].mean()
        rr.append(dict(target=tgt, level='cell', n=len(d), **{f: pearsonr(d.measured, d[f])[0] for f in ['lat_sc', 'state', 'cellflow', 'identity']}, embryo_halves=pearsonr(d.half_A, d.half_B)[0]))
        rr.append(dict(target=tgt, level='cell type', n=len(C), **{f: pearsonr(C.measured, C[f])[0] for f in ['lat_sc', 'state', 'cellflow', 'identity']}, embryo_halves=pearsonr(C.half_A, C.half_B)[0]))
        cc.append(C.assign(target=tgt).reset_index())
        d['hl'] = d.ct.where(d.ct.isin(list(C.measured.sort_values().index[:4])), 'other')   # the 4 most depleted cell types (display label)
    pd.concat(out).to_csv(f'{O}/fig5_f_depletion.csv', index=False); R = pd.DataFrame(rr); R.to_csv(f'{O}/fig5_f_depletion_r.csv', index=False)
    pd.concat(cc).to_csv(f'{O}/fig5_f_depletion_ct.csv', index=False); print(R.round(2).to_string())

HCT = {'tbx16+msgn1': ['mature fast muscle', 'mature slow muscle'], 'cdx4+cdx1a': ['periderm', 'fin fold']}   # the two most depleted types at 36 hpf (table g)
GRID = [20, 22, 24, 27, 30, 33, 36]

def panel_h():
    import json
    m = joblib.load(f'{B}/embedding/ctrl_pca.joblib'); ns = m['n_sig']; keep = np.isin(np.asarray(a.var_names), m['genes_kept'])
    proj = lambda X: m['pca'].transform(m['scaler'].transform(X[:, keep]))[:, :ns].astype(np.float32)
    P_all = np.load(f'{B}/embedding/X_ctrlpca.npy', mmap_mode='r')
    train = json.load(open(f'{B}/splits/v3/H4.json'))['train']; rng = np.random.default_rng(0)
    tr = np.where(np.isin(ZC._A['cid'], train))[0]; tr = np.sort(rng.choice(tr, min(300000, len(tr)), replace=False))
    idx = NNDescent(np.ascontiguousarray(P_all[tr, :ns]).astype(np.float32), n_neighbors=30, random_state=0, n_jobs=-1); idx.prepare()
    nn1 = lambda P: lab[tr][idx.query(np.ascontiguousarray(P.astype(np.float32)), k=1)[0][:, 0]]
    files = sorted(glob.glob(f'{B}/predictions_tc/tc_lat_sc_*.npy')); assert len(files) == 63, len(files)
    rows = []; rng = np.random.default_rng(1)
    for k, cts in HCT.items():
        for h in (18, 24, 36):                                   # measured: knockout, and control of the plates of the knockout at that stage
            for name, cond_ in (('knockout', f'{k}@{h}'), ('control', ctrl_of(f'{k}@{h}'))):
                ix = ZC.rows_of(cond_); sub = np.sort(rng.choice(ix, min(5000, len(ix)), replace=False)); l1 = nn1(np.asarray(P_all[sub, :ns]))
                for ct in cts:
                    rows.append(dict(ko=k, ct=ct, line=name, kind='measured', hpf=h, seed='', p=np.mean(lab[ix] == ct)))
                    rows.append(dict(ko=k, ct=ct, line=name, kind='measured_1nn', hpf=h, seed='', p=np.mean(l1 == ct)))
                    for e in np.unique(emb[ix]): rows.append(dict(ko=k, ct=ct, line=name, kind='embryo', hpf=h, seed=e, p=np.mean(lab[ix][emb[ix] == e] == ct)))
        for name, kk in (('knockout', k), ('control', 'control')):
            for h in GRID:
                for sd in ('s42', 's1', 's2'):
                    l1 = nn1(proj(np.load(f'{B}/predictions_tc/tc_lat_sc_{sd}_{kk}_t{h}.npy')))
                    for ct in cts: rows.append(dict(ko=k, ct=ct, line=name, kind='predicted', hpf=h, seed=sd, p=np.mean(l1 == ct)))
    pd.DataFrame(rows).to_csv(f'{O}/fig5_g_timecourse.csv', index=False)

if __name__ == '__main__':
    for p in (sys.argv[1:] or ['f', 'g', 'h']): globals()[f'panel_{p}']()
    print('BIO_TABLES_DONE')
