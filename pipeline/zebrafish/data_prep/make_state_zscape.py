"""Step 3 of methods/4b_02_zebrafish_training_and_predictions.md. STATE training data for one zebrafish training (H1S1, H2S1, H2strictS1, H1S2, H3S3, H4S3, H4S2). The construction
follows the one used for STATE on the embryo data (target-only label -> [u_tgt]; source-conditioned label ->
[u_tgt, u_src, u_tgt-u_src]; control = zeros; features of held-out labels written at build time), with the ESM-2 token of
the knockout prepended (ko_tokens_2560.npz, mean of two genes for double knockouts; control token = 0).
  S1 trainings  basal = controls of the same stage; cell_type = 'hpf<h>', batch = hash plate, basal_mapping_strategy=batch
                (plate-matched controls = the S1 definition); label 'ko_<ko>@<h>', feature [token | u_h] (2,561-d)
  H1S2, H4S2    basal = control@18 only (cell_type 'src18'); every training condition at t > 18 (knockouts and controls)
                is a label '<cond>|from18', feature [token | u_t, u_18, u_t-u_18] (2,563-d);
                basal_mapping_strategy=random (most target plates have no 18 hpf controls)
  H3S3, H4S3    basal = each training condition at s (cell_type '<cond>@<s>'); labels '<ko>@<t>|from<s>' for every training
                t > s of the same condition, feature [token | u_t, u_s, u_t-u_s]; random mapping within cell_type
Cells capped at 8,000 per (label, context) and per basal context (seed 0). obsm X_hvg = the 1,925-gene lognorm.

Inputs:  $DEVO_PAPER_WORK/zebrafish/data/zscape_1925_lognorm.h5ad, $DEVO_PAPER_WORK/zebrafish/splits/v3/<H>.json, $DEVO_PAPER_WORK/zebrafish/splits/v3/tests.csv,
         $DEVO_PAPER_WORK/zebrafish/data/tables/stage_U_label_v2_alltime_zscape.tsv (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md), $DEVO_PAPER_WORK/zebrafish/data/tables/ko_tokens_2560.npz (step 5 of methods/4b_01_zebrafish_atlas_and_designs.md)
Outputs: $DEVO_PAPER_WORK/zebrafish/state/<training>/data/{dev.h5ad, pert_features.pt, config.toml}, $DEVO_PAPER_WORK/zebrafish/state/<training>/labels_infer.csv
         (every test label + its basal context), $DEVO_PAPER_WORK/zebrafish/state/<training>/strategy.txt
Usage: python pipeline/zebrafish/data_prep/make_state_zscape.py <training>        (needs torch; resources used: 8 CPU, 64 GB)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # pipeline/zebrafish: zscape_common
from common.paths import DATA, WORK, SRC
import zscape_common as ZC
B = ZC.B
import sys, os, json, numpy as np, pandas as pd, anndata as ad, torch
TRN = sys.argv[1]; H = {'H1S1': 'H1', 'H2S1': 'H2', 'H2strictS1': 'H2strict', 'H1S2': 'H1', 'H3S3': 'H3', 'H4S3': 'H4', 'H4S2': 'H4'}[TRN]
LAY = {'H4S3': 'H3S3', 'H4S2': 'H1S2'}.get(TRN, TRN)   # H4 uses the H3S3 / H1S2 source layouts
OUT = f'{B}/state/{TRN}/data'; os.makedirs(OUT, exist_ok=True); CAP = 8000; rng = np.random.default_rng(0)
train = json.load(open(f'{B}/splits/v3/{H}.json'))['train']; T = pd.read_csv(f'{B}/splits/v3/tests.csv')
u = pd.read_csv(f'{B}/data/tables/stage_U_label_v2_alltime_zscape.tsv', sep='\t', index_col=0).iloc[:, 0]
U = lambda h: float(u[f'zebrafish_hours postfertilization {h}'])
tok = dict(np.load(f'{B}/data/tables/ko_tokens_2560.npz')); TOK = lambda k: np.zeros(2560) if k == 'control' else tok[k]
a = ZC.adata(); X = a.X; plate = np.array([e.split('_')[2] for e in a.obs['Oligo'].astype(str).values])
conds = [(c.split('@')[0], int(c.split('@')[1])) for c in train]
Xs, P, CT, BT, feat = [], [], [], [], {}
def add(cond, label, ctx, cap=CAP):
    ix = ZC.rows_of(cond); ix = np.sort(rng.choice(ix, min(cap, len(ix)), replace=False))
    Xs.append(np.asarray(X[ix].toarray(), np.float32)); P.extend([label] * len(ix)); CT.extend([ctx] * len(ix)); BT.extend(plate[ix])
infer = []
if TRN.endswith('S1'):
    W = 2561; feat['control'] = np.zeros(W)
    for k, h in conds:
        if k == 'control': add(f'control@{h}', 'control', f'hpf{h}')
        else: add(f'{k}@{h}', f'ko_{k}@{h}', f'hpf{h}'); feat[f'ko_{k}@{h}'] = np.r_[TOK(k), U(h)]
    for r in T[T.holdout == H].itertuples():
        if r.source_kind == 'S1':
            feat[f'ko_{r.target}'] = np.r_[TOK(r.ko), U(r.hpf)]; infer.append((r.test, r.target, r.source, f'ko_{r.target}', f'hpf{r.hpf}'))
    strategy = 'batch'
elif LAY == 'H1S2':
    W = 2563; feat['control'] = np.zeros(W); add('control@18', 'control', 'src18', cap=4 * CAP)
    lab = lambda k, t: f'{k}@{t}|from18'
    for k, t in conds:
        if t > 18: add(f'{k}@{t}', lab(k, t), 'src18'); feat[lab(k, t)] = np.r_[TOK(k), U(t), U(18), U(t) - U(18)]
    for r in T[(T.holdout == H) & (T.source_kind == 'S2')].itertuples():
        feat[lab(r.ko, r.hpf)] = np.r_[TOK(r.ko), U(r.hpf), U(18), U(r.hpf) - U(18)]; infer.append((r.test, r.target, r.source, lab(r.ko, r.hpf), 'src18'))
    strategy = 'random'
else:  # H3S3
    W = 2563; feat['control'] = np.zeros(W)
    lab = lambda k, t, s: f'{k}@{t}|from{s}'
    for k, s in conds:
        later = sorted(t for kk, t in conds if kk == k and t > s)
        if not later: continue
        add(f'{k}@{s}', 'control', f'{k}@{s}')
        for t in later: add(f'{k}@{t}', lab(k, t, s), f'{k}@{s}'); feat[lab(k, t, s)] = np.r_[TOK(k), U(t), U(s), U(t) - U(s)]
    for r in T[(T.holdout == H) & (T.source_kind == 'S3')].itertuples():
        s = int(r.source_hpf); feat[lab(r.ko, r.hpf, s)] = np.r_[TOK(r.ko), U(r.hpf), U(s), U(r.hpf) - U(s)]
        infer.append((r.test, r.target, r.source, lab(r.ko, r.hpf, s), f'{r.ko}@{s}'))
    strategy = 'random'
Xa = np.vstack(Xs); obs = pd.DataFrame({'perturbation': pd.Categorical(P), 'cell_type': pd.Categorical(CT), 'batch': pd.Categorical(BT)})
A = ad.AnnData(X=Xa, obs=obs); A.obsm['X_hvg'] = Xa
A.obs.index = pd.Index([str(i) for i in range(A.n_obs)]).astype(object); A.var.index = pd.Index([str(g) for g in a.var_names]).astype(object)
A.write(f'{OUT}/dev.h5ad')
miss = set(A.obs.perturbation) - set(feat); assert not miss, miss
assert all(len(v) == W for v in feat.values())
torch.save({str(k): torch.tensor(np.asarray(v, np.float32)) for k, v in feat.items()}, f'{OUT}/pert_features.pt')
open(f'{OUT}/config.toml', 'w').write(f'[datasets]\ndev = "{OUT}"\n\n[training]\ndev = "train"\n\n[zeroshot]\n\n[fewshot]\n')
pd.DataFrame(infer, columns=['test', 'target', 'source', 'label', 'context']).to_csv(f'{B}/state/{TRN}/labels_infer.csv', index=False)
open(f'{B}/state/{TRN}/strategy.txt', 'w').write(strategy + '\n')
print('STATE_BUILD_DONE', TRN, A.shape, 'labels', len(feat), 'width', W, 'strategy', strategy, 'infer', len(infer))
