"""Step 6 of methods/6_01_lung_dataset_pairs_training_prediction.md: predictions of the LUAD spots of the held-out patients from their precursor spots.

For the 24,000 test pairs the script samples one prediction per source spot from every run in DEVO_LU_RUNS (<run>/model.pt;
torch seed 1003; sampler from configs/eval_sampler.env: Heun, 10 steps, bf16, batches of 4,096). The target cell-type label is the
null label (DEVO_LU_TGT_CT=unknown). Devo spatial receives the mean of the 6 nearest spots of the source (DEVO_FM_NBR_MEAN=1);
Devo no spatial is built with DEVO_LU_FORCE_NONSPATIAL=1. The script also fits simple references on the training pairs (constant,
means, ridge regressions) and prints scores on stage-wise differentially expressed genes; of its outputs the paper uses only
preds_dump.npz, which holds the source, the paired real target, the transition, the source cell type and every prediction
(the key `Mean_per-transition_x_ct0`, the training mean target per transition and source cell type, is read by step 8 of methods/6_02_*.md).

Settings of the paper (lung_3_infer.sh): DEVO_LU_ROOT=.../lung_moscot_npy, DEVO_LU_TESTSPLIT=test, DEVO_LU_TGT_CT=unknown,
DEVO_LATENT=ae, DEVO_LATENT_K=100, DEVO_LATENT_REC=1.0, DEVO_FM_HIDDEN=1024.
Input   $DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/ (step 4 of methods/6_01_*.md), $DEVO_PAPER_WORK/lung/<run>/model.pt (step 5 of methods/6_01_*.md),
        $DEVO_PKG/datasets/GPT_LUNG_embeddings_*.tsv
Output  $DEVO_LU_OUTDIR/{preds_dump.npz, deg15_global_per_stage.csv, deg15_per_stage_celltype.csv, deg15_percell.csv}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "lung")   # run directory of the lung chain: datasets/, results/, tables/, <run>/
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import json, time, glob, warnings
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '8')
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('DEVO_LU_GPU', '4')
sys.path.insert(0, os.path.join(os.environ['DEVO_PKG'], 'src'))   # src/ of the Devo package checkout (branch spatial_release): devo/
import numpy as np, pandas as pd, torch
from sklearn.linear_model import Ridge
warnings.filterwarnings('ignore')
from devo import sample_utils
from devo.diffusion import create_diffusion
from devo.script_util import get_default_args
from devo.model import get_models
from devo.helper import dist_util

R = os.environ.get('DEVO_LU_ROOT', f'{WORK}/datasets/lung_moscot_npy')
META = json.load(open(f'{R}/meta.json'))
G = META['gene_size']
NBR_MEAN = os.environ.get('DEVO_FM_NBR_MEAN', '0') == '1'
NBR_FILE = os.environ.get('DEVO_LU_NBR_FILE', 'nbr_idx.npy')
K = int(np.load(f'{R}/{NBR_FILE}', mmap_mode='r').shape[1])   # k from the file actually used
# spatial slot width: neighbour mean -> G (Devo spatial) ; k neighbours side by side -> k*G (the reported lung no-spatial run,
# whose niche embedding is zeroed, so the width only has to match its checkpoint)
SD = G if NBR_MEAN else K * G
assert os.environ.get('DEVO_LU_FORCE_NBTOK', '0') == '0', 'neighbour-token models were removed; unset DEVO_LU_FORCE_NBTOK'
TESTSPLIT = os.environ.get('DEVO_LU_TESTSPLIT', 'test')   # 'test' | 'test_rand'
ORD = META['stages']; CTS = META['celltypes']; GENES = META['genes']
RUNS = [r for r in os.environ.get('DEVO_LU_RUNS', 'lung15_spatial').split(',') if r]
DEG_D = float(os.environ.get('DEVO_LU_DEG_D', '0.25'))   # |standardised mean diff|
MIN_N = int(os.environ.get('DEVO_LU_DEG_MINN', '50'))
OUT = os.environ.get('DEVO_LU_OUTDIR', 'results/lung_visium'); os.makedirs(OUT, exist_ok=True)
t0 = time.time(); log = lambda m: print(f"[{time.time()-t0:5.0f}s] {m}", flush=True)

X = np.load(f'{R}/X.npy', mmap_mode='r')
NB = np.load(f"{R}/{os.environ.get('DEVO_LU_NBR_FILE','nbr_idx.npy')}", mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet')
_splits = {'train': 'train', 'test': TESTSPLIT}
d = {alias: {k: np.load(f'{R}/{fn}_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0', 'ct1']}
     for alias, fn in _splits.items()}
log(f"loaded: G={G} train={len(d['train']['i0']):,} test({TESTSPLIT})={len(d['test']['i0']):,} NBR_MEAN={NBR_MEAN}")

tr_spot = np.zeros(len(M), bool); tr_spot[d['train']['i0']] = True; tr_spot[d['train']['i1']] = True
si_all = M.si.values
ct_all = M.celltype.map({c: i for i, c in enumerate(CTS)}).values


def deg_between(a, b, sub=None):
    """genes moving between stage a and b: |mean_b - mean_a| / pooled sd >= DEG_D,
    computed on TRAIN spots only (never the held-out patients)."""
    ma = tr_spot & (si_all == a); mb = tr_spot & (si_all == b)
    if sub is not None: ma = ma & sub; mb = mb & sub
    if ma.sum() < MIN_N or mb.sum() < MIN_N: return np.array([], int)
    A = np.asarray(X[ma]); B = np.asarray(X[mb])
    sd = np.sqrt(0.5 * (A.var(0) + B.var(0))) + 1e-8
    return np.where(np.abs(B.mean(0) - A.mean(0)) / sd >= DEG_D)[0]


te = d['test']; i0, i1 = te['i0'], te['i1']
src = np.asarray(X[i0]); gt = np.asarray(X[i1]); dgt = gt - src
trans = np.array([f"{ORD[a]}->{ORD[b]}" for a, b in zip(te['s0'], te['s1'])])
ctv = te['ct0']   # group per-celltype metrics by SOURCE celltype (known at inference)

deg_stage = {}
for t in sorted(set(trans)):
    a, b = [ORD.index(x) for x in t.split('->')]
    deg_stage[t] = deg_between(a, b)
    log(f"  DEG {t}: {len(deg_stage[t])}/{G}")
deg_sc = {}
for t in sorted(set(trans)):
    a, b = [ORD.index(x) for x in t.split('->')]
    for ci, c in enumerate(CTS):
        g_ = deg_between(a, b, sub=(ct_all == ci))
        if len(g_) >= 5: deg_sc[(t, c)] = g_
log(f"  stage x celltype DEG sets: {len(deg_sc)}")

# ── baselines on TRAIN pairs ────────────────────────────────────────────────
tri0, tri1 = d['train']['i0'], d['train']['i1']
Xtr0 = np.asarray(X[tri0]); Xtr1 = np.asarray(X[tri1])
nb_tr = np.asarray(X[np.asarray(NB[tri0])]).mean(1)
nb_te = np.asarray(X[np.asarray(NB[i0])]).mean(1)
r1 = Ridge(alpha=10.0).fit(Xtr0, Xtr1)
r2 = Ridge(alpha=10.0).fit(np.hstack([Xtr0, nb_tr]), Xtr1)
mean_map = {}
for key in set(zip(d['train']['s1'].tolist(), d['train']['ct1'].tolist())):
    m = (d['train']['s1'] == key[0]) & (d['train']['ct1'] == key[1])
    if m.sum() >= 5: mean_map[key] = Xtr1[m].mean(0)
gm = {s: Xtr1[d['train']['s1'] == s].mean(0) for s in set(d['train']['s1'].tolist())}
FB = Xtr1.mean(0)
# Mean keyed on TARGET celltype ct1 -- this is an ORACLE when pairing crosses
# celltype (moscot does, 63% of pairs), because ct1 is the answer's celltype and
# celltype is the dominant expression axis. Under lineage-random pairing ct0==ct1
# so the two coincide.
mm = np.zeros_like(src)
for j, (a, c) in enumerate(zip(te['s1'], te['ct1'])):
    v = mean_map.get((int(a), int(c))); mm[j] = v if v is not None else gm.get(int(a), FB)
# FAIR Mean: keyed on SOURCE celltype ct0 (known at inference), target stage s1.
mean_map0 = {}
for key in set(zip(d['train']['s1'].tolist(), d['train']['ct0'].tolist())):
    m = (d['train']['s1'] == key[0]) & (d['train']['ct0'] == key[1])
    if m.sum() >= 5: mean_map0[key] = Xtr1[m].mean(0)
mm0 = np.zeros_like(src)
for j, (a, c) in enumerate(zip(te['s1'], te['ct0'])):
    v = mean_map0.get((int(a), int(c))); mm0[j] = v if v is not None else gm.get(int(a), FB)
# ── PER-TRANSITION baselines: fit a separate Mean & LR on ONLY each (s0->s1)
# transition's train pairs, matching how DEVO conditions on the transition.
# This removes the pooling advantage the LUAD-sink gave the global baselines.
tr_trans = np.array([f"{ORD[a]}->{ORD[b]}" for a, b in zip(d['train']['s0'], d['train']['s1'])])
te_trans = np.array([f"{ORD[a]}->{ORD[b]}" for a, b in zip(te['s0'], te['s1'])])
mm_pt = np.zeros_like(src); lr_pt = np.zeros_like(src)
for t in sorted(set(te_trans.tolist())):
    trm = tr_trans == t; tem = te_trans == t
    Xa, Xb = np.asarray(X[d['train']['i0'][trm]]), np.asarray(X[d['train']['i1'][trm]])
    # per-transition Mean keyed on source celltype ct0
    mp = {}
    for c in set(d['train']['ct0'][trm].tolist()):
        cm = d['train']['ct0'][trm] == c
        if cm.sum() >= 5: mp[c] = Xb[cm].mean(0)
    fb = Xb.mean(0)
    mm_pt[tem] = np.stack([mp.get(int(c), fb) for c in te['ct0'][tem]])
    # per-transition LR on this transition's pairs only
    lr_pt[tem] = Ridge(alpha=10.0).fit(Xa, Xb).predict(src[tem]).astype(np.float32)
log("per-transition baselines ready")

preds = {'Constant': src.copy(),
         'Mean (per-transition x ct0)': mm_pt,
         'LR (per-transition)': lr_pt,
         'Mean (stage x ct)': mm0,          # default: keyed on SOURCE celltype ct0
         'Mean (ct1=ORACLE)': mm,            # reference upper bound: target celltype
         'LR (source)': r1.predict(src).astype(np.float32),
         'LR (source+niche)': r2.predict(np.hstack([src, nb_te])).astype(np.float32)}
log("baselines ready")

# ── models ──────────────────────────────────────────────────────────────────
LLM = 'GPT_LUNG'; D = os.path.join(os.environ['DEVO_PKG'], 'datasets')
E = {k: pd.read_csv(f'{D}/{LLM}_embeddings_{k}.tsv', sep='\t', index_col=0)
     for k in ['stage', 'species', 'growth_factor', 'disease', 'drug']}
edim = E['stage'].shape[1]
look = lambda tab, key: (tab.loc[key].values.astype(np.float32)
                         if key in tab.index else np.zeros(edim, np.float32))
Est = np.stack([look(E['stage'], f'human_stage_{s}') for s in ORD])
Ect = np.stack([look(E['growth_factor'], f'human_growth_factor_{c}') for c in CTS])
Esp = look(E['species'], 'human_species_human')
Edi = look(E['disease'], 'human_disease_lung_adenocarcinoma')
Edr = look(E['drug'], 'human_drug_none')
n = len(i0)
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32)
_nb = np.asarray(NB[i0])                                  # (n, K) neighbour spot indices
_blk = (np.asarray(X[_nb]).mean(1) if NBR_MEAN
        else np.asarray(X[_nb]).reshape(n, -1)).astype(np.float32)   # (n, G) or (n, K*G)
assert _blk.shape[1] == SD, f"spatial block {_blk.shape[1]} != SD {SD}"
PK = dict(v=T(np.stack([src, gt], 1)),
          # DEVO_LU_NICHE=mask (niche-mask runs): [source niche, all -1]; default: [zeros, source niche]
          sp=T(np.stack([_blk, np.full((n, SD), -1.0, np.float32)] if os.environ.get('DEVO_LU_NICHE', 'src') == 'mask'
                        else [np.zeros((n, SD), np.float32), _blk], 1)),
          fr=torch.as_tensor(np.stack([np.zeros(n, np.int64), np.ones(n, np.int64)], 1)),
          su=T(np.ones((n, 2), np.float32)).unsqueeze(-1),
          st=T(np.stack([Est[te['s0']], Est[te['s1']]], 1)),
          # target-frame celltype slot (must match training, see lung_npy_dataset): DEVO_LU_TGT_CT=tgt (paired
          # target's label, the reported runs) | src (source label) | unknown (zero vector, label-dropout runs)
          gf=T(np.stack([Ect[te['ct0']], {'tgt': lambda: Ect[te['ct1']], 'src': lambda: Ect[te['ct0']],
                                          'unknown': lambda: np.zeros((n, edim), np.float32)}
                                         [os.environ.get('DEVO_LU_TGT_CT', 'tgt')]()], 1)),
          spc=T(np.stack([np.tile(Esp, (n, 1))] * 2, 1)),
          dis=T(np.stack([np.tile(Edi, (n, 1))] * 2, 1)),
          dru=T(np.stack([np.tile(Edr, (n, 1))] * 2, 1)))
dev = torch.device('cuda')
diffusion = create_diffusion(timestep_respacing="", flow_matching=True, fm_source_start=False)

for run in RUNS:
    ck = f'{run}/model.pt'
    if not os.path.exists(ck):
        log(f"{run}: no model.pt, skipping"); continue
    # Devo no spatial: DEVO_LU_FORCE_NONSPATIAL=1 (default: 'nosp' or 'nospatial' in the run name). Devo spatial needs the
    # neighbour-mean slot (DEVO_FM_NBR_MEAN=1).
    _f = os.environ.get('DEVO_LU_FORCE_NONSPATIAL')
    nosp = ('nosp' in os.path.basename(run)) if _f is None else (_f == '1')
    assert nosp or NBR_MEAN, f"{run}: Devo spatial needs DEVO_FM_NBR_MEAN=1"
    a_ = get_default_args(); a_.update({
        'batch_size': 1024, 'learn_sigma': True, 'gene_size': G, 'use_embedding': False,
        'hidden_sizes': int(os.environ.get('DEVO_FM_HIDDEN', 2048)), 'num_heads': 16, 'num_layers': 3, 'model_path': ck,
        'tahoe': False, 'llama': False, 'spatial_dim': SD, 'non_spatial': nosp})
    net = get_models(a_).to(dev)
    miss, _ = net.load_state_dict(dist_util.load_state_dict(ck), strict=False)
    assert len(miss) == 0, f"{run}: arch mismatch {miss[:4]}"
    net.eval()
    torch.manual_seed(1003); torch.cuda.manual_seed_all(1003)
    # DEVO_FM_STEPS: 1 = conditional mean (max PCC, under-dispersed);
    # higher = stochastic sample (more realistic spread, lower per-cell PCC).
    _steps = int(os.environ.get('DEVO_FM_STEPS', '1'))
    os.environ['DEVO_FM_STEPS'] = str(_steps)
    outs = []
    _bs = int(os.environ.get('DEVO_EVAL_BS', '4096'))       # sampling batch (sampler speed-up; 4096 = reported)
    for s in range(0, n, _bs):
        e = min(s + _bs, n); b = slice(s, e)
        g = sample_utils.sample_sequence(
            model=net, start_scvideo=PK['v'][b, 0, :].to(dev), start_spatial=PK['sp'][b, 0, :].to(dev),
            start_stage=PK['st'][b, 0, :].to(dev), start_stage_u=PK['su'][b, 0, :].to(dev),
            start_frame=PK['fr'][b, 0].to(dev), start_species=PK['spc'][b, 0, :].to(dev),
            start_growthfactor=PK['gf'][b, 0, :].to(dev), start_disease=PK['dis'][b, 0, :].to(dev),
            start_drug=PK['dru'][b, 0, :].to(dev),
            to_generate_frame=PK['fr'][b, 1:2].to(dev), to_generate_stage=PK['st'][b, 1:2, :].to(dev),
            to_generate_stage_u=PK['su'][b, 1:2, :].to(dev), to_generate_species=PK['spc'][b, 1:2, :].to(dev),
            to_generate_disease=PK['dis'][b, 1:2, :].to(dev), to_generate_growthfactor=PK['gf'][b, 1:2, :].to(dev),
            to_generate_drug=PK['dru'][b, 1:2, :].to(dev), to_generate_spatial=PK['sp'][b, 1:2, :].to(dev),
            diffusion=diffusion, num_steps=_steps, use_ddim=True)
        outs.append(g[:, 0, :].detach().cpu().numpy())
    preds[f'DEVO {run}'] = np.concatenate(outs, 0)
    log(f"{run} sampled (non_spatial={nosp})")
    del net; torch.cuda.empty_cache()


# ── V3-honest calibration ───────────────────────────────────────────────────
# Per-celltype z-score using the PREDICTION's own stats, rescaled to the TRAIN-GT
# per-celltype stats, then clamped to >=0 (log1p CPM is non-negative). Test ground
# truth is never touched, so this is not leakage -- it only re-scales a model's
# output distribution to match what training data says that cell type should look
# like. In the aging work this raised distributional metrics (F1) but LOWERED
# per-cell correlation (delta PCC 0.690 -> 0.582); DEG delta PCC is a correlation
# metric, so the expectation here is neutral-to-negative. Measured, not assumed.
EPS = 1e-6
_ct_mu, _ct_sd = {}, {}
for _c in range(len(CTS)):
    _m = d['train']['ct1'] == _c
    if _m.sum() >= 5:
        _ct_mu[_c] = Xtr1[_m].mean(0); _ct_sd[_c] = Xtr1[_m].std(0)
_g_mu, _g_sd = Xtr1.mean(0), Xtr1.std(0)


def calibrate_v3(pr):
    pr = pr.astype(np.float64); out = pr.copy()
    for _c in range(len(CTS)):
        m = ctv == _c
        if m.sum() < 5: continue
        a_mu = pr[m].mean(0); a_sd = pr[m].std(0)
        if _c in _ct_mu:
            out[m] = (pr[m] - a_mu) / (a_sd + EPS) * _ct_sd[_c] + _ct_mu[_c]
        else:
            out[m] = (pr[m] - a_mu) / (a_sd + EPS) * _g_sd + _g_mu
    return np.clip(out, 0.0, None).astype(np.float32)


for _nm in [k for k in list(preds) if k != 'Constant']:
    preds[f'{_nm} [cal]'] = calibrate_v3(preds[_nm])
log(f"V3 calibration applied to {len([k for k in preds if '[cal]' in k])} predictions")


def rp(A, B):
    A = A.astype(np.float64) - A.astype(np.float64).mean(1, keepdims=True)
    B = B.astype(np.float64) - B.astype(np.float64).mean(1, keepdims=True)
    nu = (A * B).sum(1); de = np.sqrt((A * A).sum(1) * (B * B).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'): return nu / de


print(f"\n=== GLOBAL PER-STAGE DEG delta PCC (|SMD|>={DEG_D}) ===", flush=True)
rows = []
for nm, p in preds.items():
    dp = p - src
    if np.allclose(dp, 0): continue
    r = {'model': nm, 'all_genes': np.nanmean(rp(dgt, dp))}
    for t, dg in deg_stage.items():
        m = trans == t
        r[t] = np.nanmean(rp(dgt[m][:, dg], dp[m][:, dg])) if len(dg) else np.nan
    rows.append(r)
GS = pd.DataFrame(rows)
print(GS.round(4).to_string(index=False), flush=True)
GS.to_csv(f'{OUT}/deg15_global_per_stage.csv', index=False)

print(f"\n=== PER-STAGE PER-CELLTYPE DEG delta PCC ({len(deg_sc)} sets) ===", flush=True)
rows = []
for nm, p in preds.items():
    dp = p - src
    if np.allclose(dp, 0): continue
    for (t, c), dg in deg_sc.items():
        m = (trans == t) & (ctv == CTS.index(c))
        if m.sum() < 30: continue
        rows.append(dict(model=nm, transition=t, celltype=c, n=int(m.sum()),
                         n_deg=len(dg),
                         deg_delta_pcc=np.nanmean(rp(dgt[m][:, dg], dp[m][:, dg]))))
SC = pd.DataFrame(rows)
SC.to_csv(f'{OUT}/deg15_per_stage_celltype.csv', index=False)
if len(SC):
    print(SC.pivot_table(index=['transition', 'celltype'], columns='model',
                         values='deg_delta_pcc').round(3).to_string(), flush=True)
    print("\n  mean over stage x celltype sets:", flush=True)
    print(SC.groupby('model').deg_delta_pcc.mean().round(4).sort_values(ascending=False).to_string(), flush=True)

# ── PER-CELL outcome (not population) ────────────────────────────────────────
# per-cell PCC(pred, gt target) across all 1500 genes, and per-cell delta PCC
# (pred-src vs gt-src). This is the cell-resolution metric, distinct from the
# pseudobulk DEG numbers above.
print(f"\n=== PER-CELL outcome ({len(src):,} test cells, all {G} genes) ===", flush=True)
rows = []
for nm, p in preds.items():
    dp = p - src
    prof = rp(p, gt)                 # per-cell profile corr, pred vs gt target
    dpcc = rp(dp, dgt) if not np.allclose(dp, 0) else np.full(len(src), np.nan)
    rows.append(dict(model=nm,
                     cell_profile_pcc=float(np.nanmean(prof)),
                     cell_profile_pcc_med=float(np.nanmedian(prof)),
                     cell_delta_pcc=float(np.nanmean(dpcc)),
                     cell_delta_pcc_med=float(np.nanmedian(dpcc))))
PC = pd.DataFrame(rows).sort_values('cell_delta_pcc', ascending=False)
PC.to_csv(f'{OUT}/deg15_percell.csv', index=False)
print(PC.round(4).to_string(index=False), flush=True)
# per-cell delta PCC broken out by transition
print("\n  cell_delta_pcc by transition:", flush=True)
rows = []
for nm, p in preds.items():
    dp = p - src
    if np.allclose(dp, 0): continue
    r = {'model': nm}
    for t in sorted(set(trans.tolist())):
        m = trans == t
        r[t] = float(np.nanmean(rp(dp[m], dgt[m])))
    rows.append(r)
print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)

# save predictions for post-hoc analysis
np.savez(f"{OUT}/preds_dump.npz", src=src, gt=gt,
         trans=trans, ctv=ctv,
         **{k.replace(" ","_").replace("(","").replace(")","").replace("=","")[:40]: v
            for k, v in preds.items() if "cal" not in k})
print(f"\n=== DONE -> {OUT}/deg15_*.csv ===", flush=True)
