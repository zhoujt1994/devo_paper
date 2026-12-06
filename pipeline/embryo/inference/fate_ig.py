"""Integrated gradients of the one-step prediction of Devo with respect to the genes of the SOURCE cell, at branch points of
the mouse embryo (Figure S6; step 1 of methods/2_16_fate_attribution.md).

Question: when Devo predicts the next state of a progenitor, which genes of the progenitor move the prediction toward fate A
rather than fate B, and are these the genes that bias the fate in the real embryo?

Model: v2u_hoct_symdrop_latae200r5_s<seed>, step 30,000 (latent autoencoder with 200 dimensions, stage scalar u only, stage
tables of all stages). Prediction F(x) = decode(ODE(encode(x))) with a fixed Gaussian start per cell, IG_STEPS Euler steps,
target cell type `unknown`, so the fate is not given to the model.
Fate score s(y) = sum_g w_g y_g, with w_g = sign(SMD_g) / sd_g / |readout| over the genes with |SMD(A vs B)| >= 0.5 in the REAL
target cells (the readout genes). Baseline b = mean of all unique real source cells of the source cell type.
IG_g = (x_g - b_g) * mean over alpha of dF/dx_g.

Reference: the rows of the training zarr store are optimal-transport trajectories, so each unique source cell has an empirical
distribution of descendants; p_A = n(A) / (n(A) + n(B)). Real priming of gene g = Spearman correlation over the source cells
of (x_g, p_A).

    python fate_ig.py BRANCH SEED       BRANCH in splM8.0, cle8.0, nc8.55, ps7.25, icm3.5; SEED in 42, 1, 2
    environment: IG_N cells (default 256; the run of the paper used 600), IG_M alphas (16), IG_STEPS Euler steps (20),
                 IG_B cells per batch (16), IG_CHECK=1 compares IG_STEPS with 100 steps

Inputs
  eval_paths.CKPT/v2u_hoct_symdrop_latae200r5_s<seed>/model_step030000.pt   (checkpoint and latent basis: scoring/manifest.py)
  eval_paths.ZARR/devo_mouse_ot_alltime_data.zarr                           trajectories of all stages
  eval_paths.EMBED/{GPT_embeddings_stage_alltime.tsv, stage_U_label_v2_alltime.tsv}
  gene panel filtered_genes.npy (path of pipeline/organoid_disease/modules/disease_common.GENES)
Outputs (S6 = eval_paths.SCORES/s6)
  S6/fate/<BRANCH>/genes_s<seed>.csv     per gene: IG importance, signed IG, direction, real priming, SMD, in_readout
  S6/fate/<BRANCH>/summary_s<seed>.json  summary statistics of the run
  S6/fate/<BRANCH>/ig_s<seed>.npz        per cell: IG, predicted scores, p_A, cell index, expression, baseline, readout weights
  S6/ct_frames_<t>.npy                   cache of the cell type labels of the two frames
Needs one GPU and PYTHONPATH=$DEVO_PKG (launcher run_fate_attribution.sh).
"""
import os, sys, time, json, pickle, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'organoid_disease' / 'modules'))
import eval_paths as P
import manifest as MF
import disease_common as C     # setup_env, build_model, Cond, GENES (shared with pipeline/organoid_disease/)

BRANCHES = {   # tag: (source frame stage, target frame stage, source cell type, fate A, fate B)
    'splM8.0': ('embryonic day 8', 'embryonic day 8.25', 'splanchnic mesoderm', 'second heart field', 'first heart field'),
    'cle8.0': ('embryonic day 8', 'embryonic day 8.25', 'caudal lateral epiblast', 'neuromesodermal progenitors', 'spinal cord'),
    'nc8.55': ('embryonic day 8.55', 'embryonic day 9.5', 'neural crest', 'neural crest (pns glia)', 'osteoblast progenitors b'),
    'ps7.25': ('embryonic day 7.25', 'embryonic day 7.5', 'primitive streak and adjacent ectoderm', 'rostral neuroectoderm', 'nascent mesoderm'),
    'icm3.5': ('embryonic day 3.5', 'embryonic day 4.5', 'inner cell mass', 'epiblast', 'hypoblast'),
}
TAG, SEED = sys.argv[1], sys.argv[2]
S0, S1, SRC, FA, FB = BRANCHES[TAG]
NC = int(os.environ.get('IG_N', '256')); M = int(os.environ.get('IG_M', '16')); NST = int(os.environ.get('IG_STEPS', '20'))
BS = int(os.environ.get('IG_B', '16'))
_MODEL = MF.BY_NAME[f'v2u_hoct_symdrop_latae200r5_s{SEED}']
S6 = P.SCORES / 's6'
# latent variables of the model from the manifest (DEVO_LATENT=ae, DEVO_LATENT_K=200, DEVO_LATENT_BASIS); u only; tables of all stages
C.setup_env({**_MODEL['env'], 'DEVO_NO_TEXT_EMBED': '1', 'DEVO_STAGE_EMBED_PATH': f'{P.EMBED}/GPT_embeddings_stage_alltime.tsv'},
            stage_u_path=f'{P.EMBED}/stage_U_label_v2_alltime.tsv')
import numpy as np, pandas as pd, torch, zarr
from scipy.stats import spearmanr
from devo.latent import get_codec

t0 = time.time(); log = lambda m: print(f'[{time.time() - t0:6.0f}s] {m}', flush=True)
OUT = f'{S6}/fate/{TAG}'; os.makedirs(OUT, exist_ok=True)
GENES = [str(g).upper() for g in np.load(C.GENES, allow_pickle=True)]; G = len(GENES)

# ── real OT trajectories: source cells of type SRC at S0, their descendants at S1 ─────────────────────────────
z = zarr.open(f'{P.ZARR}/devo_mouse_ot_alltime_data.zarr', mode='r')
ST = [s.decode() for s in z['stage'][0]]; t = ST.index(S0); assert ST[t + 1] == S1, (ST[t + 1], S1)
cache = f'{S6}/ct_frames_{t}.npy'
if not os.path.exists(cache):
    np.save(cache, z['real_cell_type'].get_orthogonal_selection((slice(None), [t, t + 1])).astype(str))
CT = np.load(cache)
rows = np.where(CT[:, 0] == SRC)[0]
V = z['video'].get_orthogonal_selection((rows, [t, t + 1], slice(None))).astype(np.float32)   # (r, 2, G)
src_all, tgt_ct = V[:, 0], CT[rows, 1]
key = np.ascontiguousarray(src_all).view(np.dtype((np.void, src_all.dtype.itemsize * G))).ravel()
_, uid, inv = np.unique(key, return_index=True, return_inverse=True)
U = src_all[uid]; nA = np.bincount(inv, tgt_ct == FA, len(uid)); nB = np.bincount(inv, tgt_ct == FB, len(uid))
log(f'{TAG}: {len(rows)} trajectories, {len(uid)} unique {SRC} cells; descendants A={int(nA.sum())} B={int(nB.sum())}')
okp = (nA + nB) > 0; pA = np.where(okp, nA / np.maximum(nA + nB, 1), np.nan)
# real target cells of A and B at S1 (any trajectory) -> fate direction
ra = np.where(CT[:, 1] == FA)[0]; rb = np.where(CT[:, 1] == FB)[0]
rng = np.random.RandomState(0)
pick = lambda r: np.sort(rng.choice(r, min(len(r), 4000), replace=False))
XA = z['video'].get_orthogonal_selection((pick(ra), t + 1, slice(None))).astype(np.float32)
XB = z['video'].get_orthogonal_selection((pick(rb), t + 1, slice(None))).astype(np.float32)
smd = (XA.mean(0) - XB.mean(0)) / (np.sqrt(.5 * (XA.var(0) + XB.var(0))) + 1e-6)
sdg = np.concatenate([XA, XB]).std(0) + 1e-3
DEG = np.where(np.abs(smd) >= 0.5)[0]
w = np.zeros(G, np.float32); w[DEG] = np.sign(smd[DEG]) / sdg[DEG] / len(DEG)
log(f'fate direction {FA} vs {FB}: {len(DEG)} genes |SMD|>=0.5; real score A {(XA @ w).mean():.3f} B {(XB @ w).mean():.3f}')
# real priming of each gene over source cells with a known fate split
pr = np.array([spearmanr(U[okp, g], pA[okp])[0] if U[okp, g].std() > 0 else 0. for g in range(G)])
pr = np.nan_to_num(pr)
# cells to attribute: those with known descendants, subsample
cand = np.where(okp)[0]; sel = np.sort(rng.choice(cand, min(NC, len(cand)), replace=False))
X = U[sel]; base = U.mean(0)                                         # baseline: mean source cell of this type

# ── model ───────────────────────────────────────────────────────────────────
dev = torch.device('cuda'); torch.backends.cuda.matmul.allow_tf32 = False
CK = _MODEL['ckpt']
net, diffusion = C.build_model(CK); net.eval()
for p_ in net.parameters(): p_.requires_grad_(False)
codec = get_codec(net); assert codec is not None and float(codec.trained) == 1.0
wrapped = diffusion._wrap_model(net); nT = diffusion.num_timesteps
cond = C.Cond(species='mouse')
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
W = T(w)
st = lambda s: s.replace('embryonic day 8.55', 'embryonic day 8.5b')   # zarr 8.55 frame = E8.5b in the stage tables


def kw_for(n):
    c = cond.pair(n=n, src_stage=st(S0), tgt_stage=st(S1), src_disease='healthy', tgt_disease='healthy', src_gf='unknown', tgt_gf='unknown',
                  device='cuda')
    return {k: v for k, v in c.items()}


def F(x, z0, kw, nst=NST):
    zs = codec.encode(x); y = z0; dt = 1.0 / nst
    for k in range(nst):
        ts = torch.full((y.shape[0],), int(round(k * dt * (nT - 1))), dtype=torch.long, device=dev)
        v = wrapped(zs, y, ts, **kw); v = v[:, :y.shape[1]] if v.shape[1] == 2 * y.shape[1] else v
        y = y + dt * v
    return codec.decode(y)


N = len(sel); IG = np.zeros((N, G), np.float32); Y1 = np.zeros(N, np.float32); Y0 = np.zeros(N, np.float32)
alphas = (torch.arange(M, device=dev, dtype=torch.float32) + 0.5) / M
gen = torch.Generator(device=dev); K = codec.k if hasattr(codec, 'k') else 200
if os.environ.get('IG_CHECK', '0') == '1':      # integrator check: NST Euler steps against the 100 steps of the benchmark inference
    with torch.no_grad():
        b = np.arange(min(64, N)); gen.manual_seed(7); z0 = torch.randn(len(b), K, device=dev, generator=gen); kw = kw_for(len(b))
        a20 = (F(T(X[b]), z0, kw) @ W).cpu().numpy(); a100 = (F(T(X[b]), z0, kw, 100) @ W).cpu().numpy()
    log(f'integrator check: score r(NST={NST}, 100) = {np.corrcoef(a20, a100)[0, 1]:.3f}, mean |diff| {np.abs(a20 - a100).mean():.4f} vs sd {a100.std():.4f}')
for s in range(0, N, BS):
    b = np.arange(s, min(s + BS, N)); n = len(b)
    gen.manual_seed(1000 + s); z0 = torch.randn(n, K, device=dev, generator=gen); kw = kw_for(n)
    xb, bb = T(X[b]), T(np.tile(base, (n, 1)))
    with torch.no_grad():
        Y1[b] = (F(xb, z0, kw) @ W).cpu().numpy(); Y0[b] = (F(bb, z0, kw) @ W).cpu().numpy()
    path = (bb[:, None] + alphas[None, :, None] * (xb - bb)[:, None]).reshape(n * M, G).requires_grad_(True)
    rp = lambda v: v.repeat_interleave(M, 0)
    kwm = {k: (torch.zeros(2 * n * M, dtype=torch.long, device=dev) if k == 'frame' else rp(v)) for k, v in kw.items()}
    y = F(path, rp(z0), kwm) @ W
    g, = torch.autograd.grad(y.sum(), path)
    IG[b] = ((xb - bb) * g.reshape(n, M, G).mean(1)).detach().cpu().numpy()
    if s == 0 or (s // BS) % 8 == 0:
        e = np.abs(IG[b].sum(1) - (Y1[b] - Y0[b])).mean() / (np.abs(Y1[b] - Y0[b]).mean() + 1e-9)
        log(f'{s + n}/{N}; completeness rel. error {e:.3f}')
    del y, path, g
err = np.abs(IG.sum(1) - (Y1 - Y0)).mean() / (np.abs(Y1 - Y0).mean() + 1e-9)

# ── summaries ───────────────────────────────────────────────────────────────
pa = pA[sel]
r_pred = spearmanr(Y1, pa)[0]                                         # does Devo's per-cell predicted fate track real fate bias?
r_copy = spearmanr(X @ w, pa)[0]                                      # copy-source control: the source's own fate score
dx = X - base
imp = np.abs(IG).mean(0)                                              # importance
dirn = np.array([spearmanr(dx[:, g], IG[:, g])[0] if dx[:, g].std() > 0 and IG[:, g].std() > 0 else 0. for g in range(G)])
sig = imp * np.sign(np.nan_to_num(dirn))                              # + : higher expression pushes toward A
IGc = dx * w[None]                                                    # copy-source IG (exact: F linear)
impc = np.abs(IGc).mean(0)
non = np.setdiff1d(np.arange(G), DEG)                                 # genes that are not part of the fate readout
res = dict(tag=TAG, seed=SEED, src=SRC, A=FA, B=FB, n_cells=N, n_unique=len(uid), completeness_err=float(err),
           r_pred_vs_pA=float(r_pred), r_copy_vs_pA=float(r_copy),
           rho_sigIG_vs_priming=float(spearmanr(sig, pr)[0]), rho_sigIG_vs_priming_nonDEG=float(spearmanr(sig[non], pr[non])[0]),
           rho_copy_vs_priming=float(spearmanr(imp * 0 + impc * np.sign(w), pr)[0]),
           frac_IG_on_nonDEG=float(imp[non].sum() / imp.sum()), n_deg=len(DEG))
log(json.dumps(res))
df = pd.DataFrame(dict(gene=GENES, IG_imp=imp, IG_signed=sig, dir=dirn, priming_rho=pr, smd_AvsB=smd, in_readout=np.isin(np.arange(G), DEG),
                       copy_imp=impc, src_mean=base)).sort_values('IG_imp', ascending=False)
df.to_csv(f'{OUT}/genes_s{SEED}.csv', index=False)
json.dump(res, open(f'{OUT}/summary_s{SEED}.json', 'w'), indent=1)
np.savez_compressed(f'{OUT}/ig_s{SEED}.npz', IG=IG.astype(np.float16), y1=Y1, y0=Y0, pA=pa, sel=sel, X=X.astype(np.float16), base=base, w=w)
log('top 25 by IG importance (* = not in the fate readout):')
for _, r in df.head(25).iterrows():
    print(f"  {r.gene:10s} imp {r.IG_imp:.2e} {'->A' if r.IG_signed > 0 else '->B'}  priming rho {r.priming_rho:+.2f}  {'' if r.in_readout else '*'}")
