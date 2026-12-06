"""Step 1 of methods/5_04_aging_microenvironment_attribution.md: predictions of Devo spatial with the own, a typical and swapped microenvironments, and the
Integrated Gradients of the prediction with respect to the microenvironment input (needs a GPU and the checkpoint).

Cells: for the first step of the two long rollouts (7 -> 11 and 57 -> 61), at most 60 cells per group (cell type x region, groups
with at least 50 paired cells; seed 0). The whole sampler (encode source, Heun, 10 steps, fixed Gaussian start with seed
1003 + batch offset, decode) is differentiated in fp32. Outputs per cell: an age score (mean over the 50 age genes of
sign x prediction / SD, sign and SD from the training mice) and single genes. Baseline microenvironment: the mean microenvironment
of training cells of the same cell type in training sections of at most 10 months. Integrated Gradients along 24 midpoints.
With NIG_PERM=1 the script instead predicts every cell with the microenvironment of another attributed cell of the same start
and cell type, and of the same start, cell type and region (5 draws each, seed 11), and writes ig_perm.pkl.

Command  python 150_niche_ig.py aging ; NIG_PERM=1 python 150_niche_ig.py aging        (NIG_GPU selects the GPU)
Input    $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/, $DEVO_PAPER_WORK/aging/aging_h5ct_latent_sp_ot50/model_0.9999.pt (step 1 of methods/5_02_*.md),
         results/aging_rollout_h5ct/age_gene_ranking.csv (step 2 of methods/5_02_*.md), $DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_*.tsv
Output   $DEVO_PAPER_WORK/aging/results/niche_ig/aging/{ig.pkl, ig_perm.pkl}
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
MODE = sys.argv[1]                                   # 'aging' (the paper) or 'lung' (not used by any table of the paper)
WORK = str(_WORK / MODE)   # run directory of the chain: datasets/, results/, tables/, <run>/
import os, sys, json, time, pickle, warnings
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_v, '8')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0'); warnings.filterwarnings('ignore')
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('NIG_GPU', '0')
if MODE == 'lung':
    R = os.path.join(WORK, 'datasets/lung_moscot_npy'); RUN = 'lung15_latent_dyn_nbrmean_c10k'; W = 'model.pt'
else:
    R = os.path.join(WORK, 'datasets/aging_h5ct_fwd'); RUN = 'aging_h5ct_latent_sp_ot50'; W = 'model_0.9999.pt'
os.environ.update(DEVO_LATENT='ae', DEVO_LATENT_K='100', DEVO_LATENT_REC='1.0', DEVO_LATENT_BASIS=f'{R}/latent_basis_train.npz',
                  DEVO_FM_HIDDEN='1024', DEVO_FM_NBR_MEAN='1')
sys.path.insert(0, os.path.join(os.environ['DEVO_PKG'], 'src'))   # src/ of the Devo package checkout (branch spatial_release): devo/
os.chdir(WORK)
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from devo.diffusion import create_diffusion
from devo.script_util import get_default_args
from devo.model import get_models
from devo.helper import dist_util
from devo.latent import get_codec

t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
OUT = f'results/niche_ig/{MODE}'; os.makedirs(OUT, exist_ok=True)
NPER = int(os.environ.get('NIG_N', '120' if MODE == 'lung' else '60')); MSTEP = int(os.environ.get('NIG_M', '24'))
BS = int(os.environ.get('NIG_B', '64')); NSTEPS = 10
META = json.load(open(f'{R}/meta.json')); GENES = list(META['genes']) if isinstance(META['genes'], list) else eval(META['genes'])
G = len(GENES); ORD = META['stages']; CTS = META['celltypes']
X = np.load(f'{R}/X.npy', mmap_mode='r'); M = pd.read_parquet(f'{R}/meta.parquet'); si = M.si.values
rng = np.random.RandomState(0)
Gx = lambda idx: np.asarray(X[np.asarray(idx)]).astype(np.float32)

# ── conditioning embeddings ─────────────────────────────────────────────────
D = os.path.join(os.environ['DEVO_PKG'], 'datasets')
LLM = 'GPT_LUNG' if MODE == 'lung' else META['llm_model']; sp_ = 'human' if MODE == 'lung' else META['species']
E = {k: pd.read_csv(f'{D}/{LLM}_embeddings_{k}.tsv', sep='\t', index_col=0) for k in ['stage', 'species', 'growth_factor', 'disease', 'drug']}
edim = E['stage'].shape[1]
look = lambda tab, key: tab.loc[key].values.astype(np.float32) if key in tab.index else np.zeros(edim, np.float32)
Est = np.stack([look(E['stage'], f'{sp_}_stage_{s}') for s in ORD])
Ect = np.stack([look(E['growth_factor'], f'{sp_}_growth_factor_{c}') for c in CTS])
Esp = look(E['species'], f'{sp_}_species_{sp_}')
Edi = look(E['disease'], 'human_disease_lung_adenocarcinoma' if MODE == 'lung' else f"{sp_}_disease_{META['disease']}")
Edr = look(E['drug'], f'{sp_}_drug_none')
if MODE == 'aging':                                                # label = celltype only (region hidden), as the loader
    base = np.array([c.split(' in ')[0] for c in CTS]); ok = np.abs(Ect).sum(1) > 0
    for b_ in np.unique(base): Ect[base == b_] = Ect[(base == b_) & ok].mean(0)
    U = np.asarray(META['stage_u'], np.float32)

# ── cells to attribute, their niche, baseline niche, real target, output definitions ─────────────────────────────
if MODE == 'lung':
    NB = np.load(f'{R}/nbr_idx.npy', mmap_mode='r')
    nbm_of = lambda idx: np.asarray(X[np.asarray(NB[np.asarray(idx)])]).mean(1).astype(np.float32)
    tr = {k: np.load(f'{R}/train_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0']}
    te = {k: np.load(f'{R}/test_{k}.npy') for k in ['i0', 'i1', 's0', 's1', 'ct0']}
    pat = M.patient.values[te['i0']]
    sel = []
    for p in ['P1', 'P3']:
        for c in range(len(CTS)):
            w = np.where((pat == p) & (te['ct0'] == c))[0]
            if len(w) >= 200: sel.append(rng.choice(w, min(NPER, len(w)), replace=False))
    sel = np.sort(np.concatenate(sel)); log(f"lung: {len(sel)} test spots attributed (P1, P3)")
    i0 = te['i0'][sel]; s0 = te['s0'][sel]; s1 = te['s1'][sel]; c0 = te['ct0'][sel]
    src = Gx(i0); real = Gx(te['i1'][sel]); nbm = nbm_of(i0)
    # baseline: training source spots, same cell type x source stage
    u_tr, k_ = np.unique(tr['i0'], return_index=True); c_tr = tr['ct0'][k_]; s_tr = tr['s0'][k_]
    BASE = {}
    for c, s in set(zip(c0.tolist(), s0.tolist())):
        w = u_tr[(c_tr == c) & (s_tr == s)]
        if len(w) < 50: w = u_tr[c_tr == c]
        w = np.sort(rng.choice(w, min(len(w), 20000), replace=False)); BASE[(c, s)] = nbm_of(w).mean(0)
    base_n = np.stack([BASE[(c, s)] for c, s in zip(c0, s0)])
    # outputs: per-transition progression score + top DEGs + figure genes
    tsp = np.zeros(len(M), bool); tsp[tr['i0']] = True; tsp[tr['i1']] = True
    sdg = np.asarray(X[np.sort(rng.choice(np.where(tsp)[0], 50000, replace=False))]).std(0) + 1e-3
    SC, GSEL = {}, []
    for t in ['AAH', 'AIS']:
        a, b = ORD.index(t), ORD.index('LUAD')
        A_ = Gx(np.sort(rng.choice(np.where(tsp & (si == a))[0], 30000, replace=False)))
        B_ = Gx(np.sort(rng.choice(np.where(tsp & (si == b))[0], 30000, replace=False)))
        smd = (B_.mean(0) - A_.mean(0)) / (np.sqrt(.5 * (A_.var(0) + B_.var(0))) + 1e-8)
        degs = np.where(np.abs(smd) >= 0.25)[0]; w = np.zeros(G, np.float32); w[degs] = np.sign(smd[degs]) / sdg[degs] / len(degs)
        SC[f'{t}->LUAD score'] = w; GSEL += list(degs[np.argsort(-np.abs(smd[degs]))][:25])
    for g in ['HORMAD1', 'SMOC2', 'KRT15', 'CEACAM5', 'FAM83A', 'COL1A2', 'THBS2', 'TMPRSS4']:
        if g in GENES: GSEL.append(GENES.index(g))
    GSEL = list(dict.fromkeys(int(g) for g in GSEL))
    group = np.array([f"{p}|{CTS[c]}" for p, c in zip(pat[sel], c0)])
    info = pd.DataFrame(dict(cell=i0, patient=pat[sel], transition=[f'{ORD[a]}->LUAD' for a in s0], celltype=[CTS[c] for c in c0]))
else:
    NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r')
    nbm_of = lambda idx: np.concatenate([np.asarray(X[np.asarray(NB[np.asarray(idx)[s:s + 20000]])]).mean(1)
                                         for s in range(0, len(idx), 20000)]).astype(np.float32)
    mouse = M.mouse_id.astype(str).values; nch = M.niche.map({c: i for i, c in enumerate(CTS)}).values
    bct = np.array([c.split(' in ')[0] for c in CTS])[nch]; secs = pd.DataFrame(META['sections']).T
    P = pd.read_parquet(f'{R}/pairs.parquet'); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str)
    stage_of = {m: int(si[np.argmax(mouse == m)]) for m in np.unique(mouse)}
    STEPS = [('7', '11'), ('57', '61')]
    sel, s0l, s1l, realidx = [], [], [], []
    for a, b in STEPS:
        idx = np.where(mouse == a)[0]; pr = P[(P.src == a) & (P.tgt == b)]; nx = np.full(len(M), -1); nx[pr.i0.values] = pr.i1.values
        for g in np.unique(nch[idx]):
            w = idx[(nch[idx] == g) & (nx[idx] >= 0)]
            if len(w) >= 50:
                w = np.sort(rng.choice(w, min(NPER, len(w)), replace=False)); sel.append(w); realidx.append(nx[w])
                s0l += [stage_of[a]] * len(w); s1l += [stage_of[b]] * len(w)
    i0 = np.concatenate(sel); ri = np.concatenate(realidx); s0 = np.array(s0l); s1 = np.array(s1l); c0 = nch[i0]
    log(f"aging: {len(i0)} cells attributed (start 7 -> 11, 57 -> 61)")
    src = Gx(i0); real = Gx(ri); nbm = nbm_of(i0)
    HELD = set(META['heldout_sections']); young_tr = [m for m in secs.index if m not in HELD and float(secs.loc[m, 'age']) <= 10]
    log(f"baseline sections (training, <= 10 months): {young_tr}")
    BASE = {}
    for b_ in np.unique(bct[i0]):
        w = np.where(np.isin(mouse, young_tr) & (bct == b_))[0]; w = np.sort(rng.choice(w, min(len(w), 20000), replace=False))
        BASE[b_] = nbm_of(w).mean(0)
    base_n = np.stack([BASE[b_] for b_ in bct[i0]])
    rank = pd.read_csv('results/aging_rollout_h5ct/age_gene_ranking.csv').gene.values[:50]
    gi = [GENES.index(g) for g in rank]
    trm = [m for m in secs.index if m not in HELD]; ages = np.array([float(secs.loc[m, 'age']) for m in trm])
    secmean = np.stack([np.asarray(X[np.where(mouse == m)[0][::5]]).mean(0) for m in trm])
    sgn = np.array([np.sign(spearmanr(secmean[:, g], ages)[0]) for g in gi])
    sdg = np.asarray(X[np.sort(rng.choice(np.where(np.isin(mouse, trm))[0], 50000, replace=False))]).std(0) + 1e-3
    w = np.zeros(G, np.float32); w[gi] = sgn / sdg[gi] / len(gi); SC = {'age score': w}
    GSEL = list(dict.fromkeys(gi + [GENES.index(g) for g in ['Trim2', 'C4b', 'Apod', 'Sparc', 'Sod2', 'Gfap'] if g in GENES]))
    info = pd.DataFrame(dict(cell=i0, start=[mouse[i] for i in i0], niche=[CTS[c] for c in c0], celltype=bct[i0],
                             region=[CTS[c].split(' in ')[1] for c in c0]))
# output matrix Wout (G, Q): scores then single genes
QN = list(SC) + [GENES[g] for g in GSEL]
Wout = np.zeros((G, len(QN)), np.float32)
for q, k in enumerate(SC): Wout[:, q] = SC[k]
for q, g in enumerate(GSEL): Wout[g, len(SC) + q] = 1.0
log(f"{len(QN)} outputs ({len(SC)} scores + {len(GSEL)} genes)")

# ── model ───────────────────────────────────────────────────────────────────
dev = torch.device('cuda'); torch.backends.cuda.matmul.allow_tf32 = True
a_ = get_default_args(); a_.update({'batch_size': 1024, 'learn_sigma': True, 'gene_size': G, 'use_embedding': False, 'hidden_sizes': 1024,
     'num_heads': 16, 'num_layers': 3, 'tahoe': False, 'llama': 'Llama' in LLM, 'spatial_dim': G, 'non_spatial': False,
     'model_path': f'{RUN}/{W}'})
net = get_models(a_).to(dev)
miss, _ = net.load_state_dict(dist_util.load_state_dict(f'{RUN}/{W}'), strict=False); assert not miss, miss[:3]
net.eval()
for p_ in net.parameters(): p_.requires_grad_(False)
codec = get_codec(net); assert float(codec.trained) == 1.0
diffusion = create_diffusion(timestep_respacing="", flow_matching=True, fm_source_start=False)
wrapped = diffusion._wrap_model(net); nT = diffusion.num_timesteps
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
WO = T(Wout)


def F(srcz, z0, nb, kw):
    """Prediction in gene space for niche nb (rows), differentiable. srcz: encoded source; z0: fixed Gaussian start."""
    kw = dict(kw); kw['spatial'] = torch.cat([torch.zeros_like(nb), nb], -1)
    x = z0; dt = 1.0 / NSTEPS
    for k in range(NSTEPS):
        ts = torch.full((x.shape[0],), int(round(k * dt * (nT - 1))), dtype=torch.long, device=dev)
        v = wrapped(srcz, x, ts, **kw).float(); v = v[:, :x.shape[1]] if v.shape[1] == 2 * x.shape[1] else v
        ts2 = torch.full((x.shape[0],), int(round((k + 1) * dt * (nT - 1))), dtype=torch.long, device=dev)
        v2 = wrapped(srcz, x + dt * v, ts2, **kw).float(); v2 = v2[:, :x.shape[1]] if v2.shape[1] == 2 * x.shape[1] else v2
        x = x + dt * 0.5 * (v + v2)
    return codec.decode(x)


def cond(b):
    n = len(b); rep = lambda e: T(np.tile(e, (n, 1)))
    st = T(np.concatenate([Est[s0[b]], Est[s1[b]]], -1))
    gf = T(np.concatenate([Ect[c0[b]], np.zeros((n, edim), np.float32) if MODE == 'lung' else Ect[c0[b]]], -1))
    kw = dict(frame=torch.cat([torch.zeros(n, dtype=torch.long, device=dev), torch.ones(n, dtype=torch.long, device=dev)]),
              stage=st, species=torch.cat([rep(Esp), rep(Esp)], -1), growthfactor=gf, disease=torch.cat([rep(Edi), rep(Edi)], -1),
              drug=torch.cat([rep(Edr), rep(Edr)], -1))
    kw['stage_u'] = (torch.ones(n, 2, device=dev) if MODE == 'lung'
                     else torch.stack([T(U[s0[b]]), T(U[s1[b]])], 1))
    return kw


N = len(i0); Q = len(QN)
gen = torch.Generator(device=dev)
if os.environ.get('NIG_PERM', '0') == '1':
    # Null for "this spot's own niche matters": the same spot (same source, same noise draw) given the niche of another
    # attributed cell from the same group. lung: patient x cell type; aging: start x cell type, and start x niche (same region).
    if MODE == 'lung': PG = {'celltype': info.patient.astype(str).values + '|' + info.celltype.astype(str).values}
    else: PG = {'celltype': info.start.astype(str).values + '|' + info.celltype.astype(str).values, 'niche': info.start.astype(str).values + '|' + info.niche.astype(str).values}
    NP = int(os.environ.get('NIG_NPERM', '5')); prng = np.random.RandomState(11); YP = {}; Y1 = np.zeros((N, Q), np.float32)
    PERMS = {k: [] for k in PG}
    for k, grp in PG.items():
        for r in range(NP):
            pi = np.arange(N)
            for g_ in np.unique(grp):
                w = np.where(grp == g_)[0]; pi[w] = w[np.roll(prng.permutation(len(w)), 1)] if len(w) > 1 else w
            PERMS[k].append(pi)
        YP[k] = np.zeros((NP, N, Q), np.float32)
    with torch.no_grad():
        for s in range(0, N, BS):
            b = np.arange(s, min(s + BS, N)); n = len(b)
            srcz = codec.encode(T(src[b])); gen.manual_seed(1003 + s); z0 = torch.randn(n, srcz.shape[1], device=dev, generator=gen)
            kw = cond(b); Y1[b] = (F(srcz, z0, T(nbm[b]), kw) @ WO).cpu().numpy()
            for k in PG:
                for r in range(NP): YP[k][r, b] = (F(srcz, z0, T(nbm[PERMS[k][r][b]]), kw) @ WO).cpu().numpy()
    pickle.dump(dict(info=info, outputs=QN, y_niche=Y1, y_perm=YP, perms=PERMS, y_real=real @ Wout), open(f'{OUT}/ig_perm.pkl', 'wb'), protocol=4)
    log(f"saved {OUT}/ig_perm.pkl"); sys.exit(0)
IG = np.zeros((N, Q, G), np.float16); Y1 = np.zeros((N, Q), np.float32); Y0 = np.zeros((N, Q), np.float32)
alphas = (torch.arange(MSTEP, device=dev, dtype=torch.float32) + 0.5) / MSTEP
gen = torch.Generator(device=dev)
for s in range(0, N, BS):
    b = np.arange(s, min(s + BS, N)); n = len(b)
    with torch.no_grad():
        srcz = codec.encode(T(src[b])); gen.manual_seed(1003 + s); z0 = torch.randn(n, srcz.shape[1], device=dev, generator=gen)
        kw = cond(b); xb, bb = T(nbm[b]), T(base_n[b])
        Y1[b] = (F(srcz, z0, xb, kw) @ WO).cpu().numpy(); Y0[b] = (F(srcz, z0, bb, kw) @ WO).cpu().numpy()
    # path points: (n * m, G), cell-major
    path = (bb[:, None, :] + alphas[None, :, None] * (xb - bb)[:, None, :]).reshape(n * MSTEP, G).requires_grad_(True)
    rp = lambda t: t.repeat_interleave(MSTEP, 0)
    kwm = {k: (v.reshape(2, n).repeat_interleave(MSTEP, 1).reshape(-1) if k == 'frame' else rp(v)) for k, v in kw.items()}
    y = F(rp(srcz), rp(z0), path, kwm) @ WO                         # (n*m, Q)
    for q in range(Q):
        g, = torch.autograd.grad(y[:, q].sum(), path, retain_graph=q < Q - 1)
        IG[b, q] = ((xb - bb) * g.reshape(n, MSTEP, G).mean(1)).cpu().numpy().astype(np.float16)
    del y, path
    if s % (BS * 10) == 0:
        err = np.abs(IG[b].astype(np.float32).sum(-1) - (Y1[b] - Y0[b])).mean() / (np.abs(Y1[b] - Y0[b]).mean() + 1e-9)
        log(f"{s + n}/{N} cells; completeness relative error {err:.3f}")
YR = real @ Wout                                                   # real target, same outputs
err = np.abs(IG.astype(np.float32).sum(-1) - (Y1 - Y0)).mean(0) / (np.abs(Y1 - Y0).mean(0) + 1e-9)
log(f"completeness relative error per output: median {np.median(err):.3f}, max {err.max():.3f}")
pickle.dump(dict(info=info, outputs=QN, genes=GENES, IG=IG, y_niche=Y1, y_base=Y0, y_real=YR, y_src=src @ Wout, nbm=nbm.astype(np.float16),
                 base=base_n.astype(np.float16), completeness_err=err, n_alpha=MSTEP, run=RUN, weights=W),
            open(f'{OUT}/ig.pkl', 'wb'), protocol=4)
log(f"saved {OUT}/ig.pkl")
