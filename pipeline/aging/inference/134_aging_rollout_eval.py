"""Step 3 of methods/5_02_aging_training_rollout_pairing_rule.md: rollouts of the aging models and of the linear-regression baseline.

A rollout starts from every cell of a real section and steps through the consecutive ages of its batch; the prediction of one step
is the source of the next step. The microenvironment input (mean of the 48 neighbours) is computed again at every step from the
generated cells at the positions of the start section, so no real data are used after the start. Models: the Devo runs named in
DEVO_RO_RUNS (a run name that contains 'nosp' is built without the microenvironment input), the linear regression (ridge, alpha 10,
on [source, neighbour mean, age gap, age gap x one-hot cell type], fitted on the training pairs of the root store, rolled out the
same way) and the copy of the start. Sampler: Heun, 10 steps, bf16 (defaults below), torch seed DEVO_RO_SEED = 1003 per rollout.
Written per run: niche_means.pkl (per rollout x target x model x group: predicted, start, real-section and chained means; read by
step 4 of methods/5_02_*.md and step 1 of methods/5_03_*.md), rollout_dump.pkl (DEVO_RO_DUMP=1: every step, group means of all genes and per-cell values of the top 16 age
genes for 8,000 start cells, seed 0; read by steps 2 to 4 of methods/5_03_*.md and step 4 of methods/5_05_*.md), rollout_groups.csv and rollout_summary.csv (scores per group
and per rollout; not used by the figures).

Settings of the paper (aging_3_infer.sh): DEVO_LU_LABEL=celltype, DEVO_RO_ROOT=.../aging_h5ct_fwd, DEVO_RO_ROLL (six rollouts),
DEVO_RO_TARGETS=7,11,46,57,61,80,86,93, DEVO_RO_WEIGHTS=model_0.9999.pt (EMA), DEVO_RO_DIRECT=0, DEVO_RO_DUMP=1.
Input   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/ (step 5 of methods/5_01_*.md), $DEVO_PAPER_WORK/aging/<run>/model_0.9999.pt (step 1 of methods/5_02_*.md),
        results/aging_rollout_h5ct/age_gene_ranking.csv (step 2 of methods/5_02_*.md), $DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_*.tsv
Output  $DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/<run>/{niche_means.pkl, rollout_dump.pkl, rollout_groups.csv,
        rollout_summary.csv}; results/aging_rollout_h5ct/lr_preds.pkl (cache of the linear-regression rollouts)
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
os.makedirs(WORK, exist_ok=True); os.chdir(WORK)
import json, time, io, contextlib, pickle, warnings
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '16')
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ['CUDA_VISIBLE_DEVICES'] = os.environ.get('DEVO_RO_GPU', '4')
for k, v in dict(DEVO_FM_STEPS='10', DEVO_FM_SOLVER='heun', DEVO_FM_AMP='bf16', DEVO_FM_CACHE='1').items():
    os.environ.setdefault(k, v)
R = os.environ.get('DEVO_RO_ROOT', f'{WORK}/datasets/aging_h5ct_fwd')
os.environ.update(DEVO_LATENT='ae', DEVO_LATENT_K='100', DEVO_LATENT_REC='1.0', DEVO_LATENT_BASIS=f'{R}/latent_basis_train.npz')
sys.path.insert(0, os.path.join(os.environ['DEVO_PKG'], 'src'))   # src/ of the Devo package checkout (branch spatial_release): devo/
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, torch
from scipy.stats import wilcoxon
from sklearn.linear_model import Ridge
from devo import sample_utils
from devo.diffusion import create_diffusion
from devo.script_util import get_default_args
from devo.model import get_models
from devo.helper import dist_util

t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
OUT = os.environ.get('DEVO_RO_OUT', 'results/aging_rollout'); os.makedirs(OUT, exist_ok=True)
MIN = int(os.environ.get('DEVO_RO_MIN', '50'))
META = json.load(open(f'{R}/meta.json')); G = META['gene_size']; ORD = META['stages']; NICHES = META['celltypes']
U = np.asarray(META['stage_u'], np.float32); secs = pd.DataFrame(META['sections']).T
X = np.load(f'{R}/X.npy'); NB = np.load(f'{R}/nbr_idx48.npy', mmap_mode='r')
M = pd.read_parquet(f'{R}/meta.parquet'); mouse = M.mouse_id.astype(str).values; si = M.si.values
nch = M.niche.map({c: i for i, c in enumerate(NICHES)}).values
P = pd.read_parquet(f'{R}/pairs.parquet'); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str)
HELD = set(META['heldout_sections'])
stage_of = {m: int(si[np.argmax(mouse == m)]) for m in np.unique(mouse)}
nxt = {}
for (s, t), g in P.groupby(['src', 'tgt']):
    a = np.full(len(M), -1, np.int64); a[g.i0.values] = g.i1.values; nxt[(s, t)] = a
ROLL = [('42', ['46']), ('1', ['7', '11', '14', '19', '30', '33', '38', '42', '46']),
        ('75', ['80', '86', '93']), ('53', ['57', '61', '70', '75', '80', '86', '93'])]
TARGETS = {'46', '80', '86', '93'}
if os.environ.get('DEVO_RO_ROLL'):                                 # JSON [[start, [path...]], ...] + DEVO_RO_TARGETS "a,b,..."
    ROLL = [(a, list(b)) for a, b in json.loads(os.environ['DEVO_RO_ROLL'])]; TARGETS = set(os.environ['DEVO_RO_TARGETS'].split(','))

# ── LR: [src, niche, du, du x onehot(niche)] -> tgt, training pairs ─────────
tr = P[P.split == 'train']; NN = len(NICHES)
# DEVO_LU_LABEL=celltype: models and LR are told the celltype only (LR: du x onehot(celltype)); scoring groups stay niches
LABEL = os.environ.get('DEVO_LU_LABEL', 'niche')
_base = [c.split(' in ')[0] for c in NICHES]
LABMAP = np.array([_base.index(b) for b in _base]) if LABEL == 'celltype' else np.arange(NN)


def lr_feat(src, nbm, s0, s1, c):
    du = (U[s1] - U[s0]).astype(np.float32)[:, None] * np.ones((len(src), 1), np.float32)
    oh = np.zeros((len(src), NN), np.float32); oh[np.arange(len(src)), LABMAP[c]] = 1
    return np.hstack([src, nbm, du, du * oh])


def nbr_mean_real(idx):
    return np.concatenate([X[np.asarray(NB[idx[s:s + 20000]])].mean(1) for s in range(0, len(idx), 20000)]).astype(np.float32)


LRC = os.environ.get('DEVO_RO_LR_CACHE', 'results/aging_rollout/lr_preds.pkl')
if not os.path.exists(LRC):
    i0 = tr.i0.values
    lr = Ridge(alpha=10.0).fit(lr_feat(X[i0], nbr_mean_real(i0), tr.s0.values, tr.s1.values, nch[i0]), X[tr.i1.values])
    log(f"LR fitted on {len(tr):,} training pairs")

# ── conditioning embeddings ─────────────────────────────────────────────────
LLM = META['llm_model']; D = os.path.join(os.environ['DEVO_PKG'], 'datasets')
E = {k: pd.read_csv(f'{D}/{LLM}_embeddings_{k}.tsv', sep='\t', index_col=0) for k in ['stage', 'species', 'growth_factor', 'disease', 'drug']}
edim = E['stage'].shape[1]; sp_ = META['species']
look = lambda tab, key: tab.loc[key].values.astype(np.float32) if key in tab.index else np.zeros(edim, np.float32)
Est = np.stack([look(E['stage'], f'{sp_}_stage_{s}') for s in ORD])
Ect = np.stack([look(E['growth_factor'], f'{sp_}_growth_factor_{c}') for c in NICHES])
if LABEL == 'celltype':                                            # as the loader: celltype label, region hidden
    base = np.array([c.split(' in ')[0] for c in NICHES]); ok = np.abs(Ect).sum(1) > 0
    for b_ in np.unique(base): Ect[base == b_] = Ect[(base == b_) & ok].mean(0)
Esp = look(E['species'], f'{sp_}_species_{sp_}'); Edi = look(E['disease'], f"{sp_}_disease_{META['disease']}")
Edr = look(E['drug'], f'{sp_}_drug_none')
dev = torch.device('cuda'); diffusion = create_diffusion(timestep_respacing="", flow_matching=True, fm_source_start=False)
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


def devo_step(net, src, nbm, s0, s1, c):
    """One DEVO step for all cells: source niche on the target token, source label on both frames (training setup)."""
    outs = []
    for s in range(0, len(src), 4096):
        b = slice(s, min(s + 4096, len(src))); B = b.stop - s
        rep = lambda e: T(np.tile(e, (B, 1)))
        with contextlib.redirect_stdout(io.StringIO()):
            o = sample_utils.sample_sequence(
                model=net, start_scvideo=T(src[b]), start_spatial=torch.zeros(B, G, device=dev), start_stage=rep(Est[s0]),
                start_stage_u=torch.full((B, 1), float(U[s0]), device=dev), start_frame=torch.zeros(B, dtype=torch.long, device=dev),
                start_species=rep(Esp), start_growthfactor=T(Ect[c[b]]), start_disease=rep(Edi), start_drug=rep(Edr),
                to_generate_frame=torch.ones(B, 1, dtype=torch.long, device=dev), to_generate_stage=rep(Est[s1])[:, None],
                to_generate_stage_u=torch.full((B, 1, 1), float(U[s1]), device=dev), to_generate_species=rep(Esp)[:, None],
                to_generate_disease=rep(Edi)[:, None], to_generate_growthfactor=T(Ect[c[b]])[:, None],
                to_generate_drug=rep(Edr)[:, None], to_generate_spatial=T(nbm[b])[:, None], diffusion=diffusion,
                num_steps=int(os.environ['DEVO_FM_STEPS']), use_ddim=True)
        outs.append(o[:, 0].float().cpu().numpy())
    return np.concatenate(outs)


def lr_step(_, src, nbm, s0, s1, c):
    return lr.predict(lr_feat(src, nbm, np.full(len(src), s0), np.full(len(src), s1), c)).astype(np.float32)


NICHE_PERM = os.environ.get('DEVO_RO_NICHE', 'real') == 'perm'; _prng = np.random.RandomState(7)
SEED = int(os.environ.get('DEVO_RO_SEED', '1003'))


def rollout(step_fn, net, start, path, loc_nb):
    """Returns {section: prediction} along the path, niche recomputed from the generated cells each step."""
    idx = np.where(mouse == start)[0]; cur = X[idx].astype(np.float32); c = nch[idx]
    nbm = nbr_mean_real(idx); s_prev = stage_of[start]; out = {}
    for sec in path:
        if NICHE_PERM:                                             # sensitivity check: shuffle niches within each group
            for g in np.unique(c): w = np.where(c == g)[0]; nbm[w] = nbm[_prng.permutation(w)]
        cur = step_fn(net, cur, nbm, s_prev, stage_of[sec], c); out[sec] = cur; s_prev = stage_of[sec]
        nbm = np.concatenate([cur[loc_nb[s:s + 20000]].mean(1) for s in range(0, len(cur), 20000)]).astype(np.float32)
    return out


def direct(step_fn, net, start, path):
    idx = np.where(mouse == start)[0]; nbm = nbr_mean_real(idx)
    return {sec: step_fn(net, X[idx].astype(np.float32), nbm, stage_of[start], stage_of[sec], nch[idx]) for sec in path if sec in TARGETS}


LOCNB = {}
for start, _ in ROLL:
    idx = np.where(mouse == start)[0]; loc = np.full(len(M), -1, np.int64); loc[idx] = np.arange(len(idx))
    LOCNB[start] = loc[np.asarray(NB[idx])]; assert (LOCNB[start] >= 0).all(), 'neighbour outside the section'
PRED = {}                                                          # (start, model) -> {section: pred}
if os.path.exists(LRC):
    PRED = pickle.load(open(LRC, 'rb')); log(f"LR predictions from {LRC}")
else:
    for start, path in ROLL:
        PRED[(start, 'LR rollout')] = rollout(lr_step, None, start, path, LOCNB[start])
        if len(path) > 1: PRED[(start, 'LR direct')] = direct(lr_step, None, start, path)
    pickle.dump(PRED, open(LRC, 'wb'), protocol=4); log("LR rollouts done")
for start, path in ROLL:
    PRED[(start, 'Copy start')] = {s: X[mouse == start].astype(np.float32) for s in path}

RUNS = [r for r in os.environ.get('DEVO_RO_RUNS', '').split(',') if r]
WEIGHTS = os.environ.get('DEVO_RO_WEIGHTS', 'model_0.9999.pt,model.pt').split(',')
for run in RUNS:
    a_ = get_default_args(); a_.update({'learn_sigma': True, 'gene_size': G, 'use_embedding': False, 'hidden_sizes': 1024,
        'num_heads': 16, 'num_layers': 3, 'tahoe': False, 'llama': 'Llama' in LLM, 'spatial_dim': G, 'non_spatial': 'nosp' in run})
    net = get_models(a_).to(dev).eval()
    for w in WEIGHTS:
        if not os.path.exists(f'{run}/{w}'): continue
        miss, _ = net.load_state_dict(dist_util.load_state_dict(f'{run}/{w}'), strict=False); assert not miss, miss[:3]
        name = f"DEVO {os.path.basename(run).replace('aging_rawxy_latent_', '')} {'EMA' if '0.9999' in w else w.replace('.pt', '')}"
        for start, path in ROLL:
            torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
            PRED[(start, f'{name} rollout')] = rollout(devo_step, net, start, path, LOCNB[start])
            if len(path) > 1 and os.environ.get('DEVO_RO_DIRECT', '1') == '1':
                PRED[(start, f'{name} direct')] = direct(devo_step, net, start, path)
            log(f"{name}: start {start} done")
    del net; torch.cuda.empty_cache()


# ── optional dump for plotting (DEVO_RO_DUMP=1): every rollout step, per-niche means (all genes) + per-cell values of the
# top age genes on a fixed 8000-cell subsample of the start section ─────────
if os.environ.get('DEVO_RO_DUMP', '0') == '1':
    DG = pd.read_csv(os.environ.get('DEVO_RO_AGE_RANK', 'results/aging_rollout_means/age_gene_ranking.csv')).gene.values[:16]   # ranking from the split's own training mice
    gi = [META['genes'].index(g) for g in DG]; DUMP = dict(genes=list(DG), steps={})
    for start, path in ROLL:
        idx = np.where(mouse == start)[0]; c = nch[idx]; sub = np.sort(np.random.RandomState(0).choice(len(idx), min(8000, len(idx)), replace=False))
        DUMP[start] = dict(sub_idx=idx[sub], niche=c)
        for (st, m), d in PRED.items():
            if st != start or m == 'Copy start': continue
            for sec, pr in d.items():
                nm = {NICHES[g]: pr[c == g].mean(0).astype(np.float32) for g in np.unique(c) if (c == g).sum() >= MIN}
                DUMP['steps'][(start, m, sec)] = dict(niche_means=nm, cells=pr[sub][:, gi].astype(np.float16))
    pickle.dump(DUMP, open(f'{OUT}/rollout_dump.pkl', 'wb'), protocol=4); log('dump written')


# ── scoring ─────────────────────────────────────────────────────────────────
def pcc(a, b):
    a = a - a.mean(); b = b - b.mean(); d = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / d) if d > 0 else np.nan


def rowpcc(A, B):
    A = A - A.mean(1, keepdims=True); B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1) + 1e-12)


train_secs = [m for m in np.unique(mouse) if m not in HELD]
rows, grows, NM = [], [], []                                       # NM: per-niche means for rescoring (niche_means.pkl)
for start, path in ROLL:
    idx = np.where(mouse == start)[0]; S = X[idx]; c = nch[idx]; chain = idx.copy(); prev = start
    for k, sec in enumerate(path, 1):
        chain = nxt[(prev, sec)][chain]; prev = sec; assert (chain >= 0).all()
        if sec not in TARGETS: continue
        tsec = np.where(mouse == sec)[0]; Ct = X[chain]
        near = min((m for m in train_secs if m not in (start, sec)), key=lambda m: abs(secs.age[m] - secs.age[sec]))
        keep = [g for g in np.unique(c) if (c == g).sum() >= MIN and (nch[tsec] == g).sum() >= MIN]
        real = {g: X[tsec[nch[tsec] == g]].mean(0) for g in keep}
        nearm = {g: X[(mouse == near) & (nch == g)].mean(0) if ((mouse == near) & (nch == g)).sum() >= MIN else None for g in keep}
        models = [m for (st, m) in PRED if st == start and sec in PRED[(st, m)]] + ['Nearest-age section']
        for m in models:
            gr = []
            for g in keep:
                mg = c == g; s0 = S[mg].mean(0); dr = real[g] - s0
                if m == 'Nearest-age section':
                    if nearm[g] is None: continue
                    pm = nearm[g]; dc = cd = np.nan
                else:
                    pr = PRED[(start, m)][sec][mg]; pm = pr.mean(0)
                    dc = pcc(pm - s0, Ct[mg].mean(0) - s0); cd = float(np.nanmean(rowpcc(pr - S[mg], Ct[mg] - S[mg])))
                    NM.append(dict(start=start, target=sec, steps=k, model=m, niche=NICHES[g], pred=pm.astype(np.float32),
                                   start_mean=s0.astype(np.float32), real=real[g].astype(np.float32), chain=Ct[mg].mean(0).astype(np.float32)))
                gr.append(dict(start=start, target=sec, steps=k, model=m, niche=NICHES[g], n=int(mg.sum()), sec_dpcc=pcc(pm - s0, dr),
                               chain_dpcc=dc, cell_dpcc=cd, pb_rmse=float(np.sqrt(((pm - real[g]) ** 2).mean())),
                               mag_ratio=float(np.linalg.norm(pm - s0) / (np.linalg.norm(dr) + 1e-12))))
            grows += gr; Gd = pd.DataFrame(gr)
            rows.append(dict(start=start, target=sec, held_out=sec in HELD, steps=k, model=m, n_niche=len(Gd),
                             sec_dpcc=Gd.sec_dpcc.mean(), chain_dpcc=Gd.chain_dpcc.mean(), cell_dpcc=Gd.cell_dpcc.mean(),
                             pb_rmse=Gd.pb_rmse.mean(), mag_ratio=Gd.mag_ratio.median()))
Dg = pd.DataFrame(grows); Ds = pd.DataFrame(rows)
# paired test over niche groups: each model vs LR rollout on sec_dpcc
for i, r in Ds.iterrows():
    a = Dg[(Dg.start == r.start) & (Dg.target == r.target) & (Dg.model == r.model)].set_index('niche').sec_dpcc
    b = Dg[(Dg.start == r.start) & (Dg.target == r.target) & (Dg.model == 'LR rollout')].set_index('niche').sec_dpcc
    j = a.index.intersection(b.index)
    Ds.loc[i, 'vs_LRroll'] = (a[j] - b[j]).mean() if len(j) else np.nan
    Ds.loc[i, 'p'] = wilcoxon(a[j], b[j]).pvalue if r.model != 'LR rollout' and len(j) > 5 and (a[j] != b[j]).any() else np.nan
pickle.dump(NM, open(f'{OUT}/niche_means.pkl', 'wb'), protocol=4)
Dg.to_csv(f'{OUT}/rollout_groups.csv', index=False); Ds.to_csv(f'{OUT}/rollout_summary.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
for (st, tg), d in Ds.groupby(['start', 'target'], sort=False):
    print(f"\n== start {st} -> {tg} ({'held-out' if tg in HELD else 'training section'}, {d.steps.iloc[0]} steps, {d.n_niche.max()} niches)")
    print(d.drop(columns=['start', 'target', 'held_out', 'steps']).round(3).to_string(index=False))
log('DONE')
