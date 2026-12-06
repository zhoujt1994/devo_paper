"""Step 5 of methods/5_01_aging_atlas_registration_pairs.md: training pairs that match the cell type only (the brain region is never used).

For every training transition of step 4 of methods/5_01_*.md (same registrations), each source cell gets a target cell of the same cell type by one of
three rules: fwd = nearest registered target cell; rand = random target cell, every target used evenly; ot50 = balanced entropic
optimal transport on registered coordinates within the cell type (cost d^2 / (2 R^2) with R = 50 um, uniform marginals, at most
1,500 Sinkhorn iterations, tolerance 2e-3), rounded to one target per source with a capacity cap so that every target is used
floor or ceil(n_source / n_target) times (Gumbel noise; numpy and torch seeds 0). Test pairs and all other files are those of
step 4 of methods/5_01_*.md. ot50 is the pairing of the models of the paper; fwd and rand are the comparison arms of Figure S13B to D; the fwd store is
also the root that inference and scoring read. Needs a GPU (torch).

Command  DEVO_CT_SRC=$DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd DEVO_CT_PREFIX=aging_h5ct python 143_aging_ctonly_stores.py fwd rand ot50
Input    $DEVO_PAPER_WORK/aging/datasets/aging_h5_fwd/   (step 4 of methods/5_01_*.md)
Output   $DEVO_PAPER_WORK/aging/datasets/aging_h5ct_{fwd,rand,ot50}/{train_*.npy, train_pairs.parquet, pairs.parquet, meta.json};
         every other file is linked from step 4 of methods/5_01_*.md
"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA as _DATA, WORK as _WORK
WORK = str(_WORK / "aging")   # run directory of the aging chain: datasets/, results/, tables/, <run>/
import os, sys, json, time
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np, pandas as pd, torch
from scipy.spatial import cKDTree

SRC = os.environ.get('DEVO_CT_SRC', f'{WORK}/datasets/aging_rawxy_ctreg'); PROJ = f'{WORK}/datasets'
PREFIX = os.environ.get('DEVO_CT_PREFIX', 'aging_ctonly')                 # aging_h5ct with DEVO_CT_SRC=.../aging_h5_fwd (early held-out split)
t0 = time.time(); log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True); dev = 'cuda'
meta = json.load(open(f'{SRC}/meta.json')); M = pd.read_parquet(f'{SRC}/meta.parquet')
mouse = M.mouse_id.astype(str).values; ct = M.celltype.values.astype(str); niche = M.niche.values.astype(str); XY = np.load(f'{SRC}/xy.npy')
REG = pd.read_csv(f'{SRC}/registration.csv'); REG['src'] = REG.src.astype(str); REG['tgt'] = REG.tgt.astype(str)
P = pd.read_parquet(f'{SRC}/pairs.parquet'); P['src'] = P.src.astype(str); P['tgt'] = P.tgt.astype(str); TR = P[P.split == 'train']


def ot_draw(z, y, r, gen, iters=1500, tol=2e-3):                       # as 138
    Z = torch.as_tensor(z, device=dev, dtype=torch.float32); Y = torch.as_tensor(y, device=dev, dtype=torch.float32)
    C = torch.cdist(Z, Y).pow_(2).div_(2 * r * r); ns, nt = C.shape; la, lb = -np.log(ns), -np.log(nt)
    f = torch.zeros(ns, device=dev); g = torch.zeros(nt, device=dev)
    for it in range(iters):
        f = la - torch.logsumexp(g[None, :] - C, 1); g = lb - torch.logsumexp(f[:, None] - C, 0)
        if it % 25 == 0 and (torch.logsumexp(f[:, None] + g[None, :] - C, 1) - la).exp().sub(1).abs().max().item() < tol: break
    S = g[None, :] - C; del C
    S -= torch.log(-torch.log(torch.rand(S.shape, device=dev, generator=gen).clamp_(1e-20, 1)))
    cap = torch.full((nt,), ns // nt, device=dev, dtype=torch.long); cap[torch.randperm(nt, device=dev, generator=gen)[:ns % nt]] += 1
    j = torch.full((ns,), -1, dtype=torch.long, device=dev)
    while (j < 0).any():
        U = torch.where(j < 0)[0]; Su = S[U]; Su[:, cap == 0] = -float('inf')
        sc, pr = Su.max(1); o = torch.argsort(-sc); o = o[torch.argsort(pr[o], stable=True)]
        ps = pr[o]; rank = torch.arange(len(ps), device=dev) - torch.searchsorted(ps, ps, side='left')
        acc = rank < cap[ps]; j[U[o[acc]]] = ps[acc]; cap -= torch.bincount(ps[acc], minlength=nt)
    return j.cpu().numpy()


for kind in sys.argv[1:]:
    tag = f'{PREFIX}_{kind}'; ROOT = f'{PROJ}/{tag}'; os.makedirs(ROOT, exist_ok=True)
    for f in os.listdir(SRC):
        if (f.startswith('test_') or not f.startswith('train_')) and f not in ('meta.json', 'pairs.parquet') and not os.path.lexists(f'{ROOT}/{f}'):
            os.symlink(os.path.realpath(f'{SRC}/{f}'), f'{ROOT}/{f}')
    rng = np.random.RandomState(0); gen = torch.Generator(device=dev); gen.manual_seed(0); out, st = [], []
    for (s, t), g in TR.groupby(['src', 'tgt'], sort=False):
        r_ = REG[(REG.src == s) & (REG.tgt == t)].iloc[0]; A = np.array([[r_.A00, r_.A01], [r_.A10, r_.A11]]); tt = np.array([r_.t0, r_.t1])
        a = g.i0.values; b = np.where(mouse == t)[0]; z = XY[a] @ A.T + tt; j = np.full(len(a), -1, np.int64)
        for c in np.unique(ct[a]):
            ma = np.where(ct[a] == c)[0]; bb = b[ct[b] == c]
            if len(bb) == 0: raise SystemExit(f'{s}->{t}: no {c} in target')
            if kind == 'fwd': j[ma] = bb[cKDTree(XY[bb]).query(z[ma])[1]]
            elif kind == 'rand': perm = rng.permutation(bb); j[ma[rng.permutation(len(ma))]] = perm[np.arange(len(ma)) % len(bb)]
            else: j[ma] = bb[ot_draw(z[ma], XY[bb], float(kind[2:]), gen)]
        assert (j >= 0).all() and (ct[a] == ct[j]).all()
        g = g.copy(); g['i1'] = j; g['ct1'] = [meta['celltypes'].index(x) for x in niche[j]]; out.append(g)
        st.append(dict(tr=f'{s}->{t}', same_region=(niche[a] == niche[j]).mean(), dist=np.median(np.linalg.norm(z - XY[j], axis=1)), used=len(np.unique(j)) / len(b)))
        log(f"{kind} {s}->{t}: same region {st[-1]['same_region']:.3f}, median dist {st[-1]['dist']:.0f} um, targets used {st[-1]['used']:.2f}")
    tr = pd.concat(out)
    for c in ('i0', 'i1', 's0', 's1', 'ct0', 'ct1'): np.save(f'{ROOT}/train_{c}.npy', tr[c].values.astype(np.int64 if c[0] == 'i' else np.int32))
    tr.to_parquet(f'{ROOT}/train_pairs.parquet', index=False)
    pd.concat([tr, P[P.split == 'test']], ignore_index=True).to_parquet(f'{ROOT}/pairs.parquet', index=False)
    m2 = dict(meta); m2.update(pairing=f'ctonly_{kind}_train__rawxy_ctreg_test'); json.dump(m2, open(f'{ROOT}/meta.json', 'w'), indent=1)
    S = pd.DataFrame(st); log(f"== {kind}: same region {S.same_region.mean():.3f}, median dist {S.dist.median():.0f} um, targets used {S.used.mean():.2f}")
