"""Perturbation check of the fate attributions: top attributed source genes are changed in the input and the shift of the
predicted fate of Devo is measured (Figure S6; step 2 of methods/2_16_fate_attribution.md).

For one branch (source cell type -> fate A or B) and one seed, on the cells and the noise draws of fate_ig.py:
  gene sets   the PK genes with the largest IG importance (mean of the three seeds) that are NOT readout genes, the PK top
              readout genes, and PR random non-readout genes with matched expression (control)
  change      x_g -> x_g + 1 s.d. (up) or max(x_g - 1 s.d., 0) (down), s.d. over the source cells of the branch; and a combined
              change of all top non-readout genes toward A (A genes up, B genes down) and toward B
  readout     predicted fate score with the changed genes REMOVED from the readout (w_g = 0), so that a gene cannot move the
              score by being a fate marker itself; reported as a fraction of the real A-B score gap (1 = a full switch of fate)

    python fate_perturb.py BRANCH SEED     BRANCH in splM8.0, cle8.0, nc8.55, ps7.25; environment PK (default 10), PR (default 30)

Inputs (S6 = eval_paths.SCORES/s6)
  S6/fate/<BRANCH>/ig_s<seed>.npz, S6/fate/<BRANCH>/genes_s{42,1,2}.csv, S6/ct_frames_<t>.npy   (fate_ig.py, all three seeds)
  checkpoint, zarr store and conditioning tables as in fate_ig.py
Outputs
  S6/fate/<BRANCH>/perturb_s<seed>.csv        d_up, d_down per gene
  S6/fate/<BRANCH>/perturb_comb_s<seed>.json  combined change toward A and toward B
Needs one GPU and PYTHONPATH=$DEVO_PKG (launcher run_fate_attribution.sh).
"""
import os, sys, time, json, warnings
warnings.filterwarnings('ignore')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scoring'))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'organoid_disease' / 'modules'))
import eval_paths as P
import manifest as MF
import disease_common as C     # setup_env, build_model, Cond, GENES (shared with pipeline/organoid_disease/)
BRANCHES = {
    'splM8.0': ('embryonic day 8', 'embryonic day 8.25', 'splanchnic mesoderm', 'second heart field', 'first heart field'),
    'cle8.0': ('embryonic day 8', 'embryonic day 8.25', 'caudal lateral epiblast', 'neuromesodermal progenitors', 'spinal cord'),
    'nc8.55': ('embryonic day 8.55', 'embryonic day 9.5', 'neural crest', 'neural crest (pns glia)', 'osteoblast progenitors b'),
    'ps7.25': ('embryonic day 7.25', 'embryonic day 7.5', 'primitive streak and adjacent ectoderm', 'rostral neuroectoderm', 'nascent mesoderm'),
}
TAG, SEED = sys.argv[1], sys.argv[2]; S0, S1, SRC, FA, FB = BRANCHES[TAG]
PK = int(os.environ.get('PK', '10')); PR = int(os.environ.get('PR', '30')); NST = 20; BS = 200
_MODEL = MF.BY_NAME[f'v2u_hoct_symdrop_latae200r5_s{SEED}']
S6 = P.SCORES / 's6'
# latent variables of the model from the manifest (DEVO_LATENT=ae, DEVO_LATENT_K=200, DEVO_LATENT_BASIS); u only; tables of all stages
C.setup_env({**_MODEL['env'], 'DEVO_NO_TEXT_EMBED': '1', 'DEVO_STAGE_EMBED_PATH': f'{P.EMBED}/GPT_embeddings_stage_alltime.tsv'},
            stage_u_path=f'{P.EMBED}/stage_U_label_v2_alltime.tsv')
import numpy as np, pandas as pd, torch, zarr
from devo.latent import get_codec
t0 = time.time(); log = lambda m: print(f'[{time.time() - t0:6.0f}s] {m}', flush=True)
RD = f'{S6}/fate/{TAG}'
GENES = [str(g).upper() for g in np.load(C.GENES, allow_pickle=True)]; G = len(GENES); gi = {g: i for i, g in enumerate(GENES)}
q = np.load(f'{RD}/ig_s{SEED}.npz'); X = q['X'].astype(np.float32); w0 = q['w'].astype(np.float32); N = len(X)
# real A - B score gap on the readout (for scaling)
z = zarr.open(f'{P.ZARR}/devo_mouse_ot_alltime_data.zarr', mode='r')
ST = [s.decode() for s in z['stage'][0]]; t = ST.index(S0); CT = np.load(f'{S6}/ct_frames_{t}.npy')
rng = np.random.RandomState(0); pick = lambda r: np.sort(rng.choice(r, min(len(r), 3000), replace=False))
XA = z['video'].get_orthogonal_selection((pick(np.where(CT[:, 1] == FA)[0]), t + 1, slice(None))).astype(np.float32)
XB = z['video'].get_orthogonal_selection((pick(np.where(CT[:, 1] == FB)[0]), t + 1, slice(None))).astype(np.float32)

# gene sets from the seed-mean IG table
D = [pd.read_csv(f'{RD}/genes_s{s}.csv').set_index('gene') for s in ['42', '1', '2']]
m = sum(d[['IG_imp', 'IG_signed']] for d in D) / 3; m['readout'] = D[0].in_readout; m['src_mean'] = D[0].src_mean
m = m.sort_values('IG_imp', ascending=False)
top_non = list(m[~m.readout].index[:PK]); top_ro = list(m[m.readout].index[:PK])
pool = m[~m.readout].iloc[100:]; lo, hi = m.loc[top_non, 'src_mean'].quantile([.1, .9])
pool = pool[(pool.src_mean >= lo) & (pool.src_mean <= hi)]
rand = list(pool.sample(min(PR, len(pool)), random_state=0).index)
sd = X.std(0)

dev = torch.device('cuda')
net, diffusion = C.build_model(_MODEL['ckpt']); net.eval()
codec = get_codec(net); wrapped = diffusion._wrap_model(net); nT = diffusion.num_timesteps; cond = C.Cond(species='mouse')
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)
st = lambda s: s.replace('embryonic day 8.55', 'embryonic day 8.5b')


@torch.no_grad()
def predict(Xin):
    out = []
    for s in range(0, N, BS):
        b = slice(s, min(s + BS, N)); n = b.stop - b.start
        kw = cond.pair(n=n, src_stage=st(S0), tgt_stage=st(S1), src_disease='healthy', tgt_disease='healthy', src_gf='unknown', tgt_gf='unknown')
        gen = torch.Generator(device=dev); gen.manual_seed(1000 + s); y = torch.randn(n, 200, device=dev, generator=gen)
        zs = codec.encode(T(Xin[b])); dt = 1.0 / NST
        for k in range(NST):
            ts = torch.full((n,), int(round(k * dt * (nT - 1))), dtype=torch.long, device=dev)
            v = wrapped(zs, y, ts, **kw); y = y + dt * v[:, :200]
        out.append(codec.decode(y).cpu().numpy())
    return np.concatenate(out)


Y0 = predict(X)


def shift(genes, sign):      # sign: dict gene -> +1/-1
    Xp = X.copy(); idx = [gi[g] for g in genes]
    for g, i in zip(genes, idx):
        Xp[:, i] = np.maximum(Xp[:, i] + sign[g] * sd[i], 0)
    w = w0.copy(); w[idx] = 0; gap = float((XA @ w).mean() - (XB @ w).mean())
    return float(((predict(Xp) - Y0) @ w).mean() / gap)


rows = []
for kind, genes in [('top_nonreadout', top_non), ('top_readout', top_ro), ('random', rand)]:
    for g in genes:
        up, dn = shift([g], {g: 1}), shift([g], {g: -1})
        rows.append(dict(branch=TAG, seed=SEED, kind=kind, gene=g, ig_signed=float(m.loc[g, 'IG_signed']), ig_imp=float(m.loc[g, 'IG_imp']),
                         d_up=up, d_down=dn))
    log(f'{kind}: {len(genes)} genes done')
dirA = {g: (1 if m.loc[g, 'IG_signed'] > 0 else -1) for g in top_non}
comb = dict(branch=TAG, seed=SEED, push_toA=shift(top_non, dirA), push_toB=shift(top_non, {g: -s for g, s in dirA.items()}))
R = pd.DataFrame(rows); R.to_csv(f'{RD}/perturb_s{SEED}.csv', index=False); json.dump(comb, open(f'{RD}/perturb_comb_s{SEED}.json', 'w'))
R['effect'] = R.d_up - R.d_down
for k, g in R.groupby('kind'):
    agree = (np.sign(g.effect) == np.sign(g.ig_signed)).mean()
    log(f'{k:15s} median |up-down| {g.effect.abs().median():.4f}  sign agrees with IG {agree:.2f}')
log(f'combined push of {len(top_non)} top non-readout genes: toward A {comb["push_toA"]:+.3f}, toward B {comb["push_toB"]:+.3f} (fraction of real A-B gap)')
