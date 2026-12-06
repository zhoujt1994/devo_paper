#!/usr/bin/env python
"""CellFlow one-step inference on the five zebrafish test pairs (Tasks 2 and 6) and on the E12.5 seed cells of
Tasks 3 and 4.

Usage   python cellflow_t3b_infer.py <gene|pca|vae> <t3b|zebra>
          zebra : the five held-out zebrafish targets; source = frame 0 of each evaluation zarr (2,500 cells)
          t3b   : the 12,000 real E12.5 seed cells (12 cell types, balanced) -> E13.5, the same seed cells as Devo
Env     CF_CKPT_DIR, CF_PRED_PREFIX   checkpoint = <CF_CKPT_DIR>/<CF_PRED_PREFIX>_CellFlow.pkl
        CF_OUT_TAG                    tag of the prediction files (benchmark: cf_<space>_alnu_s<seed>_it180000)
        CF_NO_CLIP=1                  no clip of the decoded values at 0 (benchmark setting)
        BASE_SHARED_U, BASE_SRC_COND  conditioning, as in training (benchmark: 1 and 0)
        CF_BALANCED, CF_MAXC          pool of the PCA refit (benchmark: CF_BALANCED=1, so 20,000 rows per species and frame)
        CF_VAEPARAMS                  VAE parameters and scaler used for vae
        CF_LATENT_OWN=1               use the PCA basis (CF_BASIS) and the VAE parameters (CF_VAEPARAMS) that the training
                                      run of the checkpoint wrote, through lib/cf_projection.py. The launcher sets it
                                      by default (CF_LATENT=own); the tables of this repository come from this setting.
        CF_MAX_STEPS                  maximum number of solver steps (default 4096)
Inputs  work/embryo/scores/ref/test_zarrs/zebrafish_<src>_<tgt>_unknown.zarr (zebra);
        work/embryo/scores/t34/seed_t34_e125_exact.npz (t3b); the checkpoint; the training zarr (pca refit)
Outputs zebra : work/baselines/predictions/cellflow/pred_<CF_OUT_TAG>_zebra_<tgt>_unknown.npy  [2500, 1925]
        t3b   : work/baselines/predictions/cellflow/t34/pred_<CF_OUT_TAG>_tde125_E13.5_unknown.npy  [12000, 1925]
Step    3 of methods/2_09_baselines_cellflow.md (launched by inference/run_cf_benchmark_infer.sh).

With CF_LATENT_OWN unset the script takes a legacy path: the PCA basis is refit here on a capped pool of the training
zarr (20,000 trajectory rows per species and frame), which is not the basis of the checkpoint. The walk-through does
not use this path.
"""
import os, sys, numpy as np, pandas as pd, anndata as ad
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths
from baseline_data import load_otv4_species_frames, stage_time

SPACE = sys.argv[1] if len(sys.argv) > 1 else "gene"
MODE  = sys.argv[2] if len(sys.argv) > 2 else "t3b"
# CF_NO_CLIP=1 removes the clip of the decoded values at 0. The gene-space model is never clipped, so with the
# switch the three spaces are emitted on the same support. Same name as in lib/cf_projection.py.
_NO_CLIP_DEC = os.environ.get("CF_NO_CLIP", "0").strip() == "1"
_clip0 = (lambda A: A) if _NO_CLIP_DEC else (lambda A: __import__("numpy").clip(A, 0, None))

SEED_NPZ = str(bpaths.T34_DIR / "seed_t34_e125_exact.npz")
# The checkpoint and the output tag are named by the caller, so that every task reads the same checkpoint.
_CKDIR = os.environ["CF_CKPT_DIR"]
PREFIX = os.environ["CF_PRED_PREFIX"]
_TAG = os.environ["CF_OUT_TAG"]
OUT = str(bpaths.pred_dir("cellflow", "t34") / f"pred_{_TAG}_tde125_E13.5_unknown.npy")

def tnorm(sp, t):
    """Developmental time of the condition, from baseline_cond (the module that training uses)."""
    import baseline_cond as _BCT
    return _BCT.u_of(sp, t)
def tnorm_mouse(t): return tnorm("mouse", t)

import cellflow
cf = cellflow.model.CellFlow.load(f"{_CKDIR}/{PREFIX}_CellFlow.pkl")
print(f"loaded {PREFIX}", flush=True)

z = np.load(SEED_NPZ, allow_pickle=True)
src = np.asarray(z["seed_expr"], dtype=np.float32)          # 12k real E12.5 cells, 1925 genes
print(f"seed cells {src.shape} (balanced 12 cell types)", flush=True)

if os.environ.get("CF_LATENT_OWN", "0").strip() == "1" and SPACE != "gene":
    # consistent variant: the projection that the training run of this checkpoint wrote
    from cf_projection import _projection
    enc, dec, rep = _projection(SPACE)
    Xin = enc(src)
elif SPACE == "pca":
    from sklearn.decomposition import PCA
    Xs = []
    _bal = os.environ.get("CF_BALANCED", "0") == "1"
    _mx = int(os.environ.get("CF_MAXC", 20000 if _bal else 2000))
    for sp in ["mouse", "zebrafish", "human"]:
        for fr in load_otv4_species_frames(sp, _mx, alltime=True):
            Xs.append(fr["X"])
    Xg = np.vstack(Xs).astype(np.float32)
    mean = Xg.mean(0, keepdims=True).astype(np.float32)
    pca = PCA(n_components=100, random_state=0).fit(Xg - mean)   # centred, tutorial-style
    enc = lambda X: pca.transform(X - mean).astype(np.float32)
    dec = lambda Z: _clip0(pca.inverse_transform(Z) + mean).astype(np.float32)
    rep, Xin = "X_pca", enc(src)
elif SPACE == "vae":
    # rebuild the VAE latent from stored encoder / decoder parameters and scaler
    import pickle, jax, jax.numpy as jnp
    import cellflow_vae_defs as VD          # model class shared with the training script
    print(f"[projection] VAE params <- {os.environ['CF_VAEPARAMS']}", flush=True)
    with open(os.environ["CF_VAEPARAMS"], "rb") as f:
        st = pickle.load(f)
    model = VD.make_model(st["lat"])
    mu_, sc_ = st["scaler_mean"], st["scaler_scale"]
    def enc(X):
        xs = ((X.astype(np.float32) - mu_) / sc_).astype(np.float32)
        m, _ = model.apply({"params": st["params"]}, jnp.asarray(xs), method=model.encode)
        return np.asarray(m, dtype=np.float32)
    def dec(Z):
        xs = np.asarray(model.apply({"params": st["params"]}, jnp.asarray(Z), method=model.decode))
        return _clip0(xs * sc_ + mu_).astype(np.float32)
    rep, Xin = "X_vae", enc(src)
else:
    enc = dec = lambda A: A
    rep, Xin = "X", src

def _zsrc_hpf(zarr_name):
    """SOURCE hpf out of a zebrafish pair zarr name, e.g. zebrafish_hpf4.3_hpf4.8 -> 4.3.

    Read from the NAME's middle field rather than re-derived from a stage table: the pair list is
    the authority for which source each target came from, and a second mapping is how the two
    drift apart.
    """
    return float(zarr_name.split("_")[1].replace("hpf", ""))


if MODE == "zebra":
    import zarr as _zarr
    TZD = str(bpaths.TEST_ZARR)
    EP = str(bpaths.pred_dir("cellflow"))
    TAGZ = _TAG
    # The source stage is carried explicitly, so that a model conditioned on the source (BASE_SRC_COND=1) can be
    # given source_time and delta_time.
    _SRC_COND_Z = os.environ.get("BASE_SRC_COND", "0").strip() == "1"
    ZHELD = [("hpf4.8", "zebrafish_hpf4.3_hpf4.8"), ("hpf7", "zebrafish_hpf6_hpf7"),
             ("hpf8", "zebrafish_hpf7_hpf8"), ("hpf11", "zebrafish_hpf10_hpf11"),
             ("hpf12", "zebrafish_hpf11_hpf12")]
    for _tgt, _zn in ZHELD:
        zz = _zarr.open(f"{TZD}/{_zn}_unknown.zarr", mode="r")
        _src = np.asarray(zz["video"][:, 0, :], dtype=np.float32)
        Xz = enc(_src)
        za = ad.AnnData(X=Xz, obs=pd.DataFrame(
            {"control": True, "target_time": np.float32(tnorm("zebrafish", float(_tgt.replace("hpf", "")))),
             **({"source_time": np.float32(tnorm("zebrafish", _zsrc_hpf(_zn))),
                 "delta_time": np.float32(tnorm("zebrafish", float(_tgt.replace("hpf", "")))
                                          - tnorm("zebrafish", _zsrc_hpf(_zn)))}
                if _SRC_COND_Z else {}),
             "sp_mouse": np.float32(0.0), "sp_zebra": np.float32(1.0), "sp_human": np.float32(0.0),
             "species": "zebrafish", "split": "zebra_0"},
            index=[str(i) for i in range(len(Xz))]))
        if rep != "X":
            za.obsm[rep] = Xz
        Pz = next(iter(cf.predict(za, sample_rep=rep, covariate_data=za.obs,
                                  max_steps=int(os.environ.get("CF_MAX_STEPS", 4096)), throw=True).values())).astype(np.float32)
        Pz = dec(Pz)
        np.save(f"{EP}/pred_{TAGZ}_zebra_{_tgt}_unknown.npy", Pz)
        print(f"saved ZEBRA {_tgt} {Pz.shape}", flush=True)
    raise SystemExit(0)

tt = np.float32(tnorm_mouse(stage_time("E13.5")))
sad = ad.AnnData(X=Xin, obs=pd.DataFrame(
    {"control": True, "target_time": tt, "sp_mouse": np.float32(1.0),
     "sp_zebra": np.float32(0.0), "sp_human": np.float32(0.0),
     "species": "mouse", "split": "mouse_0"},
    index=[str(i) for i in range(len(Xin))]))
if rep != "X":
    sad.obsm[rep] = Xin

pred = cf.predict(sad, sample_rep=rep, covariate_data=sad.obs, max_steps=int(os.environ.get("CF_MAX_STEPS", 4096)), throw=True)
P = next(iter(pred.values())).astype(np.float32)
P = dec(P)
np.save(OUT, P)
print(f"saved {OUT}  shape={P.shape}", flush=True)
# Solver limit: `predict` runs the adaptive ODE solve with CF_MAX_STEPS (default 4096, the default of diffrax) and throw=True, so that a
# solve that does not finish raises an error. A small max_steps with throw=False returns the state of an unfinished solve without any error.
