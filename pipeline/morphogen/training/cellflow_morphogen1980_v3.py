"""Step 6 of methods/4a_02_morphogen_heldout_combinations.md: CellFlow on the deployed split (training, and inference with CF_INFER=1).
The marker-program tables contain its rows; no panel draws them.

Inputs:  the deployed train and test zarr (step 6 of methods/4a_01_morphogen_panels_design_and_split.md).
Outputs: CF_OUT_DIR (default <work>/morphogen/deployed/cellflow_morph1980_v3_ckpt)/cf_morph_gene/CellFlow.pkl;
         CF_PRED_DIR (default <work>/morphogen/deployed/results_cellflow_morph1980_v3/step000000)/morphogen_test_*_adata.h5ad.
Arguments: total iterations (50000), chunk (5000). Environment: CF_SEED, CF_BATCH, CF_INFER, CF_MAX_STEPS.
The text below is the description by the author of the script.

CellFlow baseline on the MORPHOGEN v3 task, on exactly the data the Devo arms get.

Adapted from cellflow_organoid.py. The method is unchanged; what changes is the covariate
pair and the source grouping, because the task is different:

  organoid    covariates = organ one-hot + a normalised culture day
  morphogen   covariates = the six morphogen DOSES of the cocktail

EVERY ARM MUST START FROM THE SAME ROWS. Training reads
morphogen_train_sets2_panel1980_v3.zarr and inference reads the frame 0 of
morphogen_test_sets2_panel1980_v3.zarr, which are the same zarrs the three Devo arms were
trained and scored on. The predictions are written as the same three adatas
eval_fm_morphogen.py writes, in the same row order, so score_model_arms_v3.py scores
CellFlow through the identical code path with no special case.

FOUR DESIGN DECISIONS, EACH ONE MADE TO KEEP THE COMPARISON FAIR.

1. DOSE ENCODING IS LOG, PER FACTOR, SCALED TO [0, 1]. CellFlow embeds a numeric covariate
   as a magnitude, and the raw doses span 0.2 to 1000 across the six factors, so a linear
   encoding would let RA at 1000 dominate XAV at 0.2 purely by scale. Each factor is encoded
   as log10(1 + dose) / log10(1 + that factor's largest dose), which is 0 when the factor is
   absent and 1 at its top dose. A string covariate is not an option: CellFlow crashes on
   string sample_covariates inside _check_shape (the note is in cellflow_organoid.py).

2. THE PLATE KEYS THE SOURCE DISTRIBUTION AND IS NOT A PERTURBATION COVARIATE.
   `split_covariates=["plate"]` makes CellFlow draw its source cells from the same plate as
   the target, which is the within-plate pairing the v3 zarr was built to enforce. The plate
   is deliberately NOT given as a perturbation covariate, because the Devo arms do not get a
   plate conditioning field either: they see the plate only through the frame-0 cell they
   are handed. Giving CellFlow a plate covariate would hand it information Devo does not
   have.

3. CONTROL CELLS ARE DEDUPLICATED. The training zarr samples control cells with replacement
   (800 pairs per cocktail x plate group), so the same control cell appears in many rows.
   Left as is, the source distribution would be weighted towards whichever control cells
   happened to be drawn often. The rows are deduplicated by exact value per plate.

4. NO SCALE CORRECTION IS FITTED, FOR CELLFLOW OR FOR ANY ARM. The Devo arms under-predict
   the response magnitude by about 1.8 times at step 45,000, and a scalar fitted on training
   cocktails would hide that. Whether a model gets the magnitude right is part of what the
   panel measures, so every arm is scored as it comes out.

5. THE ODE SOLVE RUNS TO THE LIBRARY DEFAULT STEP BUDGET AND ITS CONVERGENCE IS CHECKED.
   See the comment on MAX_STEPS below. A truncated solve costs this arm its whole result and
   produces no error, so after inference a sample of groups is re-solved at twice the budget
   and the run stops if the two disagree by more than 5 percent.

Usage
  train:  python cellflow_morphogen1980_v3.py <TOTAL> <CHUNK>
  infer:  CF_INFER=1 python cellflow_morphogen1980_v3.py
Needs the `cellflow` conda environment; `devo-env` has no cellflow module.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import anndata as ad
import zarr

REPO = MP.R2
DATA = MP.DS
TRAIN_Z = f"{DATA}/devo_pretraining_sets/morphogen_train_sets2_panel1980_v3.zarr"
TEST_Z = f"{DATA}/devo_testsets/morphogen_test_sets2_panel1980_v3.zarr"
OUT_DIR = os.environ.get("CF_OUT_DIR", f"{REPO}/cellflow_morph1980_v3_ckpt")
PRED_DIR = os.environ.get("CF_PRED_DIR", f"{REPO}/results_cellflow_morph1980_v3/step000000")
CKPT_DIR = f"{OUT_DIR}/cf_morph_gene"
CKPT = f"{CKPT_DIR}/CellFlow.pkl"

TOTAL = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
CHUNK = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
BATCH = int(os.environ.get("CF_BATCH", 1024))
SEED = int(os.environ.get("CF_SEED", "0"))
# 4096 IS THE diffrax DEFAULT AND IT HAS TO BE. CellFlow integrates its flow with an
# ADAPTIVE Tsit5 solver under a PID step size controller at rtol = atol = 1e-5
# (cellflow/solvers/_otfm.py:231-233), so the number of steps the solve needs is not
# something the caller can guess. A value of 20 truncates the integration: diffrax flags the
# solve `max_steps_reached` (diffrax/_integrate.py:883) and `throw=False` then returns the
# half-integrated state with no error at all. Measured on 8 held-out groups with the trained
# checkpoint, as the ratio of the predicted response norm to the true response norm over the
# top 50 genes:
#
#     max_steps     20   ->  0.033      max_steps    256   ->  0.537
#     max_steps   4096   ->  0.595
MAX_STEPS = int(os.environ.get("CF_MAX_STEPS", "4096"))
# How many groups the convergence check below re-solves at twice MAX_STEPS. The check
# never looks at the ground truth, so it cannot leak the test set into a setting.
CONV_GROUPS = int(os.environ.get("CF_CONV_GROUPS", "8"))
CONV_TOL = float(os.environ.get("CF_CONV_TOL", "0.05"))
FACTORS = ["BMP4", "CHIR", "FGF8", "RA", "SHH", "XAV"]
_ARCH = dict(condition_embedding_dim=256, hidden_dims=(1024, 1024),
             decoder_dims=(1024, 1024))


def parse_doses(cond):
    out = {f: 0.0 for f in FACTORS}
    for part in str(cond).split("+"):
        m = re.match(r"([A-Za-z0-9]+)_([\d.]+)", part)
        if m and m.group(1) in out:
            out[m.group(1)] = float(m.group(2))
    return out


def dose_scaler(conds):
    """log10(1+dose) / log10(1+max dose), per factor. See decision 1 in the docstring."""
    mx = {f: 0.0 for f in FACTORS}
    for c in conds:
        d = parse_doses(c)
        for f in FACTORS:
            mx[f] = max(mx[f], d[f])
    denom = {f: np.log10(1.0 + mx[f]) for f in FACTORS}
    assert all(v > 0 for v in denom.values()), f"a factor has no non-zero dose: {mx}"
    print("  dose scaling, per factor, log10(1+dose) / log10(1+max):")
    for f in FACTORS:
        print(f"    {f:<5s} max {mx[f]:g}")

    def enc(cond):
        d = parse_doses(cond)
        return {f"d_{f}": np.float32(np.log10(1.0 + d[f]) / denom[f]) for f in FACTORS}
    return enc


def read_zarr(path):
    z = zarr.open(path, mode="r")
    v = np.asarray(z["video"][:], dtype=np.float32)
    gf = np.char.decode(z["growth_factor"][:], "utf-8")
    pl = np.char.decode(z["real_cell_type"][:], "utf-8")
    assert (pl[:, 0] == pl[:, 1]).all(), f"{path}: a pair crosses two plates"
    return v, gf, pl


def build_adata():
    v, gf, pl = read_zarr(TRAIN_Z)
    enc = dose_scaler(sorted(set(gf[:, 1].tolist())))
    Xs, obs_rows = [], []

    # source: the control cells of each plate, deduplicated (decision 3)
    for p in sorted(set(pl[:, 0].tolist())):
        m = pl[:, 0] == p
        src = np.unique(v[m, 0, :], axis=0)
        Xs.append(src)
        z = {f"d_{f}": np.float32(0.0) for f in FACTORS}
        obs_rows.append(pd.DataFrame(dict(control=True, plate=p, **z),
                                     index=[f"c_{p}_{i}" for i in range(len(src))]))
        print(f"  plate {p}: {int(m.sum())} control rows -> {len(src)} distinct", flush=True)

    # targets: the treated cells, one group per (cocktail x plate)
    n_grp = 0
    for (cc, p), idx in pd.DataFrame({"c": gf[:, 1], "p": pl[:, 1]}).groupby(["c", "p"]).groups.items():
        idx = np.asarray(idx)
        tgt = v[idx, 1, :]
        Xs.append(tgt)
        obs_rows.append(pd.DataFrame(dict(control=False, plate=p, **enc(cc)),
                                     index=[f"t_{n_grp}_{i}" for i in range(len(tgt))]))
        n_grp += 1
    X = np.vstack(Xs)
    obs = pd.concat(obs_rows)
    adata = ad.AnnData(X=X.astype(np.float32), obs=obs)
    print(f"train adata {adata.shape} | {n_grp} (cocktail x plate) targets | "
          f"control rows {int(obs.control.sum())}", flush=True)
    return adata


def perturbation_covariates():
    return {f"d{f[:2]}": [f"d_{f}"] for f in FACTORS}


def train():
    import jax
    print("JAX:", jax.devices(), flush=True)
    import cellflow
    adata = build_adata()
    cf = cellflow.model.CellFlow(adata, solver="otfm")
    cf.prepare_data(sample_rep="X", control_key="control",
                    perturbation_covariates=perturbation_covariates(),
                    split_covariates=["plate"])
    cf.prepare_model(**_ARCH, seed=SEED)
    os.makedirs(CKPT_DIR, exist_ok=True)
    done, t0 = 0, time.time()
    while done < TOTAL:
        n = min(CHUNK, TOTAL - done)
        cf.train(num_iterations=n, batch_size=BATCH)
        done += n
        print(f"{done},{time.time() - t0:.0f}s", flush=True)
        cf.save(CKPT_DIR, overwrite=True)
    print(f"saved {CKPT}", flush=True)


def infer():
    import cellflow
    cf = cellflow.model.CellFlow.load(CKPT)
    v, gf, pl = read_zarr(TEST_Z)
    enc = dose_scaler(sorted(set(np.char.decode(
        zarr.open(TRAIN_Z, mode="r")["growth_factor"][:], "utf-8")[:, 1].tolist())))
    gen = np.zeros_like(v[:, 1, :])
    groups = pd.DataFrame({"c": gf[:, 1], "p": pl[:, 1]}).groupby(["c", "p"]).groups
    for n, ((cc, p), idx) in enumerate(groups.items()):
        idx = np.asarray(idx)
        src = v[idx, 0, :]
        obs = pd.DataFrame(dict(control=True, plate=p, **enc(cc)),
                           index=[str(i) for i in range(len(src))])
        sad = ad.AnnData(X=src.astype(np.float32), obs=obs)
        pred = cf.predict(sad, sample_rep="X", covariate_data=sad.obs,
                          max_steps=MAX_STEPS, throw=False)
        gen[idx] = next(iter(pred.values())).astype(np.float32)
        if n % 20 == 0:
            print(f"  {n}/{len(groups)} groups", flush=True)
    # CONVERGENCE CHECK. A truncated solve is silent, so it is tested rather than trusted:
    # a sample of groups is re-solved at twice MAX_STEPS and the two predictions must agree.
    # Only the predictions are compared, never the measured response, so this cannot tune a
    # setting on the test set. At the old MAX_STEPS of 20 this check fails by a wide margin.
    rng = np.random.default_rng(0)
    gl = list(groups.items())
    worst = 0.0
    for (cc, p), idx in [gl[i] for i in rng.choice(len(gl), min(CONV_GROUPS, len(gl)),
                                                   replace=False)]:
        idx = np.asarray(idx)
        src = v[idx, 0, :]
        obs = pd.DataFrame(dict(control=True, plate=p, **enc(cc)),
                           index=[str(i) for i in range(len(src))])
        sad = ad.AnnData(X=src.astype(np.float32), obs=obs)
        ref = next(iter(cf.predict(sad, sample_rep="X", covariate_data=sad.obs,
                                   max_steps=2 * MAX_STEPS, throw=False).values()))
        a = gen[idx].mean(0) - src.mean(0)
        b = np.asarray(ref, dtype=np.float32).mean(0) - src.mean(0)
        d = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-9))
        worst = max(worst, d)
    print(f"convergence check: worst relative change from {MAX_STEPS} to {2 * MAX_STEPS} "
          f"steps is {worst:.4f} over {min(CONV_GROUPS, len(gl))} groups", flush=True)
    if worst > CONV_TOL:
        raise SystemExit(
            f"ODE SOLVE HAS NOT CONVERGED: doubling max_steps from {MAX_STEPS} to "
            f"{2 * MAX_STEPS} moves the predicted response by {worst:.1%}, above the "
            f"{CONV_TOL:.0%} tolerance. Raise CF_MAX_STEPS. Writing these predictions "
            f"would repeat the error where max_steps=20 gave 3% of the true "
            f"response magnitude and the arm scored below the copy-control null.")

    # the same three files eval_fm_morphogen.py writes, in the same row order, so the
    # scoring script needs no special case for this arm
    os.makedirs(PRED_DIR, exist_ok=True)
    o = pd.DataFrame({"condition": gf[:, 1], "real_cell_type": pl[:, 1]})
    oc = pd.DataFrame({"condition": gf[:, 0], "real_cell_type": pl[:, 0]})
    ad.AnnData(X=gen, obs=o.copy()).write(f"{PRED_DIR}/morphogen_test_generated_adata.h5ad")
    ad.AnnData(X=v[:, 1, :], obs=o.copy()).write(f"{PRED_DIR}/morphogen_test_true_adata.h5ad")
    ad.AnnData(X=v[:, 0, :], obs=oc).write(f"{PRED_DIR}/morphogen_test_ctrl_adata.h5ad")
    print(f"wrote three adatas to {PRED_DIR}, {gen.shape}", flush=True)


if __name__ == "__main__":
    (infer if os.environ.get("CF_INFER", "0") == "1" else train)()
