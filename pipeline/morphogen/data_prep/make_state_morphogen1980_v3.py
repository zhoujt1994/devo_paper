"""Training data of STATE for one split (called by the STATE launchers, step 5 of methods/4a_02_morphogen_heldout_combinations.md, step 4 of methods/4a_03_morphogen_background_transfer.md, step 4 of methods/4a_04_morphogen_cross_validation.md, step 5 of methods/4a_06_morphogen_heldout_dose.md).

Inputs:  the training zarr STATE_TRAIN_Z and the test zarr STATE_TEST_Z of the split.
Outputs: STATE_OUT/data/dev.h5ad, STATE_OUT/pert_features.pt, STATE_OUT/config.toml.
The text below is the description by the author of the script.

Build the STATE training data for the MORPHOGEN v3 baseline.

Port of make_state_organoid.py onto the morphogen task. The STATE recipe is unchanged: the
source cells are the `control` arm, the target cells carry `perturbation = to_<cocktail>`,
and the perturbation feature is a small CONTINUOUS vector rather than a one-hot, precisely so
a held-out cocktail interpolates instead of being an unseen category. What changes is what
that vector encodes.

  organoid    a Fourier embedding of developmental time, so a held-out day interpolates
  morphogen   the six morphogen DOSES, so a held-out COMBINATION interpolates

DOSE ENCODING IS log10(1 + dose) / log10(1 + that factor's largest dose), the same encoding
cellflow_morphogen1980_v3.py uses, so the two baselines are conditioned on identical numbers.
Raw doses span 0.2 to 1000 across the six factors, so a linear encoding would let RA at 1000
dominate XAV at 0.2 by scale alone. No Fourier terms are added: the dose axis is already
continuous and six-dimensional, and the organoid script's Fourier terms existed to make a
one-dimensional time axis interpolate.

  cell_type = the PLATE. STATE uses cell_type as the basal context, which here is the plate,
              because the plate determines which control population a prediction starts from.
  batch     = the INDUCTION BACKGROUND, NGN2 or ASCL1. Plate is nested inside it.

BOTH METHOD BASELINES ARE TOLD THE PLATE AND DEVO IS NOT. CellFlow gets it as
`split_covariates` and STATE as `cell_type`, while the Devo arms have no plate conditioning
field at all and see the plate only through the frame-0 cell they are handed. That asymmetry
is recorded rather than removed, because it runs in the baselines' favour: if Devo still
wins, it wins while knowing less.

Reads morphogen_train_sets2_panel1980_v3.zarr, the same zarr the Devo arms train on.
Writes OUT/data/dev.h5ad, OUT/pert_features.pt, OUT/config.toml.

The infer h5ads the organoid script writes are not produced here, because
state_morphogen_infer.py drives model.predict_step directly from the test zarr, exactly as
state_organoid_infer.py does, and never reads them.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import re
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
import zarr

REPO = os.path.dirname(os.path.abspath(__file__))
DATA = MP.DS
TRAIN_Z = os.environ["STATE_TRAIN_Z"]
TEST_Z = os.environ["STATE_TEST_Z"]
OUT = os.environ["STATE_OUT"]
FACTORS = ["BMP4", "CHIR", "FGF8", "RA", "SHH", "XAV"]
BG_OF = {"p1": "NGN2", "p2": "NGN2", "p3": "NGN2", "p4": "ASCL1", "p5": "ASCL1"}
os.makedirs(f"{OUT}/data", exist_ok=True)


def parse_doses(cond):
    out = {f: 0.0 for f in FACTORS}
    for part in str(cond).split("+"):
        m = re.match(r"([A-Za-z0-9]+)_([\d.]+)", part)
        if m and m.group(1) in out:
            out[m.group(1)] = float(m.group(2))
    return out


def read_zarr(path):
    z = zarr.open(path, mode="r")
    v = np.asarray(z["video"][:], dtype=np.float32)
    gf = np.char.decode(z["growth_factor"][:], "utf-8")
    pl = np.char.decode(z["real_cell_type"][:], "utf-8")
    assert (pl[:, 0] == pl[:, 1]).all(), f"{path}: a pair crosses two plates"
    return v, gf, pl


def _plain_idx(a):
    """anndata 0.13 writes str indices as masked GROUPS unless object-dtype, which breaks
    STATE's cell_load h5 reader (carried over from make_state_organoid)."""
    a.obs.index = pd.Index([str(i) for i in range(a.n_obs)]).astype(object)
    a.var.index = pd.Index([f"g{j}" for j in range(a.n_vars)]).astype(object)
    return a


def main():
    v, gf, pl = read_zarr(TRAIN_Z)
    # the scaling denominator comes from the TRAIN cocktails only, and the same denominator
    # is reused at inference, so a held-out cocktail is encoded on the training scale
    all_conds = sorted(set(gf[:, 1].tolist()) | set(
        np.char.decode(zarr.open(TEST_Z, mode="r")["growth_factor"][:], "utf-8")[:, 1].tolist()))
    mx = {f: 0.0 for f in FACTORS}
    for c in sorted(set(gf[:, 1].tolist())):
        d = parse_doses(c)
        for f in FACTORS:
            mx[f] = max(mx[f], d[f])
    denom = {f: np.log10(1.0 + mx[f]) for f in FACTORS}
    assert all(x > 0 for x in denom.values()), f"a factor has no non-zero train dose: {mx}"

    def feat_of(c):
        d = parse_doses(c)
        return [float(np.log10(1.0 + d[f]) / denom[f]) for f in FACTORS]

    # every cocktail gets a feature, held-out ones included, on the training scale
    feat = {"control": [0.0] * len(FACTORS)}
    for c in all_conds:
        feat[f"to_{c}"] = feat_of(c)

    Xs, pert, ct, batch = [], [], [], []
    # source: each plate's control cells, deduplicated. The train zarr samples controls with
    # replacement, so without this the basal pool is weighted by how often a cell was drawn.
    for p in sorted(set(pl[:, 0].tolist())):
        m = pl[:, 0] == p
        src = np.unique(v[m, 0, :], axis=0)
        Xs.append(src)
        n = len(src)
        pert += ["control"] * n
        ct += [p] * n
        batch += [BG_OF[p]] * n
        print(f"  plate {p}: {int(m.sum())} control rows -> {n} distinct", flush=True)
    n_pairs = 0
    for (cc, p), idx in pd.DataFrame({"c": gf[:, 1], "p": pl[:, 1]}).groupby(["c", "p"]).groups.items():
        idx = np.asarray(idx)
        tgt = v[idx, 1, :]
        Xs.append(tgt)
        n = len(tgt)
        pert += [f"to_{cc}"] * n
        ct += [p] * n
        batch += [BG_OF[p]] * n
        n_pairs += 1

    X = np.vstack(Xs).astype(np.float32)
    obs = pd.DataFrame({"perturbation": pd.Categorical(pert),
                        "cell_type": pd.Categorical(ct),
                        "batch": pd.Categorical(batch)})
    a = ad.AnnData(X=X, obs=obs)
    a.obsm["X_hvg"] = X.copy()
    _plain_idx(a)
    a.write(f"{OUT}/data/dev.h5ad")
    print(f"train h5ad {a.shape} | {n_pairs} (cocktail x plate) groups | "
          f"{a.obs['perturbation'].nunique()} perturbations | "
          f"{a.obs['cell_type'].nunique()} plates | "
          f"backgrounds {a.obs['batch'].value_counts().to_dict()}", flush=True)

    torch.save({k: torch.tensor(val, dtype=torch.float32) for k, val in feat.items()},
               f"{OUT}/pert_features.pt")
    open(f"{OUT}/config.toml", "w").write(
        f'[datasets]\ndev = "{OUT}/data"\n\n[training]\ndev = "train"\n\n[zeroshot]\n\n[fewshot]\n')
    print(f"wrote pert_features.pt ({len(feat)} perturbations, held-out cocktails included) "
          f"and config.toml to {OUT}", flush=True)
    print("  dose scaling denominators (largest TRAIN dose per factor): "
          + ", ".join(f"{f} {mx[f]:g}" for f in FACTORS), flush=True)


if __name__ == "__main__":
    sys.exit(main())
