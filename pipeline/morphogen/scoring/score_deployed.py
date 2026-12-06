#!/usr/bin/env python
"""Step 8 of methods/4a_02_morphogen_heldout_combinations.md: response R2 of every Devo run on the deployed split (162 held-out wells).

The scorer is scoring/score_fold.py (build_nulls_for with the deployed training set, score_arrays, load3). It is
first checked: the run of seed 42 of the first launcher must give its rows of design/panelB_model_arms.csv (step 7 of methods/4a_02_morphogen_heldout_combinations.md). Then
every run is scored on the same cells: random_s*, ot_s*, lat_random_s*, lat_ot_s* (step 3 of methods/4a_02_morphogen_heldout_combinations.md; pairing random or OT,
gene space or latent space, seeds 42, 7, 13) and earlier_run_s* (step 4 of methods/4a_02_morphogen_heldout_combinations.md). The model-free arms are written
once with run = nulls. The class of a cocktail (known_set or new_set) is read from configs/m2_cocktail_class.csv.
Figure 4B and Figure S10 use the runs random_s42, random_s7 and random_s13 and the arm `additive x k`.

Inputs:  <work>/morphogen/ot_pairing/morph/devo/results_*/step010000/, <work>/morphogen/deployed/results_hoct_morph1980_v3_scratch*/step010000/,
         <work>/morphogen/morphogen/train_cocktails_from_train_zarr.txt, pipeline/morphogen/configs/m2_cocktail_class.csv,
         <work>/morphogen/design/panelB_model_arms.csv.
Outputs: <work>/morphogen/ot_pairing/morph/results/scores_deployed.csv
         (stored as source_data/morphogen/ot_pairing/morph/results/scores_deployed.csv).
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys
sys.dont_write_bytecode = True
import numpy as np, pandas as pd
sys.path.insert(0, MP.SCORING)
import score_fold as S   # noqa: E402

H = MP.OTM
R2 = S.R2
S.validate()                                         # asserts that the scorer gives the rows of design/panelB_model_arms.csv
train = open(f"{S.CV}/../morphogen/train_cocktails_from_train_zarr.txt").read().split()
additive, train_mu, k_sat, linear, info = S.build_nulls_for(train)
runs = {}
for sp in ("", "lat_"):                              # gene space, latent space (LAT=1)
    for arm in ("random", "ot"):
        for s in (42, 7, 13):
            p = f"{H}/devo/results_{sp}{arm}_s{s}/step010000"
            if all(os.path.exists(f"{p}/morphogen_test_{n}_adata.h5ad") for n in ("generated", "true", "ctrl")):
                runs[f"{sp}{arm}_s{s}"] = p
for s, suf in ((42, ""), (7, "_s7"), (13, "_s13")):     # the original scratch runs (s42 = 50k schedule @10k)
    runs[f"earlier_run_s{s}"] = f"{R2}/results_hoct_morph1980_v3_scratch{suf}/step010000"
cls = pd.read_csv(MP.CONFIGS + "/m2_cocktail_class.csv").set_index("cocktail")["class"]
out, ref, nulls = [], None, None
for name, p in runs.items():
    Xg, Xt, Xc, cond, plate = S.load3(p)
    if ref is None:
        ref = (Xt, Xc, cond, plate)
    else:
        assert np.array_equal(ref[2], cond) and np.array_equal(ref[3], plate), name
        assert np.allclose(ref[0], Xt) and np.allclose(ref[1], Xc), f"{name}: true/ctrl differ"
    df = S.score_arrays(Xg, Xt, Xc, cond, plate, "Devo", additive, train_mu, k_sat, linear)
    nn = df[df.arm != "Devo"].reset_index(drop=True)
    if nulls is None:
        nulls = nn
    else:
        pd.testing.assert_frame_equal(nulls, nn)
    df["run"] = name
    out.append(df[df.arm == "Devo"])
nulls["run"] = "nulls"
d = pd.concat(out + [nulls], ignore_index=True)
d["class"] = d.cocktail.map(cls)
nw = d[d.run != "nulls"].groupby("run").size()
assert (nw == 162).all(), nw
assert d["class"].notna().all()
os.makedirs(f"{H}/results", exist_ok=True)
d.to_csv(f"{H}/results/scores_deployed.csv", index=False)
print("runs scored:", list(runs)); print("SCORE_DONE")
