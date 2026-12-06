#!/usr/bin/env python
"""Step 2 of methods/4a_06_morphogen_heldout_dose.md (second part): OT-paired training zarr and latent basis of one unseen-dose
case (used by the runs `Devo lat`).

Same construction as data_prep/build_morph_pairs.py and data_prep/build_latent_basis.py; the rows (group, control c,
treated t) are read from rows_random.npz of the case.
  MODE=prep  : per plate, PCA(50) (randomized, random_state 0) fitted on all controls of the plate and a random
               subsample of its treated training cells (at most 60,000 cells in total); coordinates of a control
               subsample (at most 2,000 cells, rng [20261116, plate index]) and of every treated training cell.
  MODE=write : every row keeps its treated cell; the control is replaced by the OT draw (ot_choice.npz of
               data_prep/ot_couple_case.py); asserts that the sources are controls of the same plate.
  MODE=basis : mean, sd (+1e-3) and PCA(200, random_state 0) of the z-scored training cells (sources of the random
               arm, sources of the OT arm and the treated cells, each cell once).

Inputs:  <work>/morphogen/morph_dose/data/<tag>/rows_random.npz (first part of step 2 of methods/4a_06_morphogen_heldout_dose.md), ot_choice.npz (for MODE=write).
Outputs: <work>/morphogen/morph_dose/data/<tag>/prep.npz, train_ot.zarr, rows_ot.npz, basis.npz.
Environment: CASE=<FACTOR>:<level>, MODE=prep|write|basis.
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os, sys
sys.dont_write_bytecode = True
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_case_zarr as BZ          # module constants only (CASE -> TAG/OUT_DIR); main() not run
import pandas as pd

MODE = os.environ["MODE"]
D = BZ.OUT_DIR
N_CTRL, N_PC, PCA_FIT_MAX = 2000, 50, 60000


def obs_kept():
    meta = pd.read_csv(BZ.META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample", "final_clustering"))
    plate = meta["sample"].map(BZ.SAMPLE).to_numpy()
    keep = np.isin(plate, BZ.KEEP)
    return meta, keep, plate[keep], meta["morphogen"].astype(str).to_numpy()[keep]


def load_Xk(meta, keep):
    X, panel, idx = BZ.load_matrix()
    assert (idx == meta.index.values.astype(str)).all()
    return X[keep].tocsr()


def prep():
    from sklearn.decomposition import PCA
    R = np.load(f"{D}/rows_random.npz")
    meta, keep, pl, mk = obs_kept()
    Xk = load_Xk(meta, keep)
    plates = sorted(set(R["group_plate"]))
    out = dict(row_group=R["g"], row_c_rand=R["c"], row_t=R["t"],
               group_cocktail=R["group_cocktail"], group_plate=R["group_plate"])
    for p in plates:
        ci = np.where((mk == BZ.CONTROL) & (pl == p))[0]
        rng = np.random.default_rng([20261116, plates.index(p)])
        csub = np.sort(rng.choice(ci, size=min(N_CTRL, len(ci)), replace=False))
        gsel = np.where(R["group_plate"] == p)[0]
        tall = np.unique(np.concatenate([R["ti_cat"][R["ti_off"][g]:R["ti_off"][g + 1]] for g in gsel]))
        nfit_t = min(len(tall), PCA_FIT_MAX - len(ci)) if len(ci) < PCA_FIT_MAX else 0
        fit_rows = np.concatenate([ci, rng.choice(tall, size=nfit_t, replace=False)])
        pca = PCA(n_components=N_PC, svd_solver="randomized", random_state=0)
        pca.fit(Xk[fit_rows].toarray())
        out[f"{p}_ctrl_rows"] = csub
        out[f"{p}_ctrl_pc"] = pca.transform(Xk[csub].toarray()).astype(np.float32)
        out[f"{p}_treat_rows"] = tall
        out[f"{p}_treat_pc"] = pca.transform(Xk[tall].toarray()).astype(np.float32)
        out[f"{p}_evr"] = pca.explained_variance_ratio_
        print(f"plate {p}: {len(ci)} controls (subsample {len(csub)}), {len(tall)} treated train cells; "
              f"PCA fit on {len(fit_rows)} cells, EVR50 {pca.explained_variance_ratio_.sum():.3f}", flush=True)
    np.savez(f"{D}/prep.npz", **out)
    print(f"PREP_DONE {D}/prep.npz: {len(R['g'])} rows", flush=True)


def write():
    R = np.load(f"{D}/rows_random.npz")
    Q = np.load(f"{D}/ot_choice.npz")
    tt = R["t"]
    assert np.array_equal(Q["row_t"], tt)
    cc = Q["row_c_ot"]
    meta, keep, pl, mk = obs_kept()
    assert (pl[cc] == pl[tt]).all() and (mk[cc] == BZ.CONTROL).all()
    # the random zarr's metadata, so every field except the control cell is byte-identical
    import zarr
    zr = zarr.open(f"{D}/train_random.zarr", mode="r")
    Xk = load_Xk(meta, keep)
    n = len(tt)
    vid = np.zeros((n, 2, Xk.shape[1]), dtype=np.float32)
    vid[:, 0] = Xk[cc].toarray()
    vid[:, 1] = Xk[tt].toarray()
    for i in (0, n // 2, n - 1):
        assert np.array_equal(np.asarray(zr["video"][i, 1]), vid[i, 1]), i
        assert np.array_equal(np.asarray(zr["video"][i, 0]), Xk[R["c"][i]].toarray().ravel()), i
    m = {k: np.char.decode(np.asarray(zr[k][:]), "utf-8").astype("U500") for k in BZ.FIELDS}
    # frame-0 fields: control cell metadata; all CONTROL cells share every field except real_cell_type (=plate),
    # which equals the treated cell's plate (asserted above), so the random-arm metadata is valid for the OT rows
    assert (m["growth_factor"][:, 0] == BZ.CONTROL).all() and (m["real_cell_type"][:, 0] == pl[cc]).all()
    BZ.write_zarr(f"{D}/train_ot.zarr", vid, m)
    np.savez(f"{D}/rows_ot.npz", c=cc, t=tt, g=R["g"])
    d = np.sqrt(((vid[:, 0] - vid[:, 1]) ** 2).sum(1))
    dr = np.sqrt(((Xk[R["c"]].toarray() - vid[:, 1]) ** 2).sum(1))
    print(f"mean source-target Euclid (1980 lognorm): OT {d.mean():.3f} vs random {dr.mean():.3f}", flush=True)
    print("WRITE_DONE", f"{D}/train_ot.zarr", flush=True)


def basis():
    from sklearn.decomposition import PCA
    import zarr
    R, O = np.load(f"{D}/rows_random.npz"), np.load(f"{D}/rows_ot.npz")
    assert np.array_equal(R["t"], O["t"])
    cells = np.unique(np.concatenate([R["c"], O["c"], R["t"]]))
    meta, keep, pl, mk = obs_kept()
    Xk = load_Xk(meta, keep)
    for name, rr in (("random", R), ("ot", O)):
        z = zarr.open(f"{D}/train_{name}.zarr", mode="r")
        for i in (0, 12345, len(rr["t"]) - 1):
            assert np.array_equal(np.asarray(z["video"][i, 0]), Xk[rr["c"][i]].toarray().ravel()), (name, i)
            assert np.array_equal(np.asarray(z["video"][i, 1]), Xk[rr["t"][i]].toarray().ravel()), (name, i)
    test = set(open(f"{D}/test_cocktails.txt").read().split())
    assert not (set(mk[cells]) & test), "a held-out cocktail cell entered the basis"
    X = Xk[cells].toarray().astype(np.float64)
    mu, sd = X.mean(0), X.std(0) + 1e-3
    p = PCA(200, random_state=0).fit((X - mu) / sd)
    out = f"{D}/basis.npz"
    tmp = out + ".tmp.npz"
    np.savez(tmp, mean=mu.astype(np.float32), sd=sd.astype(np.float32), V=p.components_.T.astype(np.float32),
             sv=np.sqrt(p.explained_variance_).astype(np.float32), cell_rows=cells)
    os.replace(tmp, out)
    print(f"BASIS_DONE {out}: {X.shape[0]} cells, G={X.shape[1]}, EVR200={p.explained_variance_ratio_.sum():.3f}")


if __name__ == "__main__":
    {"prep": prep, "write": write, "basis": basis}[MODE]()
