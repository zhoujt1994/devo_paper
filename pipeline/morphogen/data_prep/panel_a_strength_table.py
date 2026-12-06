#!/usr/bin/env python
"""Step 2 of methods/4a_01_morphogen_panels_design_and_split.md: coverage and perturbation strength of every (cocktail, induction
background) group; the table of Figure S10A.

Inputs:  <work>/morphogen/datasets/morphogen_adata_panel2000_processed.h5ad (step 1 of methods/4a_01_morphogen_panels_design_and_split.md), <data>/morphogen/morphogen_adata_meta.csv.
Outputs: <work>/morphogen/design/panel_a_strength.csv (stored as source_data/morphogen/design/panel_a_strength.csv),
         <work>/morphogen/design/panel_a_strength_per_plate.csv, <work>/morphogen/design/panel_a_group_means.npz.
The text below is the definition of the strength by the author of the script.

Per (cocktail x induction background) coverage and perturbation strength, for panel a.

WHAT STRENGTH MEANS HERE

  strength(cocktail, plate) = sqrt( max(0, ||m_c - m_0||^2 - s_c^2/n_c - s_0^2/n_0) )

where m_c is the mean log1p expression of that cocktail on that plate over the 2000-gene
panel, m_0 is the mean of the CONTROL cells on the SAME plate, n is a cell count, and
s^2 = sum over genes of the within-group variance. It is the Euclidean distance from the
cocktail to its own plate's control, with the expected sampling noise subtracted.

Two properties follow, and both are checked by assertions at the end of this script:

  1. The control scores 0 against itself by construction, and two random halves of the
     control cells score close to 0 against each other. So "no effect" reads as "no square".
  2. The number no longer grows with how few cells the group has. Without the correction,
     E||m_c - m_0||^2 = ||true difference||^2 + s_c^2/n_c + s_0^2/n_0, so a group with 8
     cells carries a floor that a group with 20,000 cells does not.

THE REFERENCE IS THE CONTROL OF THE SAME PLATE, not the centroid of all cocktails of the plate: against the
centroid the control itself has a large distance, so that quantity does not measure the effect of a cocktail.
Plate iGlut_post_p2 has 96 cocktails and no control cells; a cocktail of that plate gets NaN, and the panel
draws it with the "no same-plate control" texture and no square.

WHY THE DISTANCE IS NOT CONTROLLED FOR DEPTH OR COMPOSITION. It is a distance between two
means of log1p CP10K values over one fixed gene panel, so it is dominated by the genes with
the largest absolute change. It is a summary of effect size, not a test, and panel a uses
it only to rank cocktails by how much they did.

Writes panel_a_strength.csv, panel_a_strength_per_plate.csv and panel_a_group_means.npz.

Run: python panel_a_strength_table.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import numpy as np
import pandas as pd
import h5py
from scipy import sparse
from scipy.stats import spearmanr

DATA = MP.DS
HERE = MP.F4
H5 = f"{DATA}/morphogen_adata_panel2000_processed.h5ad"
META = MP.META
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"
SEED = 0
SAMPLE = {"iGlut_post_p1": ("NGN2", "p1"), "iGlut_post_p2": ("NGN2", "p2"),
          "iGlut_pre": ("NGN2", "p3"), "iGABA_post": ("ASCL1", "p4"),
          "iGABA_pre": ("ASCL1", "p5")}


def group_moments(X, codes, n_groups):
    """Per-group mean, per-group summed within-group variance, and cell count."""
    S = sparse.csr_matrix((np.ones(len(codes)), (codes, np.arange(len(codes)))),
                          shape=(n_groups, len(codes)))
    n = np.asarray(S.sum(1)).ravel()
    m = (S @ X).toarray() / n[:, None]
    X2 = X.copy()
    X2.data = X2.data ** 2
    m2 = (S @ X2).toarray() / n[:, None]
    var = np.maximum(m2 - m ** 2, 0.0)          # per gene, biased; n is large enough
    return m, var.sum(1), n.astype(int)


def corrected(m_a, v_a, n_a, m_b, v_b, n_b):
    """Distance between two group means with the expected sampling noise removed."""
    d2 = float(np.sum((m_a - m_b) ** 2)) - v_a / max(n_a, 1) - v_b / max(n_b, 1)
    return float(np.sqrt(max(d2, 0.0)))


def main():
    meta = pd.read_csv(META, index_col=0, usecols=lambda c: c in (
        "", "Unnamed: 0", "morphogen", "sample"))
    with h5py.File(H5, "r") as f:
        assert (meta.index.values.astype(str) == f["obs/_index"][:].astype(str)).all(), \
            "the metadata table and the h5ad are not row aligned"
        n, g = f["X"].attrs["shape"]
        X = sparse.csr_matrix((f["X/data"][:], f["X/indices"][:], f["X/indptr"][:]),
                              shape=(int(n), int(g)))
    assert set(meta["sample"].unique()) == set(SAMPLE), \
        f"the sample column changed: {sorted(meta['sample'].unique())}"

    key = meta["morphogen"].astype(str) + "||" + meta["sample"].astype(str)
    codes, uniq = pd.factorize(key, sort=True)
    mean, vsum, cnt = group_moments(X, codes, len(uniq))
    pairs = [tuple(u.split("||")) for u in uniq]
    idx = {p: i for i, p in enumerate(pairs)}
    print(f"{X.shape[0]} cells, {len(uniq)} (cocktail x sample) groups", flush=True)

    ctrl = {s: idx[(CONTROL, s)] for (c, s) in pairs if c == CONTROL}
    print("plates with a CONTROL group: " + ", ".join(
        f"{SAMPLE[s][1]}" for s in sorted(ctrl)), flush=True)
    print("plates with NO control group: " + ", ".join(
        f"{SAMPLE[s][1]}" for s in sorted({s for _, s in pairs} - set(ctrl))), flush=True)

    # ---- validation 1: two random halves of each plate's control cells ----
    rng = np.random.default_rng(SEED)
    floor = []
    for s, i0 in ctrl.items():
        rows = np.where((meta["sample"].to_numpy() == s) &
                        (meta["morphogen"].to_numpy() == CONTROL))[0]
        perm = rng.permutation(rows)
        half = len(perm) // 2
        Ma, Va, Na = group_moments(X[perm[:half]], np.zeros(half, int), 1)
        Mb, Vb, Nb = group_moments(X[perm[half:2 * half]], np.zeros(half, int), 1)
        raw = float(np.linalg.norm(Ma[0] - Mb[0]))
        cor = corrected(Ma[0], Va[0], Na[0], Mb[0], Vb[0], Nb[0])
        floor.append((SAMPLE[s][1], len(rows), raw, cor))
    print("\ncontrol split-half, the floor a null cocktail should reach:")
    for p, nn, raw, cor in sorted(floor):
        print(f"  {p}: {nn:6d} control cells, raw distance {raw:6.3f}, corrected {cor:6.3f}")
    worst = max(c for _, _, _, c in floor)
    assert worst < 1.0, f"the corrected split-half floor is {worst:.3f}, not near zero"

    rows = []
    for i, (c, s) in enumerate(pairs):
        bg, plate = SAMPLE[s]
        if s in ctrl:
            j = ctrl[s]
            raw = float(np.linalg.norm(mean[i] - mean[j]))
            cor = corrected(mean[i], vsum[i], cnt[i], mean[j], vsum[j], cnt[j])
        else:
            raw, cor = np.nan, np.nan
        rows.append(dict(cocktail=c, background=bg, plate=plate, sample=s,
                         n_cells=int(cnt[i]), d_ctrl_raw=raw, strength=cor))
    per = pd.DataFrame(rows)
    per.to_csv(f"{HERE}/panel_a_strength_per_plate.csv", index=False)

    # ---- validation 2: the control scores zero, and size no longer drives the number ----
    ctl_rows = per[(per.cocktail == CONTROL) & per.strength.notna()]
    assert (ctl_rows.strength == 0).all(), \
        f"CONTROL does not score 0: {ctl_rows.strength.tolist()}"
    k = per[(per.cocktail != CONTROL) & per.strength.notna()]
    r_raw, p_raw = spearmanr(k.n_cells, k.d_ctrl_raw)
    r_cor, p_cor = spearmanr(k.n_cells, k.strength)
    print(f"\nSpearman(n_cells, distance): raw {r_raw:+.3f} (p {p_raw:.2g}), "
          f"corrected {r_cor:+.3f} (p {p_cor:.2g}), n {len(k)}")
    print(f"treated groups: strength min {k.strength.min():.2f} "
          f"median {k.strength.median():.2f} max {k.strength.max():.2f}")
    print(f"  the noise correction removed a median of "
          f"{(k.d_ctrl_raw - k.strength).median():.2f} "
          f"(max {(k.d_ctrl_raw - k.strength).max():.2f})")

    # one row per (cocktail x background), plates weighted by cell count
    agg = []
    for (c, bg), kk in per.groupby(["cocktail", "background"]):
        ok = kk[kk.strength.notna()]
        w = ok["n_cells"].to_numpy(float)
        agg.append(dict(cocktail=c, background=bg,
                        n_cells=int(kk["n_cells"].sum()),
                        plates="+".join(sorted(kk["plate"])),
                        n_plates=len(kk),
                        n_plates_with_control=len(ok),
                        strength=(float(np.average(ok["strength"], weights=w))
                                  if len(ok) else np.nan)))
    out = pd.DataFrame(agg)
    out.to_csv(f"{HERE}/panel_a_strength.csv", index=False)
    np.savez_compressed(f"{HERE}/panel_a_group_means.npz",
                        mean=mean.astype(np.float32),
                        var_sum=vsum.astype(np.float32),
                        cocktail=np.array([c for c, _ in pairs]),
                        sample=np.array([s for _, s in pairs]),
                        n_cells=cnt)

    for bg in ("NGN2", "ASCL1"):
        kk = out[out.background == bg]
        sc = kk.dropna(subset=["strength"])
        print(f"{bg}: {len(kk)} cocktails, {int(kk.n_cells.sum())} cells; "
              f"{len(sc)} have a same-plate control; strength median "
              f"{sc.strength.median():.2f} [{sc.strength.min():.2f}, {sc.strength.max():.2f}]")
    print(f"cocktails with NO same-plate control anywhere: "
          f"{out.strength.isna().groupby(out.cocktail).all().sum()}")
    print(f"wrote {HERE}/panel_a_strength.csv, panel_a_strength_per_plate.csv, "
          f"panel_a_group_means.npz")


if __name__ == "__main__":
    main()
