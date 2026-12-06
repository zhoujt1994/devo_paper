#!/usr/bin/env python
"""Linear bulk baselines of Tasks 1 and 2: per-gene lines fitted on real pseudobulk of the training stages
(step 1 of methods/2_08_baselines_linear.md).

    python pipeline/baselines/inference/build_perct_linear.py [mouse|zebrafish]

One fit, two emissions, at two resolutions:
  per cell type   per-gene least squares over the pseudobulk of that cell type at the training stages
                  (a cell type enters a stage with at least 30 cells), evaluated at the target day.
                  `adj` uses the two training days that bracket the target (the two nearest earlier days
                  when no later day exists); `all` uses every training day. The paper uses `adj`.
  population      the same `adj` fit through the pooled pseudobulk of each training stage.

Emissions:
  linbulk_ct_<variant>, linbulk_pop    the fitted profile itself (bulk): one row per cell type, and one pooled
                                       vector. Row "Linear bulk (bulk-scored)", scored against real pseudobulk.
  perctlin_<variant>, poplin_adj       the same fit applied as a change to the source cells of the test zarr:
                                       prediction = source cell + (fit at the target day - pseudobulk of that
                                       cell type, or of the population, at the training day nearest to the
                                       source day). Row "Linear bulk (sc emission)": perctlin serves the
                                       per-cell-type metrics and Tasks 5 and 6, poplin the population metrics.

Option (environment), with the value of the paper as default:
  DEVO_HELDOUT_CT=1   no per-cell-type fit for the three held-out mouse cell types (mouse only; file names
                      then carry `_hoct`). The pooled fit keeps all cells.

Inputs  work/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad   (training stages)
        <TEST_ZARR of lib/bpaths.py>/[zebrafish_]<src>_<tgt>_unknown.zarr              (source cells and their cell types)
Outputs work/baselines/predictions/linear_bulk_sc/pred_perctlin_{adj,all}[_zebra][_hoct]_<tgt>_unknown.npy
        work/baselines/predictions/linear_bulk_sc/pred_poplin_adj[_zebra][_hoct]_<tgt>_unknown.npy
        work/baselines/predictions/linear_bulk/pred_linbulk_ct_{adj,all}[_zebra][_hoct]_<tgt>_unknown.npz   (profiles, cell_types)
        work/baselines/predictions/linear_bulk/pred_linbulk_pop[_zebra][_hoct]_<tgt>_unknown.npy
"""
import os, sys, numpy as np, zarr
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from atlas_io import load_real  # noqa: E402

TZD = str(bpaths.TEST_ZARR)
OUT = str(bpaths.pred_dir("linear_bulk_sc"))      # source cell + fitted change
OUTB = str(bpaths.pred_dir("linear_bulk"))        # the fitted profiles
SPECIES = sys.argv[1] if len(sys.argv) > 1 else "mouse"
if SPECIES == "mouse":
    PAIRS = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
             ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
    TRAIN = ["E3.5", "E4.5", "E5.5", "E6.25", "E6.5", "E7.0", "E7.25", "E7.5",
             "E8.0", "E9.5", "E10.5", "E11.5", "E12.5"]
    ZFMT = "{src}_{tgt}_unknown.zarr"
else:
    PAIRS = [("hpf4.8", "hpf4.3"), ("hpf7", "hpf6"), ("hpf8", "hpf7"),
             ("hpf11", "hpf10"), ("hpf12", "hpf11")]
    TRAIN = ["hpf3.3", "hpf3.8", "hpf4.3", "hpf5.3", "hpf6", "hpf9", "hpf10",
             "hpf14", "hpf18", "hpf24"]
    ZFMT = "zebrafish_{src}_{tgt}_unknown.zarr"
day = lambda s: float(s.replace("E", "").replace("hpf", "").replace("a", "").replace("b", ""))

# Cell-type holdout (mouse only). The per-cell-type fits are built from the real pseudobulk of the
# training stages, so without a filter a fitted line would exist for every held-out cell type.
# Held-out types are dropped from the per-cell-type dictionary: no fit is built and their predictions
# are absent. `__pop__` keeps every cell. Zebrafish has its own cell type named `hindbrain`.
HELDOUT_CTS = {"first heart field", "forebrain/midbrain", "hindbrain"}
HOLDOUT = os.environ.get("DEVO_HELDOUT_CT", "1").strip() == "1" and SPECIES == "mouse"
HSFX = "_hoct" if HOLDOUT else ""

_PB = {}
def perct_pb(stage):
    """{ct_lower: mean vector} for one real stage."""
    if stage not in _PB:
        X, ct, _ = load_real(stage, SPECIES)
        ct = np.char.lower(np.asarray(ct, dtype=str))
        _PB[stage] = {c: X[ct == c].mean(0) for c in np.unique(ct)
                      if (ct == c).sum() >= 30 and not (HOLDOUT and c in HELDOUT_CTS)}
        if HOLDOUT:
            _dropped = [c for c in np.unique(ct) if c in HELDOUT_CTS and (ct == c).sum() >= 30]
            if _dropped:
                print(f"    holdout: no per-CT fit for {_dropped}", flush=True)
        _PB[stage]["__pop__"] = X.mean(0)          # pooled population mean for the poplin variant
        print(f"  pseudobulk {stage}: {len(_PB[stage])} cell types", flush=True)
    return _PB[stage]



def _pick(ds, tday):
    """Two training days to fit on: the days that bracket the target; the two nearest earlier days
    when no later day exists; the two nearest later days when no earlier day exists."""
    before = [d for d in ds if d < tday]; after = [d for d in ds if d > tday]
    return ([before[-1], after[0]] if before and after else
            before[-2:] if len(before) >= 2 else after[:2])

def fit_predict(days, Y, tday):
    """per-gene least squares over `days`, evaluated at tday. Y: (T, G)."""
    x = np.asarray(days, float); xm = x.mean()
    den = ((x - xm) ** 2).sum()
    if den == 0:
        return Y.mean(0)
    slope = ((x - xm)[:, None] * (Y - Y.mean(0)[None, :])).sum(0) / den
    return Y.mean(0) + slope * (tday - xm)


for tgt, src in PAIRS:
    zp = f"{TZD}/{ZFMT.format(src=src, tgt=tgt)}"
    if not os.path.isdir(zp):
        print(f"skip {tgt}: no zarr"); continue
    z = zarr.open(zp, mode="r")
    S = np.asarray(z["video"][:, 0, :], dtype=np.float32)
    sct = np.char.lower(np.array([x.decode() if isinstance(x, bytes) else str(x)
                                  for x in z["real_cell_type"][:, 0]]))
    tday = day(tgt)
    # training days available strictly before/around the target, excluding the target itself
    tr = [s for s in TRAIN if s != tgt]
    for variant in ["adj", "all"]:
        pred = S.copy()
        bulk_ct = {}
        n_ct = 0
        for c in np.unique(sct):
            dm = {day(s): perct_pb(s)[c] for s in tr if c in perct_pb(s)}
            if len(dm) < 2:
                continue
            ds = sorted(dm)
            if variant == "adj":
                use = _pick(ds, tday)
            else:
                use = ds
            if len(use) < 2:
                continue
            Y = np.stack([dm[d] for d in use], 0)
            ext = fit_predict(use, Y, tday)
            # source-day pseudobulk for this CT: the closest available training day <= source day
            sday = day(src)
            near = min(dm, key=lambda d: abs(d - sday))
            delta = ext - dm[near]
            m = sct == c
            pred[m] = S[m] + delta[None, :]
            bulk_ct[c] = ext                       # the BULK prediction itself: the fit at tday
            n_ct += 1
        sfx = "" if SPECIES == "mouse" else "_zebra"
        np.save(f"{OUT}/pred_perctlin_{variant}{sfx}{HSFX}_{tgt}_unknown.npy", pred.astype(np.float32))
        # Bulk emission: `ext` is the prediction, the per-gene line evaluated at the target day.
        # The cell-shaped file above applies it as a change to the source cells.
        _c = sorted(bulk_ct)
        np.savez(f"{OUTB}/pred_linbulk_ct_{variant}{sfx}{HSFX}_{tgt}_unknown.npz",
                 profiles=np.stack([bulk_ct[k] for k in _c], 0).astype(np.float32),
                 cell_types=np.array(_c, dtype=object))
        print(f"saved perctlin_{variant}{sfx} + linbulk_ct_{variant} {tgt}: {n_ct} cell types", flush=True)
    # POPULATION-level fit: one line through the pooled pseudobulk, same delta for every cell
    dm = {day(s): perct_pb(s)["__pop__"] for s in tr}
    ds = sorted(dm)
    use = _pick(ds, tday)
    Y = np.stack([dm[d] for d in use], 0)
    ext = fit_predict(use, Y, tday)
    near = min(dm, key=lambda d: abs(d - day(src)))
    sfx = "" if SPECIES == "mouse" else "_zebra"
    np.save(f"{OUT}/pred_poplin_adj{sfx}{HSFX}_{tgt}_unknown.npy",
            (S + (ext - dm[near])[None, :]).astype(np.float32))
    np.save(f"{OUTB}/pred_linbulk_pop{sfx}{HSFX}_{tgt}_unknown.npy", ext.astype(np.float32))
    print(f"saved poplin_adj{sfx} {tgt}: days {use}", flush=True)
print("PERCT_LINEAR_DONE")
