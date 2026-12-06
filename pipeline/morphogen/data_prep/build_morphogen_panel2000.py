"""Step 1 of methods/4a_01_morphogen_panels_design_and_split.md: select the 2,000-gene panel of the morphogen screen.

Inputs:  <data>/morphogen/induced_neurons_morph.h5ad (raw counts), <data>/morphogen/morphogen_adata_meta.csv.
Outputs: <work>/morphogen/datasets/morphogen_panel2000.npy and morphogen_panel2000.csv.
The panel is used only by data_prep/build_morphogen_zarr_panel2000.py and, through it, by the strength table of Figure S10A (step 2 of methods/4a_01_morphogen_panels_design_and_split.md).
The text below is the description of the selection by the author of the script.

Build the 2000-gene morphogen panel (replaces the legacy 1925-gene panel).

WHY a new panel: the legacy panel (datasets/filtered_genes.npy, 1925 genes) does
NOT contain TH, SLC6A3(DAT), FOXA2 or LMX1A -- exactly the four proteins the wet-lab
iN/iDA immunostaining reads out -- nor the regional TFs (OTX2/EN1/FOXG1/NKX2-1/
OLIG2/GBX2/PITX3/WNT1) that the morphogen cocktails act through. So the model
could never be unit-matched against the wet-lab validation. This panel is
selected FROM the morphogen dataset's own DE structure and force-includes every
gene the wet-lab / marker-validation analyses use.

Selection:
  1. force-include FORCED (wet-lab markers + DA program + marker_validation sets +
     morphogen pathway readouts + regional TFs), restricted to genes present and
     detected in the data;
  2. fill the remaining slots with the top-DE genes across morphogen conditions:
     for every (condition x backbone) group with >= MIN_CELLS cells, a Welch t
     vs the matched all-zero-cocktail control of the same backbone; per gene the
     score is max|t| over contrasts, gated on max|delta| >= MIN_DELTA and
     detection in >= MIN_PCT of cells.

Streaming: one pass over the raw CSR (711338 x 62710), CP10K+log1p per cell on
the FULL gene set (panel-independent, so selection is not circular), accumulating
per-group sum / sumsq / n. The TRAINING matrix is normalized differently -- CP10K
is recomputed on the panel subset, matching the legacy pipeline; see
build_morphogen_zarr_panel2000.py.

Outputs (datasets/):
  morphogen_panel2000.npy      -- np.array[str] of gene symbols, model input order
  morphogen_panel2000.csv      -- index,gene,source,max_abs_t,max_abs_delta,pct_cells
Run: conda activate devo-env; python build_morphogen_panel2000.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import numpy as np
import pandas as pd
import h5py

DATA = MP.DS
RAW = MP.RAW_H5AD          # 711338 x 62710 raw counts
META = MP.META           # has the `morphogen` cocktail string
OUT_NPY = f"{DATA}/morphogen_panel2000.npy"
OUT_CSV = f"{DATA}/morphogen_panel2000.csv"

PANEL_SIZE = 2000
CHUNK = 20000        # cells per streaming chunk
MIN_CELLS = 100      # min cells for a (condition x backbone) group to be contrasted
MIN_PCT = 0.01       # gene must be detected in >=1% of all cells
MIN_DELTA = 0.05     # min |mean log1p difference| for a contrast to count
CONTROL = "BMP4_0ng/ml+CHIR_0.0uM+FGF8_0uM+PM_0uM+RA_0uM+SHH_0uM+XAV_0.0uM"

# ---- genes that MUST be in the panel -------------------------------------
# the wet-lab immunostaining readout: %TH+ / MAP2+ / DAT+ /
# FOXA2+ / LMX1A+ -- none of TH/SLC6A3/FOXA2/LMX1A were in the 1925 panel.
WETLAB_READOUT = ["TH", "MAP2", "SLC6A3", "FOXA2", "LMX1A"]
# dopaminergic program
DA_PROGRAM = ["NR4A2", "DDC", "SLC18A2", "KCNJ6", "CALB1"]
# marker_validation.py astro + neuron sets
MARKER_VALIDATION = ["SLC1A3", "CD44", "VIM", "S100A10", "NES",
                     "PAX6", "SOX2", "ASCL1", "NEUROG2", "S100B", "GFAP", "AQP4"]
# direct transcriptional readouts of the 7 morphogens in the cocktail, so each
# perturbation axis has a gene-level footprint the model can actually learn
PATHWAY = ["GLI1", "GLI2", "GLI3", "PTCH1", "PTCH2", "HHIP", "FOXA1",     # SHH / PM
           "AXIN2", "SP5", "LEF1", "TCF7", "NKD1", "DKK1",                # CHIR / XAV (WNT)
           "ID1", "ID2", "ID3", "ID4", "MSX1", "MSX2", "BAMBI", "SMAD6", "SMAD7",  # BMP4
           "SPRY1", "SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP6", "FGF17", "FGF8",    # FGF8
           "RARB", "CYP26A1", "CYP26B1", "HOXA1", "HOXB1", "CRABP2", "STRA6"]      # RA
# regional / lineage identity TFs the cocktails pattern toward
REGIONAL = ["OTX2", "EN1", "EN2", "GBX2", "FOXG1", "SIX3", "EMX2", "LHX2",
            "NKX2-1", "NKX6-1", "NKX2-2", "OLIG2", "OLIG1", "DLX1", "DLX2",
            "GSX2", "PAX3", "PAX7", "IRX3", "IRX5", "PITX3", "LMX1B", "CORIN",
            "WNT1", "SHH", "BMP4", "RSPO2", "RSPO3", "HOXB4", "HOXC4", "HOXA2",
            "SOX1", "SOX10", "TUBB3", "DCX", "MAP1B", "RBFOX3", "SYP", "STMN2",
            "SLC17A6", "SLC17A7", "GAD1", "GAD2", "GATA2", "GATA3", "PHOX2B"]
FORCED = list(dict.fromkeys(WETLAB_READOUT + DA_PROGRAM + MARKER_VALIDATION + PATHWAY + REGIONAL))


def main():
    f = h5py.File(RAW, "r")
    genes = f["var/_index"][:].astype(str)
    obs_index = f["obs/_index"][:].astype(str)
    n_cells, n_genes = len(obs_index), len(genes)
    print(f"raw: {n_cells} cells x {n_genes} genes", flush=True)

    meta = pd.read_csv(META, index_col=0)
    assert len(meta) == n_cells and (meta.index.values == obs_index).all(), \
        "meta csv rows must align 1:1 with the raw h5ad obs order"
    # smoke-test hook: MORPH_PANEL_MAXCELLS=50000 to run the loop on a prefix
    smoke = int(os.environ.get("MORPH_PANEL_MAXCELLS", 0))
    if smoke:
        n_cells = min(n_cells, smoke)
        meta = meta.iloc[:n_cells]
        print(f"SMOKE: restricted to {n_cells} cells", flush=True)
    grp_key = meta["morphogen"].astype(str) + "|" + meta["cell_type"].astype(str)
    groups, gcodes = np.unique(grp_key.values, return_inverse=True)
    n_grp = len(groups)
    print(f"{n_grp} (condition x backbone) groups", flush=True)

    # streaming accumulators over CP10K+log1p values (full gene set)
    gsum = np.zeros((n_grp, n_genes), dtype=np.float64)
    gsq = np.zeros((n_grp, n_genes), dtype=np.float64)
    gn = np.zeros(n_grp, dtype=np.int64)
    detected = np.zeros(n_genes, dtype=np.int64)

    X = f["X"]
    indptr = X["indptr"][:]
    data_ds, ind_ds = X["data"], X["indices"]
    for start in range(0, n_cells, CHUNK):
        stop = min(start + CHUNK, n_cells)
        lo, hi = indptr[start], indptr[stop]
        dat = data_ds[lo:hi].astype(np.float64)
        ind = ind_ds[lo:hi]
        ptr = indptr[start:stop + 1] - lo
        rows = np.repeat(np.arange(stop - start), np.diff(ptr))
        # CP10K + log1p per cell, on the full gene set
        tot = np.bincount(rows, weights=dat, minlength=stop - start)
        tot[tot == 0] = 1.0
        val = np.log1p(dat * (1e4 / tot[rows]))
        codes = gcodes[start:stop]
        flat = codes[rows] * n_genes + ind
        gsum += np.bincount(flat, weights=val, minlength=n_grp * n_genes).reshape(n_grp, n_genes)
        gsq += np.bincount(flat, weights=val ** 2, minlength=n_grp * n_genes).reshape(n_grp, n_genes)
        detected += np.bincount(ind, minlength=n_genes)
        gn += np.bincount(codes, minlength=n_grp)
        if (start // CHUNK) % 5 == 0:
            print(f"  {stop}/{n_cells}", flush=True)
    f.close()

    mean = gsum / np.maximum(gn, 1)[:, None]
    var = np.maximum(gsq / np.maximum(gn, 1)[:, None] - mean ** 2, 0.0)
    pct = detected / n_cells

    # ---- Welch t of every treated group vs the matched control backbone ----
    cond_of = np.array([g.rsplit("|", 1)[0] for g in groups])
    bg_of = np.array([g.rsplit("|", 1)[1] for g in groups])
    max_t = np.zeros(n_genes)
    max_d = np.zeros(n_genes)
    n_contrast = 0
    for bg in np.unique(bg_of):
        ci = np.where((cond_of == CONTROL) & (bg_of == bg))[0]
        if len(ci) == 0 or gn[ci[0]] < MIN_CELLS:
            print(f"  backbone {bg}: no usable control, skipped", flush=True)
            continue
        c = ci[0]
        for i in np.where(bg_of == bg)[0]:
            if i == c or gn[i] < MIN_CELLS:
                continue
            d = mean[i] - mean[c]
            se = np.sqrt(var[i] / gn[i] + var[c] / gn[c])
            t = np.abs(d) / np.maximum(se, 1e-12)
            ok = np.abs(d) >= MIN_DELTA
            max_t = np.maximum(max_t, np.where(ok, t, 0.0))
            max_d = np.maximum(max_d, np.abs(d))
            n_contrast += 1
    print(f"{n_contrast} contrasts scored", flush=True)

    gidx = {g: i for i, g in enumerate(genes)}
    forced_present = [g for g in FORCED if g in gidx and pct[gidx[g]] > 0]
    dropped = [g for g in FORCED if g not in forced_present]
    if dropped:
        print(f"WARNING forced genes absent/never detected, dropped: {dropped}", flush=True)

    eligible = (pct >= MIN_PCT) & (max_t > 0)
    forced_set = set(forced_present)
    order = np.argsort(-max_t)
    fill = [genes[i] for i in order if eligible[i] and genes[i] not in forced_set]
    n_fill = PANEL_SIZE - len(forced_present)
    assert n_fill > 0 and len(fill) >= n_fill, f"only {len(fill)} eligible DE genes"
    panel_genes = forced_present + fill[:n_fill]
    source = ["forced"] * len(forced_present) + ["de"] * n_fill

    # model input order: sorted, so the panel is reproducible and diffable
    srcmap = dict(zip(panel_genes, source))
    panel = np.array(sorted(panel_genes))
    np.save(OUT_NPY, panel)
    pd.DataFrame({
        "index": np.arange(len(panel)),
        "gene": panel,
        "source": [srcmap[g] for g in panel],
        "max_abs_t": [max_t[gidx[g]] for g in panel],
        "max_abs_delta": [max_d[gidx[g]] for g in panel],
        "pct_cells": [pct[gidx[g]] for g in panel],
    }).to_csv(OUT_CSV, index=False)

    legacy = np.load(f"{DATA}/filtered_genes.npy", allow_pickle=True).astype(str)
    print(f"\npanel: {len(panel)} genes -> {OUT_NPY}")
    print(f"  forced kept: {len(forced_present)}  DE-filled: {n_fill}")
    print(f"  overlap with legacy 1925 panel: {len(set(panel) & set(legacy))}")
    print(f"  wet-lab markers in panel: {[g for g in WETLAB_READOUT if g in set(panel)]}")
    print(f"  DA program in panel:   {[g for g in DA_PROGRAM if g in set(panel)]}")


if __name__ == "__main__":
    main()
