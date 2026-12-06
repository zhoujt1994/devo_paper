#!/usr/bin/env python
"""Step 4 of methods/4a_01_morphogen_panels_design_and_split.md: the 1,980-gene panel of the morphogen models (the 1,925 genes of the embryo
model in their order, plus 55 marker genes).

Inputs:  <work>/morphogen/datasets/filtered_genes.npy (the 1,925-gene panel of the embryo model),
         <data>/morphogen/induced_neurons_morph.h5ad.
Outputs: <work>/morphogen/datasets/morphogen_panel1980.npy and morphogen_panel1980.csv.

Build the 1980-gene panel: the deployed 1925 panel in its original order, plus the
55 forced genes it lacks.

Why the order matters more than anything else here. The first 1925 channels of this panel
must be the same genes, in the same positions, as `datasets/filtered_genes.npy`, because
that is what makes a 1925-gene hoct checkpoint loadable into a 1980-gene model: the
checkpoint's input-projection columns and output-head rows map onto channels 0..1924
unchanged, and only 55 new columns and rows have to be learned. A 2000-gene panel cannot
do this (it shares only 642 genes with the deployed panel), which is why it needed a
from-scratch pretrain.

The 55 appended genes are exactly the forced genes of `build_morphogen_panel2000.py` that
are not already in the 1925 panel. "Forced" there means the wet-lab immunostaining readout,
the dopaminergic program, the astrocyte and neuron marker sets, direct transcriptional
readouts of all seven cocktail morphogens, and the regional identity transcription
factors. 49 of the 104 forced genes are already in the 1925 panel, so 55 are appended.

Appended genes are sorted alphabetically, so the panel is reproducible from this script
alone with no stored state.

Run: conda activate devo-env; python build_panel1980.py
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1] / "lib"))
import mpaths as MP  # noqa: E402  (locations; also puts <repo>/code on sys.path)
import os
import sys

import h5py
import numpy as np
import pandas as pd

DATA = MP.DS
BASE_PANEL = f"{DATA}/filtered_genes.npy"              # the deployed 1925, channel order
RAW = MP.RAW_H5AD             # 711338 x 62710 raw counts
OUT_NPY = f"{DATA}/morphogen_panel1980.npy"
OUT_CSV = f"{DATA}/morphogen_panel1980.csv"

# The forced lists of build_morphogen_panel2000.py, copied verbatim so this script does
# not import that module (importing it would run its streaming panel selection).
WETLAB_READOUT = ["TH", "MAP2", "SLC6A3", "FOXA2", "LMX1A"]
DA_PROGRAM = ["NR4A2", "DDC", "SLC18A2", "KCNJ6", "CALB1"]
MARKER_VALIDATION = ["SLC1A3", "CD44", "VIM", "S100A10", "NES",
                     "PAX6", "SOX2", "ASCL1", "NEUROG2", "S100B", "GFAP", "AQP4"]
PATHWAY = ["GLI1", "GLI2", "GLI3", "PTCH1", "PTCH2", "HHIP", "FOXA1",
           "AXIN2", "SP5", "LEF1", "TCF7", "NKD1", "DKK1",
           "ID1", "ID2", "ID3", "ID4", "MSX1", "MSX2", "BAMBI", "SMAD6", "SMAD7",
           "SPRY1", "SPRY2", "SPRY4", "ETV4", "ETV5", "DUSP6", "FGF17", "FGF8",
           "RARB", "CYP26A1", "CYP26B1", "HOXA1", "HOXB1", "CRABP2", "STRA6"]
REGIONAL = ["OTX2", "EN1", "EN2", "GBX2", "FOXG1", "SIX3", "EMX2", "LHX2",
            "NKX2-1", "NKX6-1", "NKX2-2", "OLIG2", "OLIG1", "DLX1", "DLX2",
            "GSX2", "PAX3", "PAX7", "IRX3", "IRX5", "PITX3", "LMX1B", "CORIN",
            "WNT1", "SHH", "BMP4", "RSPO2", "RSPO3", "HOXB4", "HOXC4", "HOXA2",
            "SOX1", "SOX10", "TUBB3", "DCX", "MAP1B", "RBFOX3", "SYP", "STMN2",
            "SLC17A6", "SLC17A7", "GAD1", "GAD2", "GATA2", "GATA3", "PHOX2B"]
FORCED = list(dict.fromkeys(WETLAB_READOUT + DA_PROGRAM + MARKER_VALIDATION + PATHWAY + REGIONAL))


def raw_gene_stats():
    """Gene symbols of the raw h5ad, and the fraction of cells in which each is detected.

    A forced gene that is in the h5ad but never detected must not enter the panel: it
    would occupy a channel that can only ever carry zero. NKX2-1 is the known case.
    """
    f = h5py.File(RAW, "r")
    var = f["var"]
    key = "_index" if "_index" in var else list(var.keys())[0]
    sym = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in var[key][:]])
    n_cells = len(f["obs/_index"]) if "obs/_index" in f else int(f["X/indptr"].shape[0]) - 1
    nz = np.zeros(len(sym), dtype=np.int64)
    indptr = f["X/indptr"][:]
    BLK = 50000
    for s in range(0, n_cells, BLK):
        e = min(s + BLK, n_cells)
        lo, hi = int(indptr[s]), int(indptr[e])
        nz += np.bincount(f["X/indices"][lo:hi], minlength=len(sym))
    f.close()
    return sym, nz / n_cells


def main():
    base = np.load(BASE_PANEL, allow_pickle=True).astype(str)
    assert len(base) == 1925, f"expected 1925 base genes, got {len(base)}"
    assert len(set(base)) == 1925, "the base panel has duplicates"
    base_set = set(base)

    sym, det = raw_gene_stats()
    didx = {g: i for i, g in enumerate(sym)}

    cand = [g for g in FORCED if g not in base_set]
    absent = [g for g in cand if g not in didx]
    zero = [g for g in cand if g in didx and det[didx[g]] <= 0]
    append = sorted(g for g in cand if g in didx and det[didx[g]] > 0)

    print(f"base panel                 {len(base)}")
    print(f"forced genes declared      {len(FORCED)}")
    print(f"  already in the base      {len(FORCED) - len(cand)}")
    print(f"  absent from the h5ad     {len(absent)}  {absent}")
    print(f"  present but never detected {len(zero)}  {zero}")
    print(f"  appended                 {len(append)}")

    panel = np.concatenate([base, np.array(append, dtype=object)]).astype(str)
    assert len(set(panel)) == len(panel), "the extended panel has duplicates"
    assert list(panel[:1925]) == list(base), "the base block was reordered"

    # Detection rate of every panel gene in the morphogen data, so a later marker choice
    # does not have to guess which channels can carry signal.
    df = pd.DataFrame({
        "channel": np.arange(len(panel)),
        "gene": panel,
        "source": ["base1925"] * 1925 + ["appended"] * len(append),
        "detected_frac_morphogen": [det[didx[g]] if g in didx else np.nan for g in panel],
        "in_base_1925": [g in base_set for g in panel],
    })
    np.save(OUT_NPY, panel)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_NPY}  ({len(panel)} genes)")
    print(f"wrote {OUT_CSV}")

    nd = df[df.detected_frac_morphogen.isna()]
    if len(nd):
        print(f"\n{len(nd)} base-panel genes are not in the morphogen h5ad at all "
              f"(they stay in the panel, they just cannot be scored on this dataset):")
        print("  " + ", ".join(nd.gene.tolist()[:40]))
    low = df[(df.source == "appended") & (df.detected_frac_morphogen < 0.01)]
    if len(low):
        print(f"\n{len(low)} appended genes are detected in under 1% of cells. They are kept, "
              f"but a per-cocktail module score built on them will be noisy:")
        for _, r in low.iterrows():
            print(f"  {r.gene:<10s} {100 * r.detected_frac_morphogen:.4f}%")


if __name__ == "__main__":
    sys.exit(main())
