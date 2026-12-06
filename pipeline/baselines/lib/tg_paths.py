"""Locations of the text-conditioned generators C2S and InstructCell (helper module;
methods/2_11_baselines_text_generators.md).

    TG            work/baselines/textgen/                    intermediates of the generators
    TG_DATA       work/baselines/textgen/data/               <species>_c2s_train_raw.h5ad, <species>_c2s_gt_adata.h5ad
    TG_BENCH      work/baselines/textgen/bench/              slope and intercept of the C2S rank-to-expression fit
    TG / allct    work/baselines/textgen/allct/              generations that were prompted with the stage only
    gen_h5ad()    work/baselines/predictions/textgen/<model>/generated_<species>_<key>.h5ad
                  <model> = c2s_zeroshot | c2s_ft | instructcell ; <key> = zeroshot | ft | instructcell
    RAWCOUNT_ZARR_DIR  raw-count training zarr devo_<species>_ot_training_data.zarr
                       (default work/embryo/zarr_rawcount/; override BL_RAWCOUNT_ZARR_DIR)
    INSTRUCTCELL_REPO  checkout of the InstructCell repository (environment variable INSTRUCTCELL_REPO; no default)
"""
import os
from pathlib import Path

import bpaths

TG = bpaths.BL / "textgen"
TG_DATA = TG / "data"
TG_BENCH = TG / "bench"
RAWCOUNT_ZARR_DIR = Path(os.environ.get("BL_RAWCOUNT_ZARR_DIR", bpaths.WORK / "embryo" / "zarr_rawcount"))
INSTRUCTCELL_REPO = os.environ.get("INSTRUCTCELL_REPO", "")
IC_VOCAB = os.path.join(INSTRUCTCELL_REPO, "exp_log", "gene_vocab.npy")
MODEL_DIR = {"zeroshot": "c2s_zeroshot", "ft": "c2s_ft", "instructcell": "instructcell"}


def gen_h5ad(species, key):
    """Path of the h5ad of generated cells that the text-generator scorer reads."""
    return bpaths.pred_dir("textgen") / MODEL_DIR[key] / f"generated_{species}_{key}.h5ad"
