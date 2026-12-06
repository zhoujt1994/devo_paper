"""Locations used by the baseline scripts (helper module; used by the steps of methods/2_07 to methods/2_11).

Every path of this group is defined here, so that a location that another group writes can be changed
in one place. Each location can be overridden by the environment variable named in the right column.

Inputs written by other groups
    ZARR_DIR        work/embryo/zarr/             devo_<species>_ot_alltime_data.zarr, the training zarr       BL_ZARR_DIR
    ATLAS_DIR       work/embryo/datasets/            <species>_data/seurat_object_<stage>_processed.h5ad          BL_ATLAS_DIR
    GF_EMB          work/embryo/datasets/GPT_embeddings_growth_factor.tsv  text embedding per cell type BL_GF_EMB
    TEST_ZARR       work/embryo/scores/ref/test_zarrs/    <src>_<tgt>_unknown.zarr, 2,500 source cells per pair        BL_TEST_ZARR
    TEST_ZARR_ROLL  work/embryo/scores/ref/test_zarrs_rollout/  rollout_<start>_to_<end>_unknown.zarr                     BL_TEST_ZARR_ROLL
    T34_DIR         work/embryo/scores/t34/       seed_t34_e125_exact.npz, pseudobulk_real_late.npz            BL_T34_DIR
    T7_DIR          work/embryo/scores/t7/        files of the steering task (Task 7)                          BL_T7_DIR

Outputs of this group
    BL              work/baselines/
    PRED            work/baselines/predictions/   <method>/pred_<tag>_<target>_unknown.npy  (layout: see methods/2_00_data_and_software.md)
    CKPT            work/baselines/checkpoints/   <run>/
    CONFIGS         pipeline/baselines/configs/   small text files that the scripts read
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK, SRC, REPO  # noqa: E402,F401


def _p(var, default):
    return Path(os.environ.get(var, default))


ZARR_DIR = _p("BL_ZARR_DIR", WORK / "embryo" / "zarr")
ATLAS_DIR = _p("BL_ATLAS_DIR", WORK / "embryo" / "datasets")
GF_EMB = _p("BL_GF_EMB", WORK / "embryo" / "datasets" / "GPT_embeddings_growth_factor.tsv")
TEST_ZARR = _p("BL_TEST_ZARR", WORK / "embryo" / "scores" / "ref" / "test_zarrs")
TEST_ZARR_ROLL = _p("BL_TEST_ZARR_ROLL", WORK / "embryo" / "scores" / "ref" / "test_zarrs_rollout")
T34_DIR = _p("BL_T34_DIR", WORK / "embryo" / "scores" / "t34")
T7_DIR = _p("BL_T7_DIR", WORK / "embryo" / "scores" / "t7")

BL = WORK / "baselines"
PRED = BL / "predictions"
CKPT = BL / "checkpoints"
CONFIGS = Path(__file__).resolve().parents[1] / "configs"
STAGE_U = _p("DEVO_STAGE_U_PATH", CONFIGS / "stage_U_label_v2_alltime.tsv")


def alltime_zarr(species):
    """Training zarr of one species (all time points; the frame axis carries the train / held-out split)."""
    return ZARR_DIR / f"devo_{species}_ot_alltime_data.zarr"


def atlas_h5ad(species, stage):
    """Processed atlas of one stage: 1,925 genes, log1p of counts scaled to 10,000 per cell."""
    return ATLAS_DIR / f"{species}_data" / f"seurat_object_{stage}_processed.h5ad"


def pred_dir(method, sub=None):
    """Folder of the predictions of one method; `sub` is `t34` or `t7` for those tasks. The folder is created."""
    d = PRED / method / sub if sub else PRED / method
    d.mkdir(parents=True, exist_ok=True)
    return d
