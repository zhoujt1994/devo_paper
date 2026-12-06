"""Locations used by the embryo inference and scoring scripts (pages methods/2_05 to methods/2_19).

Every script under pipeline/embryo/inference/ and pipeline/embryo/scoring/ takes its folders from this module, so that the step
that writes a file and the steps that read it use the same path. Nothing is computed here.

Inputs written by other parts of the pipeline
    CKPT        checkpoints of the Devo models, <run_name>/model_step<N>.pt          (methods/2_04_embryo_training.md)
    ZARR        training and evaluation zarr stores of the optimal-transport chain   (methods/2_01 to 2_03, data preparation)
    ATLAS       processed atlases, $DEVO_PAPER_WORK/embryo/datasets/<species>_data/seurat_object_<stage>_processed.h5ad and
                human_data/human_embryo_processed.h5ad (methods/2_01 to 2_03, data preparation)
    EMBED       conditioning tables (text embeddings, one-hot tables, stage scalar u); the same folder as ATLAS
    BASE_PRED   predictions of the comparison methods, <method>/pred_<tag>_<target>_unknown.npy   (pipeline/baselines/)

Outputs of the inference and scoring steps
    PRED        predictions of the Devo models, <run_name>/pred_<tag>_<target>_unknown.npy (one-step and rollout),
                <run_name>/t34/ (Tasks 3 and 4), <run_name>/steer/ (Task 7)
    PRED_ALL    one flat folder of links to every benchmark prediction of PRED and BASE_PRED (written by link_predictions.py);
                the scorers of Tasks 1, 2, 5 and 6 read this folder
    SCORES      every score table; sub-folders below
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK, SRC  # noqa: E402,F401

EMB = WORK / "embryo"
CKPT = EMB / "checkpoints"
ZARR = EMB / "zarr"
ATLAS = EMB / "datasets"
EMBED = EMB / "datasets"
PRED = EMB / "predictions"
PRED_ALL = EMB / "pred_all"
BASE_PRED = WORK / "baselines" / "predictions"

SCORES = EMB / "scores"
REF = SCORES / "ref"                    # reference intermediates computed from real cells only
DEGS = REF / "degs"                     # <source>_<target>.npz, temporal genes of one stage pair
DEGS_PERCT = REF / "degs_perct"         # <source>_<target>.pkl, temporal genes per cell type
CT_PCA_CACHE = REF / "ct_pca_cache"     # <species>_<stage>.joblib, scaler + PCA + neighbour index for cell type assignment
TEST_ZARRS = REF / "test_zarrs"         # evaluation zarr stores of the held-out stage pairs
TEST_ZARRS_ROLLOUT = REF / "test_zarrs_rollout"   # evaluation zarr stores of the rollout and of Tasks 3 and 4
CT_LABEL_CACHE = SCORES / "ct_label_cache"   # assigned cell types of generated cells, shared by Tasks 1, 2, 5 and 6
STORE = SCORES / "store"                # <task>/<pair>/<model>.csv, one file per scored model
T12 = SCORES / "t12"                    # ev_{mouse,mouseroll,zebra,zebraroll}_<target>.csv
T34 = SCORES / "t34"                    # pseudobulk files and laststep_onestep_anova.csv
T56 = SCORES / "t56"                    # ct_alignment*.csv, ct_matrices*.npz
T7 = SCORES / "t7"                      # fidelity_metrics_noclip.csv, pairwise_metrics_noclip.csv, steer_split_*.csv
MODEL_CACHE = SCORES / "model_cache"    # unified per-model cache
TEXTGEN = SCORES / "textgen"            # textgen_{t1,t3b,t6,t6_pairwise}.csv of the text generators
S3 = SCORES / "s3"                      # values and embedding of Figure S3
S6 = SCORES / "s6"                      # fate attribution of Figure S6
CONFIGS = Path(__file__).resolve().parents[1] / "configs_eval"


def mkdir(p):
    """Create the folder p (and parents) and return it."""
    Path(p).mkdir(parents=True, exist_ok=True)
    return Path(p)
