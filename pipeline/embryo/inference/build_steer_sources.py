"""Source zarr stores of Task 7 that come from the mouse atlas stages (step 2 of methods/2_17_steering.md).

Five of the eight source configurations of scoring/t7/ladder_config.py read the evaluation zarr store of a seen stage pair,
<source stage>_<next stage>_unknown.zarr. In the original analysis these stores were written by run_inference.py during the
one-step inference of the seen stage pairs; this script calls the same function, run_inference.create_test_zarr, for the five
pairs only, so that Task 7 does not need that inference. An existing complete store is kept.

The two remaining configurations (rNE8.0 and spM8.0) read `mouse_unseen_bifur825.zarr` and `splanchnic_e8_e825.zarr`, two older
stores of E8.0 cells that this script does not write (see step 2 of methods/2_17_steering.md).

Inputs
  eval_paths.ATLAS/mouse_data/seurat_object_<stage>_processed.h5ad   source and target stage of each pair
Outputs
  eval_paths.TEST_ZARRS/{E5.5_E6.25,E6.25_E6.5,E6.5_E6.75,E7.0_E7.25,E7.25_E7.5}_unknown.zarr   2,500 cells each

    python build_steer_sources.py        (needs PYTHONPATH=$DEVO_PKG; CPU only)
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_inference as RI  # noqa: E402

# (source stage, next stage): the pairs whose store a configuration of ladder_config.CONFIGS names
PAIRS = [("E5.5", "E6.25"), ("E6.25", "E6.5"), ("E6.5", "E6.75"), ("E7.0", "E7.25"), ("E7.25", "E7.5")]

if __name__ == "__main__":
    for cond, target in PAIRS:
        RI.create_test_zarr(cond, target, "unknown", "mouse")
        p = f"{RI.TEST_ZARR_DIR}/{cond}_{target}_unknown.zarr"
        assert os.path.isdir(p) and RI._zarr_is_complete(p), f"store not written: {p}"
        print(f"ok {p}", flush=True)
