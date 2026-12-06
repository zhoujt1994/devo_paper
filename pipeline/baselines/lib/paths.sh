# Locations used by the shell launchers of pipeline/baselines/ (helper; sourced by every launcher).
# It sources pipeline/env.sh and exports the same locations as lib/bpaths.py. Set a variable before
# sourcing to override its default.
#   CELLFLOW_PY   python of the environment that holds CellFlow (default: python)
#   STATE_BIN     bin/ folder of the environment that holds STATE (default: empty, so `state` and `python` come from PATH)
_BL_LIB="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$_BL_LIB/../../env.sh"
export BL_HOME="$(cd "$_BL_LIB/.." && pwd)"                       # pipeline/baselines
export BL_ZARR_DIR="${BL_ZARR_DIR:-$DEVO_PAPER_WORK/embryo/zarr}"
export BL_ATLAS_DIR="${BL_ATLAS_DIR:-$DEVO_PAPER_WORK/embryo/datasets}"
export BL_GF_EMB="${BL_GF_EMB:-$DEVO_PAPER_WORK/embryo/datasets/GPT_embeddings_growth_factor.tsv}"
export BL_TEST_ZARR="${BL_TEST_ZARR:-$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs}"
export BL_TEST_ZARR_ROLL="${BL_TEST_ZARR_ROLL:-$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs_rollout}"
export BL_T34_DIR="${BL_T34_DIR:-$DEVO_PAPER_WORK/embryo/scores/t34}"
export BL_T7_DIR="${BL_T7_DIR:-$DEVO_PAPER_WORK/embryo/scores/t7}"
export BL_WORK="$DEVO_PAPER_WORK/baselines"
export BL_PRED="$BL_WORK/predictions"
export BL_CKPT="$BL_WORK/checkpoints"
export BL_LOGS="$BL_WORK/logs"
export CELLFLOW_PY="${CELLFLOW_PY:-python}"
export STATE_BIN="${STATE_BIN:-}"
export PYTHONPATH="$BL_HOME/lib${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$BL_PRED" "$BL_CKPT" "$BL_LOGS"
