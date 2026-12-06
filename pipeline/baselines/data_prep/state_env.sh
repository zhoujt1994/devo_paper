# Environment of the STATE launchers (helper; sourced by every run_state_*.sh, run_se_*.sh and make_se_t3b_seed.sh).
# What it does: sources lib/paths.sh and defines the locations and programs that are specific to STATE.
# Inputs: STATE_BIN (bin/ folder of the STATE environment; empty = programs from PATH), CUDA_PATH (optional),
#         STATE_SE600M (folder of the SE-600M checkpoint; default $DEVO_PAPER_DATA/state/SE-600M),
#         STATE_DATA_ROOT (default $DEVO_PAPER_WORK/baselines/state_data).
# Outputs: variables SD, SE, ST_PY, ST_CLI. Used by every step of methods/2_10_baselines_state.md.
source "$(dirname "${BASH_SOURCE[0]}")/../lib/paths.sh"
export STATE_DATA_ROOT="${STATE_DATA_ROOT:-$BL_WORK/state_data}"
SD="$STATE_DATA_ROOT"
SE="${STATE_SE600M:-$DEVO_PAPER_DATA/state/SE-600M}"
ST_PY="${STATE_BIN:+$STATE_BIN/}python"
ST_CLI="${STATE_BIN:+$STATE_BIN/}state"
[ -n "$STATE_BIN" ] && export PATH="$STATE_BIN:$PATH"
export PYTHONUNBUFFERED=1
mkdir -p "$SD"
# The original runs put the CUDA 12.6 toolkit and the nvidia wheels of the STATE environment on the library
# paths (pykeops compiles its kernels at first use). Set CUDA_PATH to do the same on another machine.
if [ -n "${CUDA_PATH:-}" ]; then
  export CUDA_PATH
  _NV=""
  [ -n "$STATE_BIN" ] && _NV=$(ls -d "$STATE_BIN"/../lib/python3.12/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')
  export LD_LIBRARY_PATH="$CUDA_PATH/lib64:$CUDA_PATH/targets/x86_64-linux/lib:${_NV}${LD_LIBRARY_PATH:-}"
  export LIBRARY_PATH="$CUDA_PATH/lib64:$CUDA_PATH/lib64/stubs:$CUDA_PATH/targets/x86_64-linux/lib"
  export CPATH="$CUDA_PATH/targets/x86_64-linux/include:$CUDA_PATH/include"
fi
