#!/bin/bash
# Step 1 of methods/2_09_baselines_cellflow.md: train one CellFlow model (the single CellFlow training launcher).
# What it does: sets the data and sampling switches that every benchmark model shares and calls the training
#               script of the space (cellflow_xspecies.py for gene, cellflow_pca.py, cellflow_vae.py).
#
#   CF_SPACE=gene|pca|vae   REQUIRED.
#   CF_ABL=<name>           REQUIRED. Run name suffix; the benchmark models use aln_u_s<seed>.
#   CF_SEED, CF_TRAIN_SEED  seed of the parameter initialisation / of the batch order and step noise.
#   BASE_SHARED_U, BASE_SRC_COND, CF_TUTORIAL_ARCH   conditioning and architecture (benchmark: 1, 0, 0).
#   CF_TOTAL                iterations (benchmark: 300000);  CF_SWEEP_EVERY  checkpoint interval (benchmark: 60000).
#
# Inputs:  work/embryo/zarr/devo_{mouse,zebrafish,human}_ot_alltime_data.zarr
# Outputs: work/baselines/checkpoints/cellflow_<space>_abl_<CF_ABL>/checkpoint/
#            sweep/cf_<space>_abl_<CF_ABL>_it<N>_CellFlow.pkl  (N = 60000 ... 300000; the paper uses N = 180000)
#            cf_<space>_abl_<CF_ABL>_PCABASIS.pkl (pca), cf_<space>_abl_<CF_ABL>_VAEPARAMS.pkl (vae),
#            cf_<space>_abl_<CF_ABL>_CellFlow.pkl and _BEST_CellFlow.pkl (not used)
# Resources of the original runs: 1 GPU, 12 CPUs, 200 GB requested, 8 h limit; 60,000 iterations of the gene model took 686 s.
#   CellFlow has no resume path: a run that is interrupted starts again from iteration 0.
#   One unstripped checkpoint of the gene model is about 16 GB (it holds the training matrix); see strip_cf_checkpoint.py.
# Software: cellflow-tools 0.0.10.dev2 with configs/cellflow_local_patch.diff. Without the patch CF_TRAIN_SEED is ignored
#   silently and the three seeds see the same batch sequence.
set -e
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/paths.sh"
: "${CF_SPACE:?set CF_SPACE=gene|pca|vae}" "${CF_ABL:?set CF_ABL=<run name suffix>}"
# The original runs put the nvidia wheels of the CellFlow environment on the library path (jax on GPU).
_CFENV="$(dirname "$(dirname "$(command -v "$CELLFLOW_PY")")")"
export LD_LIBRARY_PATH=$(ls -d "$_CFENV"/lib/python3.*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}
export CF_RANDOM_PAIRS=1
# CF_BALANCED=1: every species supplies the same share of training steps (lib/cf_balanced_sampler.py).
# The held-out cell types need no switch: the training scripts remove them on the target side by default
# (log line "HELDOUT_CT target-side: N rows dropped from TRAINING").
export CF_BALANCED=1
export CF_SEED=${CF_SEED:-0} CF_MAXC=${CF_MAXC:-20000}
ARM=cellflow_${CF_SPACE}_abl_${CF_ABL}
export CF_PREFIX=cf_${CF_SPACE}_abl_${CF_ABL}
export CF_OUT_DIR=$BL_CKPT/$ARM/checkpoint
export CF_SWEEP_DIR=$BL_CKPT/$ARM/checkpoint/sweep
mkdir -p "$CF_OUT_DIR" "$CF_SWEEP_DIR"
SCRIPT=$( [ "$CF_SPACE" = gene ] && echo cellflow_xspecies.py || echo cellflow_${CF_SPACE}.py )
echo "=== CellFlow $CF_SPACE $CF_ABL | shared_u=${BASE_SHARED_U} src_cond=${BASE_SRC_COND} arch=${CF_TUTORIAL_ARCH} ==="
# The second argument is the chunk, and the training scripts write a sweep checkpoint only at chunk boundaries,
# so the chunk is the sweep interval (it falls back to the total when no sweep is requested).
"$CELLFLOW_PY" "$HERE/$SCRIPT" ${CF_TOTAL:-30000} ${CF_CHUNK:-${CF_SWEEP_EVERY:-${CF_TOTAL:-30000}}}
echo "CF_ABL_DONE $CF_ABL"
