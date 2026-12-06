#!/bin/bash
# Step 3 of methods/2_09_baselines_cellflow.md: every CellFlow prediction of the embryo benchmark, for the nine models
# cf_{gene,pca,vae}_alnu_s{0,1,2}_it180000 (checkpoint at 180,000 iterations), with the full ODE solve.
# What it does, per model (KINDS):
#   mouse       one-step, six mouse test pairs (Tasks 1, 5)      run_cf_arm_infer.sh -> cellflow_mouse_zarr_infer.py
#   zebra       one-step, five zebrafish test pairs (Tasks 2, 6) cellflow_t3b_infer.py <space> zebra
#   rollmouse   chained rollout, mouse, 18 stages                rollout_baseline.py <tag> mouse
#   rollzebra   chained rollout, zebrafish, 14 stages            rollout_baseline.py <tag> zebrafish
#   t34         E12.5 seed cells -> E13.5 (Tasks 3, 4)           cellflow_t3b_infer.py <space> t3b
# Settings of every call: BASE_SHARED_U=1, BASE_SRC_COND=0, CF_NO_CLIP=1,
# CF_BALANCED=1, CF_MAX_STEPS unset (4096), INFER_FORCE=1 for the one-step calls.
#
#   KINDS, SPACES, SEEDS   narrow the run (defaults: all five kinds, "gene pca vae", "0 1 2")
#   CF_ARMKIND             u (default, the benchmark models) | cond (models trained with BASE_SRC_COND=1; not in the paper)
#   CF_ITER                iteration of the checkpoint (default 180000, the checkpoint that the paper uses)
#   CF_LATENT              own (default): the one-step calls of pca and vae decode with the PCA basis and the VAE
#                          parameters that the training run of each checkpoint wrote (<run>_PCABASIS.pkl,
#                          <run>_VAEPARAMS.pkl). The rollout uses the same files. No other value is accepted.
#   SUBMIT                 command put in front of each call; empty (default) = run one after the other with bash, e.g.
#                          SUBMIT="srun --gres=gpu:1 -c 8 --mem=64G -t 1:30:00"
# Inputs:  checkpoints of step 1; evaluation zarrs, rollout zarrs and the E12.5 seed file of the embryo pipeline
# Outputs: work/baselines/predictions/cellflow/ (layout: see methods/2_00_data_and_software.md); 9 models x
#          (6 + 5 + 18 + 14) files, and t34/ with 9 files
# Resources of the original runs: 1 GPU, 8 CPUs, 64 GB requested, 19 s to 5 min per call (45 calls).
set -e -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../lib/paths.sh"
_CFENV="$(dirname "$(dirname "$(command -v "$CELLFLOW_PY")")")"
export LD_LIBRARY_PATH=$(ls -d "$_CFENV"/lib/python3.*/site-packages/nvidia/*/lib 2>/dev/null | tr '\n' ':')${LD_LIBRARY_PATH:-}
LAT=${CF_LATENT:-own}; IT=${CF_ITER:-180000}; n=0
case $LAT in own) ;; *) echo "bad CF_LATENT $LAT"; exit 1 ;; esac
for SPACE in ${SPACES:-gene pca vae}; do for SEED in ${SEEDS:-0 1 2}; do
  AK=${CF_ARMKIND:-u}; case $AK in u) AB=aln_u; AT=alnu; SC=0 ;; cond) AB=aln_cond; AT=alncond; SC=1 ;; *) echo "bad CF_ARMKIND $AK"; exit 1 ;; esac
  D="$BL_CKPT/cellflow_${SPACE}_abl_${AB}_s${SEED}"; RUN="cf_${SPACE}_abl_${AB}_s${SEED}"; PFX="${RUN}_it${IT}"; TAG="cf_${SPACE}_${AT}_s${SEED}_it${IT}"
  [ -s "$D/checkpoint/sweep/${PFX}_CellFlow.pkl" ] || { echo "NO CKPT $TAG"; exit 1; }
  OWNB="$D/checkpoint/${RUN}_PCABASIS.pkl"; OWNV="$D/checkpoint/${RUN}_VAEPARAMS.pkl"
  MB="$OWNB"; MV="$OWNV"; ZOWN=1
  for K in ${KINDS:-mouse zebra rollmouse rollzebra t34}; do
    if [ "$K" = mouse ] || [ "$K" = zebra ] || [ "$K" = t34 ]; then
      { [ "$SPACE" = pca ] && [ "$K" = mouse -o "$LAT" = own ] && [ ! -s "$MB" ]; } && { echo "missing PCA basis $MB (written by the training run)"; exit 1; }
      { [ "$SPACE" = vae ] && [ ! -s "$MV" ]; } && { echo "missing VAE parameters $MV (written by the training run)"; exit 1; }
    fi
    case $K in
      mouse) CF_ARMDIR="$D" CF_SPACE="$SPACE" CF_PREFIX_="$PFX" CF_CKPT_DIR="$D/checkpoint/sweep" CF_OUT_TAG="$TAG" CF_BASIS="$MB" CF_VAEPARAMS="$MV" \
               BASE_SHARED_U=1 BASE_SRC_COND=$SC CF_NO_CLIP=1 INFER_FORCE=1 ${SUBMIT:-} bash "$HERE/run_cf_arm_infer.sh" ;;
      zebra) CF_SPACE="$SPACE" CF_ARMDIR="$D" CF_CKPT_DIR="$D/checkpoint/sweep" CF_PRED_PREFIX="$PFX" CF_OUT_TAG="$TAG" CF_BASIS="$MB" CF_VAEPARAMS="$MV" CF_LATENT_OWN=$ZOWN \
               BASE_SHARED_U=1 BASE_SRC_COND=$SC CF_BALANCED=1 CF_NO_CLIP=1 INFER_FORCE=1 ${SUBMIT:-} "$CELLFLOW_PY" "$HERE/cellflow_t3b_infer.py" "$SPACE" zebra ;;
      rollmouse) BASE_SHARED_U=1 BASE_SRC_COND=$SC CF_BALANCED=1 CF_NO_CLIP=1 ${SUBMIT:-} "$CELLFLOW_PY" "$HERE/rollout_baseline.py" "$TAG" mouse ;;
      rollzebra) BASE_SHARED_U=1 BASE_SRC_COND=$SC CF_BALANCED=1 CF_NO_CLIP=1 ${SUBMIT:-} "$CELLFLOW_PY" "$HERE/rollout_baseline.py" "$TAG" zebrafish ;;
      t34) CF_ARMDIR="$D" CF_CKPT_DIR="$D/checkpoint/sweep" CF_PRED_PREFIX="$PFX" CF_OUT_TAG="$TAG" CF_BASIS="$MB" CF_VAEPARAMS="$MV" CF_LATENT_OWN=$ZOWN \
               BASE_SHARED_U=1 BASE_SRC_COND=$SC CF_BALANCED=1 CF_NO_CLIP=1 ${SUBMIT:-} "$CELLFLOW_PY" "$HERE/cellflow_t3b_infer.py" "$SPACE" t3b ;;
      *) echo "bad kind $K"; exit 1 ;;
    esac
    n=$((n+1))
  done
done; done
echo "ran or submitted $n call(s)"
