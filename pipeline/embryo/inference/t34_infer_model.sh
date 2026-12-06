#!/bin/bash
# Step 2 of methods/2_14_celltype_specificity_scores.md: inference of Tasks 3 and 4 for one Devo model of the manifest. One step E12.5 -> E13.5
# from the 12,000 real seed cells of step 1 of methods/2_14_celltype_specificity_scores.md (1,000 per cell type of the panel).
#
#   MODEL=v2u_hoct_symdrop_latae200r5_s42 bash t34_infer_model.sh
#
# The checkpoint and every DEVO_* variable of the model come from scoring/manifest.py (`env`, then `env_by_kind["e125"]`):
# they are not written here. The conditioning mode of the manifest is translated into the flags of t34_run_rollout.sh, which
# would otherwise fall back to its own defaults.
# Inputs:  checkpoint of the model; evaluation zarr and seed file of step 1 of methods/2_14_celltype_specificity_scores.md.
# Outputs: $DEVO_PAPER_WORK/embryo/predictions/<run_name>/t34/pred_<MODEL>_tde125_E13.5_unknown.npy (12,000 x 1,925) and
#          seed_<MODEL>_tde125_unknown.npz.
# resources used: 1 GPU, 8 CPUs, 3.5 GB of 96 GB requested, 3 to 4 minutes per model
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${MODEL:?set MODEL to a manifest model name}"
HERE=$DEVO_PAPER_REPO/pipeline/embryo/inference
SC=$DEVO_PAPER_REPO/pipeline/embryo/scoring
KIND=e125

eval "$(python - "$MODEL" "$KIND" "$SC" <<'PY'
import sys, shlex
sys.path.insert(0, sys.argv[3])
import manifest as M
m = M.BY_NAME[sys.argv[1]]
print(f"FAMILY={m['family']}")
print(f"CKPT={shlex.quote(m['ckpt'] or '')}")
# env_by_kind layers the conditioning mode of this kind of inference on top of the environment of the arm
env = dict(m["env"])
env.update(m.get("env_by_kind", {}).get(sys.argv[2], {}))
for k, v in env.items():
    print(f"export {k}={shlex.quote(str(v))}")
PY
)"
[ "$FAMILY" = "devo" ] || { echo "FATAL: $MODEL is not a Devo model (family $FAMILY); see pipeline/baselines/"; exit 1; }
echo "=== $MODEL | family=$FAMILY kind=$KIND ==="
echo "    ckpt=$CKPT"
env | grep -E "^DEVO_" | grep -v "^DEVO_PAPER_\|^DEVO_PKG" | sed 's/^/    /' || true
{ [ -s "$CKPT" ] && [ "$(stat -c%s "$CKPT")" -gt 1000000 ]; } || { echo "FATAL checkpoint missing or truncated: $CKPT"; exit 1; }

FM=${DEVO_FM:-true}; SCM=${DEVO_SCM:-isolated}; DU=${DEVO_DELTA_U_COND:-true}
ZE=${DEVO_ZINB_EMIT:-}
# The run name of the checkpoint and the model name are not always the same string: a model that reuses the checkpoint of
# another run under its own tag (for example <run>_emean) passes the difference as TAG.
CKRUN=$(basename "$(dirname "$CKPT")")
NTAG=${MODEL#$CKRUN}
_NT=0; [ "${DEVO_NO_TEXT_EMBED:-0}" = "1" ] && _NT=1
_NU=0; [ "${DEVO_NO_U_EMBED:-0}" = "1" ] && _NU=1
echo "    e125 mode: NO_TEXT=$_NT NO_U=$_NU"
NAME="$CKRUN" TAG="$NTAG" NO_TEXT=$_NT NO_U=$_NU FM=$FM SCM=$SCM \
  ZINB_EMIT="$ZE" DEVO_DELTA_U_COND=$DU WINDOW=e125 bash $HERE/t34_run_rollout.sh
echo "T34_INFER_DONE $MODEL"
