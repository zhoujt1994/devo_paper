#!/bin/bash
# Task 7 steering inference of one Devo model over the eight source populations (step 3 of methods/2_17_steering.md).
#
#   MODEL=v2u_hoct_symdrop_latae200r5_s42 bash run_steer_infer.sh
#
# MODEL is a name of scoring/manifest.py (family devo). For each of the 8 source configurations of
# scoring/t7/ladder_config.py the script calls run_distal_swap.py, which generates 250 cells per forced fate.
# The checkpoint, the conditioning mode and every DEVO_* variable of the model come from one line of
# `ladder_config.py --models`, which is built from the manifest (`env`, with `env_by_kind[gfswap]` on top):
#   mode 0   stage text and stage scalar u both present
#   mode 1   u only (DEVO_NO_TEXT_EMBED=1): the models trained with symmetric dropout of the stage text and of u
#   mode 2   stage text only (DEVO_NO_U_EMBED=1); mode 3: DEVO_NO_TEXT_EMBED=1 and DEVO_NO_DELTA_U=1 (no model of the
#            manifest uses 2 or 3)
# Fixed for every model: DEVO_FM_STEPS=50, the stage scalar table and the stage text table of all stages.
#
# Inputs:  $DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step<N>.pt
#          $DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs/<source>.zarr   (step 2 of methods/2_17_steering.md)
#          $DEVO_PAPER_WORK/embryo/datasets/                           conditioning tables
# Outputs: $DEVO_PAPER_WORK/embryo/predictions/<run_name>/steer/pred_<name>_<source tag>_<fate>.npy
#          (<name> = MODEL without the prefix `v2u_`; 42 files per model: 34 forced fates over the 8 sources and the
#          fate `unknown` once per source)
# Existing predictions are generated again and replaced. The noise is seeded (torch seed 0 before every fate).
#
# resources used: 1 GPU, 24 CPUs, 96 GB allocated (peak memory 1.6 GB); 2 min 17 s per model for the 8 configurations
set -e
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
: "${MODEL:?set MODEL to a model name of scoring/manifest.py}"
: "${DEVO_PKG:?set DEVO_PKG to the checkout of the Devo package}"
HERE="$DEVO_PAPER_REPO/pipeline/embryo/inference"
T7="$DEVO_PAPER_REPO/pipeline/embryo/scoring/t7"
SC="$DEVO_PAPER_REPO/pipeline/embryo/scoring"
export PYTHONPATH="$DEVO_PKG${PYTHONPATH:+:$PYTHONPATH}"

NAME=$(python "$SC/manifest.py" --pred_name "$MODEL" T7)
[ -n "$NAME" ] || { echo "FATAL: no Task 7 name for $MODEL"; exit 1; }
EMBED=$(python -c "import sys; sys.path.insert(0, '$SC'); import eval_paths as P; print(P.EMBED)")
NCFG=$(cd "$T7" && T7_MODELS= python -c 'import ladder_config as L; print(len(L.CONFIGS))')
case "$NCFG" in ''|*[!0-9]*) echo "FATAL: bad number of configurations '$NCFG'"; exit 1 ;; esac
IFS='|' read -r _N CK MODE XENV < <(T7_MODELS="$NAME" python "$T7/ladder_config.py" --models)
[ "$_N" = "$NAME" ] || { echo "FATAL: $NAME is not a row of ladder_config.MODELS"; exit 1; }
[ "$CK" = "BASELINE" ] && { echo "FATAL: $NAME is a comparison row (predictions come from pipeline/baselines/)"; exit 1; }
[ -s "$CK" ] || { echo "FATAL: checkpoint missing: $CK"; exit 1; }

# Clear every per-model variable, then apply only the mode and the environment of this model.
unset DEVO_ZSCORE_STATS DEVO_NO_TEXT_EMBED DEVO_NO_U_EMBED DEVO_NO_DELTA_U DEVO_ZINB_EMIT \
      DEVO_DISEASE_EMBED_PATH DEVO_BATCH_KEY_PRE DEVO_INFER_BATCH_KEY DEVO_STAGE_EMBED_PATH \
      DEVO_GF_EMBED_PATH DEVO_SPECIES_EMBED_PATH DEVO_SCM DEVO_FM DEVO_DELTA_U_COND \
      DEVO_LATENT DEVO_LATENT_K DEVO_LATENT_BASIS DEVO_SRC_POOL_K DEVO_SAMPLE_CLAMP || true
export DEVO_FM_STEPS=50
export DEVO_STAGE_U_PATH="$EMBED/stage_U_label_v2_alltime.tsv"
export DEVO_STAGE_EMBED_PATH="$EMBED/GPT_embeddings_stage_alltime.tsv"
[ "$MODE" = "1" ] && export DEVO_NO_TEXT_EMBED=1
[ "$MODE" = "2" ] && export DEVO_NO_U_EMBED=1
[ "$MODE" = "3" ] && { export DEVO_NO_TEXT_EMBED=1; export DEVO_NO_DELTA_U=1; }
if [ -n "${XENV:-}" ]; then
  IFS=';' read -ra _KV <<< "$XENV"
  for kv in "${_KV[@]}"; do [ -n "$kv" ] && export "$kv"; done
fi
echo "=== $MODEL | Task 7 name $NAME | mode=$MODE | ckpt=$CK ==="
env | grep -E "^DEVO_" | sed 's/^/    /' || true

OUT=$(python -c "import sys; sys.path.insert(0, '$T7'); import ladder_config as L; print(L.pred_dir('$NAME'))")
mkdir -p "$OUT"; START="$OUT/.start_$NAME"; touch "$START"
for CFG in $(seq 0 $((NCFG-1))); do
  IFS='|' read -r SRC SRCCT DTAG TARGETS < <(python "$T7/ladder_config.py" "$CFG")
  echo "--- config $CFG: source=$DTAG cell type=$SRCCT fates=$TARGETS ---"
  [ -d "$SRC.zarr" ] || { echo "FATAL: source zarr missing: $SRC.zarr (step 2 of methods/2_17_steering.md)"; exit 1; }
  python "$HERE/run_distal_swap.py" "$NAME" "$CK" "$SRC" "$SRCCT" "$DTAG" "$TARGETS"
done

# Completion is judged by the files: every expected file must exist and be newer than the start of this run
# (34 forced fates over the 8 configurations plus `unknown` for each = 42 files).
python - "$NAME" "$START" <<'PY'
import os, sys
sys.path.insert(0, os.path.join(os.environ["DEVO_PAPER_REPO"], "pipeline", "embryo", "scoring", "t7"))
import ladder_config as L
name, start = sys.argv[1], os.path.getmtime(sys.argv[2])
slug = lambda f: f.replace('/', '_').replace(' ', '')
want = [L.pred_file(name, c["tag"], slug(f)) for c in L.CONFIGS for f in c["targets"] + ["unknown"]]
bad = [p for p in want if not os.path.exists(p) or os.path.getmtime(p) < start]
if bad:
    sys.exit(f"FATAL: {len(bad)} of {len(want)} prediction files are missing or older than this run, first: {bad[0]}")
print(f"STEER_INFER_DONE {name} ({len(want)} files in {L.pred_dir(name)})")
PY
rm -f "$START"
