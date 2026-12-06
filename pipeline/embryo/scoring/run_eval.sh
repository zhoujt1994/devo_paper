#!/bin/bash
# All scoring steps of the embryo benchmark in execution order, from the predictions to the tables of source_data/embryo/
# (pages methods/2_06 to methods/2_19). CPU only. The inference steps need a GPU and are run before, one model at a time:
#
#   MODEL=<name> KIND=mouse bash ../inference/run_benchmark_inference.sh     step 1 of methods/2_05_embryo_benchmark_inference.md (also KIND=zebra)
#   python ../inference/t34_make_seed.py; MODEL=<name> bash ../inference/t34_infer_model.sh         steps 1 and 2 of methods/2_14_celltype_specificity_scores.md
#   NAME=<run> bash ../inference/t34_run_rollout_late.sh; NAME=<run> bash ../inference/t34_run_onestep_late.sh   steps 4 and 5 of methods/2_13_temporal_gene_programs.md
#   python ../inference/build_steer_sources.py; MODEL=<name> bash ../inference/run_steer_infer.sh   steps 2 and 3 of methods/2_17_steering.md
#
#   bash run_eval.sh                     every stage below
#   STAGES="t7 cache" bash run_eval.sh   any subset of: ref t12 t34 fig2de t7 t56 s3 textgen cache
#
# Order of the original evaluation driver: Tasks 1 and 2 first (they store the cell type labels that Tasks 5 and 6 read),
# then Tasks 3 and 4, Task 7, Tasks 5 and 6 with the per-model store of all tables, then the tables that are built from the
# score tables (Figure S3, Figure 2G, text generators, score cache, ablation tables).
# Each sub-launcher pins its own environment variables; none is set here.
#
# Inputs:  $DEVO_PAPER_WORK/embryo/predictions/, $DEVO_PAPER_WORK/baselines/predictions/ (pipeline/baselines/),
#          $DEVO_PAPER_WORK/embryo/datasets/, $DEVO_PAPER_WORK/embryo/zarr/
# Outputs: $DEVO_PAPER_WORK/embryo/scores/ (see scoring/eval_paths.py)
#
# resources used: CPU only; largest measured steps: Tasks 5 and 6 14.1 GB and 18 minutes, Tasks 1 and 2 9.4 GB per stage
# pair, Figure S3 embedding 11.9 GB and 5 minutes on 16 CPUs.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../env.sh"
S="$DEVO_PAPER_REPO/pipeline/embryo/scoring"
STAGES="${STAGES:-ref t12 t34 fig2de t7 t56 s3 textgen cache}"
has() { case " $STAGES " in *" $1 "*) return 0;; *) return 1;; esac }

if has ref; then      # steps 1 and 2 of methods/2_06_expression_change_scores.md and steps 1 to 3 of methods/2_13_temporal_gene_programs.md: reference files computed from real cells only
  python "$S/t12/compute_ranksum_degs.py"
  python "$S/t12/compute_ranksum_degs.py" --mode perct
  python - <<PY | while read -r SP ST; do python "$S/t12/build_ct_pca_cache.py" "$SP" "$ST"; done
import sys
sys.path.insert(0, "$DEVO_PAPER_REPO/pipeline/embryo/inference")
import stages
for st in stages.MOUSE_STAGE_CHAIN: print("mouse", st)
for st in stages.ZEBRAFISH_STAGE_CHAIN: print("zebrafish", st)
PY
  (cd "$S/t34" && python build_pseudobulk.py --window late && python build_pseudobulk.py --window e125 --n_reps 6 \
     && python select_genes.py --window late --per_block 7 \
     && python select_nonmono.py --window late --mode reversal_last --all_genes)
fi
if has t12; then bash "$S/t12/run_score_t12.sh"; fi                 # step 2 of methods/2_05_embryo_benchmark_inference.md and steps 3 to 5 of methods/2_06_expression_change_scores.md
if has t34; then bash "$S/t34/run_t34_score.sh"; fi                 # step 3 of methods/2_14_celltype_specificity_scores.md
if has fig2de; then bash "$S/t34/build_fig2de_pseudobulk.sh"; fi    # step 6 of methods/2_13_temporal_gene_programs.md
if has t7; then bash "$S/t7/run_t7_score.sh"; fi                    # steps 5 and 6 of methods/2_17_steering.md
if has t56; then                                                    # steps 1 to 4 of methods/2_15_celltype_transitions.md and step 1 of methods/2_18_score_cache_and_benchmark_figures.md
  bash "$S/t56/run_t56.sh"
  python "$S/t56/reduce_fig2g_tables.py"
fi
if has s3; then                                                     # steps 1 and 3 of methods/2_12_rollout_horizon_and_embedding.md
  python "$S/s3/compute_s3_values.py"
  python "$S/s3/embed_tsne_3methods.py"
fi
if has textgen; then python "$S/cache/score_textgen_tasks.py"; fi   # step 2 of methods/2_18_score_cache_and_benchmark_figures.md
if has cache; then                                                  # steps 3 and 4 of methods/2_18_score_cache_and_benchmark_figures.md and step 1 of methods/2_19_ablation.md
  python "$S/cache/fan_out_t34.py" --with_balanced
  python "$S/cache/build_model_cache.py"
  python "$S/cache/make_ablation_scores.py"
fi
echo "EVAL_SCORING_DONE [$STAGES]"
