#!/bin/bash
# Step 6 of methods/2_13_temporal_gene_programs.md: the two generated pseudobulk tables of Figure 2D and 2E for the deployed model
# (v2u_hoct_symdrop_latae200r5, seeds 42, 1 and 2).
#
#   bash build_fig2de_pseudobulk.sh
#
# `late` window from the rollout of step 4 of methods/2_13_temporal_gene_programs.md (tag _uonly_td95), `e125` window from the one-step run of step 5 of methods/2_13_temporal_gene_programs.md (tag
# _uonly_1sE13.5). The per-seed files go to a folder of their own (TD_OUTDIR), so that laststep_metrics.py does not read them
# as benchmark models; then the mean over the 3 seeds is written.
# Inputs:  $DEVO_PAPER_WORK/embryo/predictions/<run>/t34/ of the three seeds (steps 4 and 5 of methods/2_13_temporal_gene_programs.md);
#          <T34>/pseudobulk_real_late.npz and pseudobulk_real_e125.npz (step 1 of methods/2_13_temporal_gene_programs.md).
# Outputs: <T34>/fig2de/pseudobulk_gen_late_hoct_symdrop_latae200r5_3seed_td95.npz and
#          <T34>/fig2de/pseudobulk_gen_e125_hoct_symdrop_latae200r5_3seed_tde125.npz (the two files of source_data/embryo/),
#          and the six per-seed files.
# Environment: DEVO_NO_CLIP_GEN is NOT set here (the generated values of these two tables are floored at 0).
# resources used: 16 CPUs, less than 8 GB of 64 GB requested, 8 seconds
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../env.sh"
TD=$DEVO_PAPER_REPO/pipeline/embryo/scoring/t34
O=$DEVO_PAPER_WORK/embryo/scores/t34/fig2de; mkdir -p $O
cd $TD
unset DEVO_NO_CLIP_GEN || true
for s in 42 1 2; do N=v2u_hoct_symdrop_latae200r5_s$s
  TD_OUTDIR=$O python build_pseudobulk_gen.py --window late --model ${N}_uonly_td95
  TD_OUTDIR=$O python build_pseudobulk_gen.py --window e125 --model ${N}_uonly_1sE13.5 --out_tag ${N}_uonly_tde125; done
python avg_seeds_pseudobulk.py --out $O/pseudobulk_gen_late_hoct_symdrop_latae200r5_3seed_td95.npz \
  $O/pseudobulk_gen_late_v2u_hoct_symdrop_latae200r5_s{42,1,2}_uonly_td95.npz
python avg_seeds_pseudobulk.py --out $O/pseudobulk_gen_e125_hoct_symdrop_latae200r5_3seed_tde125.npz \
  $O/pseudobulk_gen_e125_v2u_hoct_symdrop_latae200r5_s{42,1,2}_uonly_tde125.npz
ls -la $O/*3seed*.npz
echo FIG2DE_PB_DONE
