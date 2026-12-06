<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md) | Next: [Mouse brain aging: accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md)
# Mouse brain aging: training, rollout and choice of the pairing rule

**Results section:** Devo predicts region-dependent aging of the mouse brain  
**Paragraph of the main text:** "Most cells of the adult brain keep their identity with age ..."  
**Figures:** S13A, S13B, S13C, S13D

This page trains Devo spatial and Devo no spatial on the stores of
[atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md) (step 5 there) and applies each model to its own
output from a start section through the following ages of its batch. Step 1 trains six models: two models for each of the three
pairing rules. Step 2 selects the age genes on the training mice. Step 3 runs the rollouts and step 4 scores them. Step 5
compares the three pairing rules, and steps 6 and 7 draw Figure S13. The rollouts of the two `ot50` models are the predictions
of all later pages of this section. The wrapper `bash pipeline/aging/inference/aging_3_infer.sh "<arms>" 0` runs steps 2 to 4.

## Step 1. Train Devo spatial and Devo no spatial on each pairing rule

`aging_2_train.sh` starts one process per model. `run_aging_ctonly.sh` sets the recipe through environment variables (table in
[data and software](5_00_data_and_software.md)) and calls `38_train_lung_npy.py`. This script builds the flow-matching model of
the Devo package and runs the training loop of the package on the store, with the data loader `lung_npy_dataset.py`. Devo spatial
(`sp`) receives the mean expression of the 48 nearest cells of the source cell; Devo no spatial (`nosp`) has this embedding set
to zero. Both models receive the cell type and never the brain region. Training runs for 40,000 steps. The paper uses the EMA
weights `model_0.9999.pt`.

```bash
bash pipeline/aging/training/aging_2_train.sh "sp_ot50 nosp_ot50 sp_fwd nosp_fwd sp_rand nosp_rand" "0 1 2 3 4 5"
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_{ot50,fwd,rand}/` (step 5 of [atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md)); `$DEVO_PKG/src/devo`; `$DEVO_PKG/datasets/Bio-Medical-Llama-3-8B_embeddings_*.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/aging/aging_h5ct_latent_{sp,nosp}_{ot50,fwd,rand}/{model.pt,model_0.9999.pt,ckpt_*.pt}`; logs in `$DEVO_PAPER_WORK/aging/logs/`
- **Scripts:** [`pipeline/aging/training/aging_2_train.sh`](../pipeline/aging/training/aging_2_train.sh), [`pipeline/aging/training/run_aging_ctonly.sh`](../pipeline/aging/training/run_aging_ctonly.sh), [`pipeline/aging/training/38_train_lung_npy.py`](../pipeline/aging/training/38_train_lung_npy.py), [`pipeline/aging/training/lung_npy_dataset.py`](../pipeline/aging/training/lung_npy_dataset.py)
- **Resources:** 1 GPU per model, 10 loader workers

## Step 2. Rank the genes by their association with age

The 300 genes are ranked on the training mice only. Per group (cell type in subregion, at least 20 cells in a section, at least
5 training sections per batch) and gene, the Spearman correlation between the age of the section and the group mean is computed
within each batch and averaged over the two batches. The rank of a gene is the median absolute value over groups. The top 50
genes are the age genes of Figure 5. With `DEVO_AG_RANK_ONLY=1` the script writes the ranking and stops; step 3 needs the top
16 genes for its dump.

```bash
DEVO_AG_RANK_ONLY=1 python pipeline/aging/scoring/136_aging_gene_rescore.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/{X.npy,meta.json,meta.parquet}`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/age_gene_ranking.csv`
- **Scripts:** [`pipeline/aging/scoring/136_aging_gene_rescore.py`](../pipeline/aging/scoring/136_aging_gene_rescore.py)

## Step 3. Run the rollouts

A rollout starts from every cell of a real section and goes through the consecutive ages of its batch. Each prediction is the
source of the next prediction. Every cell keeps its position in the start section, and the mean of its 48 neighbours is computed
again from the generated cells, so no real data are used after the start. The wrapper sets six start sections
(`DEVO_RO_ROLL`: mice 1, 7, 53, 57, 75 and 80) and the scored final sections (`DEVO_RO_TARGETS=7,11,46,57,61,80,86,93`), which
gives 13 scored rollouts. The rollouts from mice 7 and 57 are the two long rollouts. A ridge regression (alpha 10, on source,
neighbour mean, age gap and age gap x cell type) is fitted on the training pairs and rolled out the same way. Sampler: Heun,
10 steps, bf16, torch seed 1003 per rollout, EMA weights.

```bash
bash pipeline/aging/inference/aging_3_infer.sh "sp_ot50 nosp_ot50 sp_fwd nosp_fwd sp_rand nosp_rand" 0   # runs steps 2, 3 and 4
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/`; `$DEVO_PAPER_WORK/aging/aging_h5ct_latent_<arm>/model_0.9999.pt` (step 1); `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/age_gene_ranking.csv` (step 2)
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/<run>/niche_means.pkl` (group means per rollout, final section and model), `<run>/rollout_dump.pkl` (every step: group means of all genes, and values of the top 16 age genes for 8,000 start cells, seed 0), `<run>/{rollout_groups.csv,rollout_summary.csv}`; `results/aging_rollout_h5ct/lr_preds.pkl` (ridge regression)
- **Scripts:** [`pipeline/aging/inference/134_aging_rollout_eval.py`](../pipeline/aging/inference/134_aging_rollout_eval.py), [`pipeline/aging/inference/aging_3_infer.sh`](../pipeline/aging/inference/aging_3_infer.sh)
- **Resources:** 1 GPU

## Step 4. Score the rollouts of the six models

For every model, rollout and group, the script computes the Pearson r over genes between the predicted change (mean prediction
minus mean of the start section) and the real change (mean of the real final section minus mean of the start section). It
computes this for all genes, for the 50 age genes and for the 50 age genes of the group. `DEVO_AG_ARMS` names the models. This
call names all six models, because step 5 compares them. Step 1 of
[accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md) writes the same file again for
two models, so step 5 must run before it.

```bash
DEVO_AG_ARMS=aging_h5ct_latent_sp_ot50,aging_h5ct_latent_nosp_ot50,aging_h5ct_latent_sp_fwd,aging_h5ct_latent_nosp_fwd,aging_h5ct_latent_sp_rand,aging_h5ct_latent_nosp_rand \
  python pipeline/aging/scoring/136_aging_gene_rescore.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/<run>/niche_means.pkl` of the six runs (step 3); `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_fwd/`
- **Outputs:** `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/{aging_gene_groups.csv,aging_gene_summary.csv}` with six models
- **Scripts:** [`pipeline/aging/scoring/136_aging_gene_rescore.py`](../pipeline/aging/scoring/136_aging_gene_rescore.py)

## Step 5. Compare the three pairing rules

Per pairing rule and training transition, the script computes the locality of the pairs: the fraction of pairs that stay in the
region of the source cell, the median distance of a pair after registration, and the fraction of target cells that are used.
Per source group with at least 50 cells, it computes the fidelity: the Pearson r over genes between the mean change that the
pairs teach (mean paired target minus mean source) and the real change of the section, and the ratio of their sizes. Pair links
of 300 astrocytes of the transition 61 to 70 are stored for the drawing (seed 0). The benchmark table holds, per rollout and
model, the mean over groups of the scores of step 4.

```bash
python pipeline/aging/scoring/prep_aging_matching.py
```

- **Inputs:** `$DEVO_PAPER_WORK/aging/datasets/aging_h5ct_{fwd,ot50,rand}/train_pairs.parquet`, `aging_h5ct_fwd/{X.npy,xy.npy,meta.parquet,registration.csv}`; `$DEVO_PAPER_WORK/aging/results/aging_rollout_h5ct/aging_gene_groups.csv` with six models (step 4)
- **Outputs:** `$DEVO_PAPER_WORK/aging/tables/aging/supp_matching_{locality.csv,fidelity.csv,links.npz,benchmark.csv}` (copies in `source_data/aging/`)
- **Scripts:** [`pipeline/aging/scoring/prep_aging_matching.py`](../pipeline/aging/scoring/prep_aging_matching.py)

## Step 6. Draw Figure S13A

Figure S13A shows the source section (bottom) and the target section (top) of three training transitions, with 300
optimal-transport pairs drawn as lines and cells coloured by cell type. The script draws one composite page with eight
sub-panels (a to h), and Figure S13A is sub-panel a, which is the part shown here. Sub-panels c, e and f repeat Figures S13B,
S13D and S13C (step 7). The other sub-panels are further views of the pairs and are not part of the figure.

![Figure S13A](img/FigureS13/figS13a_pairs.png)

```bash
python code/aging/draw_figS13_composite.py
```

- **Inputs:** `source_data/aging/{meta.json,supp_align_links.npz,supp_align_registration.csv,supp_align_mantel.csv,supp_align_coherence.csv}` (step 6 of [atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md)); `source_data/aging/supp_matching_{links.npz,locality.csv,fidelity.csv,benchmark.csv}` (step 5)
- **Outputs:** `panels/FigureS13/figS13_composite.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_figS13_composite.py`](../code/aging/draw_figS13_composite.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Step 7. Draw Figures S13B to S13D

Figure S13B shows the pairs of 300 astrocytes between the sections at 6.6 and 15.8 months under the three rules (nearest cell,
balanced optimal transport, random), drawn on the target section; the title gives the median pair distance.

![Figure S13B](img/FigureS13/figS13b_links.png)

Figure S13C shows violins of the section delta-PCC over the 50 age genes for the linear regression and for Devo no spatial and
Devo spatial trained on the pairs of each rule (13 rollouts). The brackets give the number of rollouts won and the P value of a
two-sided Wilcoxon signed-rank test, which the script computes.

![Figure S13C](img/FigureS13/figS13c_benchmark.png)

Figure S13D shows violins of the Pearson r over genes between the mean change of the paired cells and the real mean change, per
training transition and group (left axes). The right axes (size of the paired change) are not part of the figure.

![Figure S13D](img/FigureS13/figS13d_fidelity.png)

```bash
python code/aging/draw_figS13_pairing.py
```

- **Inputs:** `source_data/aging/{meta.json,supp_matching_links.npz,supp_matching_locality.csv,supp_matching_fidelity.csv,supp_matching_benchmark.csv}` (step 5)
- **Outputs:** `panels/FigureS13/{figS13b_links,figS13c_benchmark,figS13d_fidelity}.{svg,pdf,png}`
- **Scripts:** [`code/aging/draw_figS13_pairing.py`](../code/aging/draw_figS13_pairing.py)
<!-- nav -->
[Contents](README.md) | Previous: [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md) | Next: [Mouse brain aging: accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md)
