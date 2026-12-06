<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: data and software](6_00_data_and_software.md) | Next: [Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)
# Lung adenocarcinoma progression: dataset, pairs, training and prediction

**Results section:** Devo predicts the progression of lung precursor lesions  
**Paragraph of the main text:** "Tumor progression changes not only the states of cells but also their types ..."  
**Figures:** 6A, S16A, S16B, S16C, S16D

The lesions of one patient are separate tissues at different stages. This page treats the sequence from a precursor lesion to
the LUAD of the same patient as a trajectory in stages. It starts from the two input files of
[data and software](6_00_data_and_software.md). Steps 1 to 4 build the store and pair each spot of an earlier lesion with a spot
of a later lesion of the same patient by optimal transport on expression and position. Step 5 trains Devo spatial and Devo no
spatial. Step 6 predicts, for each precursor spot of the held-out patients, its expression at the LUAD stage. Step 7 computes
checks of the pairs, and step 8 draws Figure S16. Figure 6A is a schematic of the design and has no code. The wrapper
`bash pipeline/lung/data_prep/lung_1_data.sh` runs steps 1 to 4.

## Step 1. Build the base store

The script reads the raw counts of all sections and the TACCO deconvolution of every spot. The cell type of a spot is the cell
type with the largest TACCO proportion. Spots of the stage `Normal` are dropped. The 1,500 highly variable genes are selected on
the counts (scanpy, flavor `seurat_v3`). The counts are normalised to 10,000 per spot and log1p-transformed. For every spot the
indices of the 6 nearest spots of the same section are stored; their mean expression is the microenvironment of the spot. The
held-out patients P1, P3 and P10 are written to `meta.json`.

```bash
python pipeline/lung/data_prep/37_preprocess_lung_npy.py
```

- **Inputs:** `$DEVO_PAPER_DATA/lung/lung_progress.h5ad`; `$DEVO_PAPER_DATA/lung/lung_visium_tacco.h5ad`
- **Outputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_npy/{X.npy,xy.npy,nbr_idx.npy,meta.parquet,meta.json}` and index tables
- **Scripts:** [`pipeline/lung/data_prep/37_preprocess_lung_npy.py`](../pipeline/lung/data_prep/37_preprocess_lung_npy.py), [`pipeline/lung/data_prep/lung_1_data.sh`](../pipeline/lung/data_prep/lung_1_data.sh)

## Step 2. Write the AnnData that moscot reads

The AnnData holds the 1,500-gene expression of step 1, the spot coordinates, the ordinal stage and a 50-component PCA. Scores
of gene sets (proliferation, apoptosis and five further programs) are computed with scanpy on the full gene matrix and stored
in `obs`. The script runs in the moscot environment.

```bash
python pipeline/lung/data_prep/40_moscot_lung_prep.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_npy/` (step 1); `$DEVO_PAPER_DATA/lung/{lung_progress.h5ad,lung_visium_tacco.h5ad}`
- **Outputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot/lung_moscot.h5ad`
- **Scripts:** [`pipeline/lung/data_prep/40_moscot_lung_prep.py`](../pipeline/lung/data_prep/40_moscot_lung_prep.py)

## Step 3. Pair spots of an earlier and a later lesion of the same patient

For every patient with at least two stages of at least 200 spots, at most 8,000 spots per stage are drawn (one random stream,
seed 0, patients in sorted order). A moscot SpatioTemporalProblem is solved on the PCA and the spot coordinates, with marginals
from the proliferation and apoptosis gene sets of moscot. The weight of the spatial term is alpha = 0.5 and epsilon is 0.01.
Every source spot is paired with the target spot of the largest coupling mass in its row. The two spots of a pair need not share
a cell type. The script reads the file `lung_moscot_clean.h5ad` (variable `DEVO_MOSCOT_H5AD`; see Notes). The step needs a GPU
and the moscot environment.

```bash
python pipeline/lung/data_prep/43_moscot_all_pairs.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot/lung_moscot_clean.h5ad`; `$DEVO_PAPER_WORK/lung/datasets/lung_npy/meta.json`
- **Outputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot/{moscot_all_pairs.parquet,moscot_all_diag.csv}`
- **Scripts:** [`pipeline/lung/data_prep/43_moscot_all_pairs.py`](../pipeline/lung/data_prep/43_moscot_all_pairs.py)

## Step 4. Build the paired store with the patient split

The pairs of step 3 are split by patient into training tables and test tables (held out: P1, P3 and P10; 24,000 test pairs).
`X.npy`, `nbr_idx.npy`, `xy.npy` and `meta.parquet` are links to step 1. A second script computes the mean and the SD of every
gene over the spots of the training pairs; this is the z-score basis of the latent encoder.

```bash
python pipeline/lung/data_prep/44_build_moscot_npy.py
DEVO_LU_ROOT=$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy python pipeline/lung/data_prep/126b_lung_latent_basis.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot/moscot_all_pairs.parquet` (step 3); `$DEVO_PAPER_WORK/lung/datasets/lung_npy/` (step 1)
- **Outputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/{train,test,test_rand}_{i0,i1,s0,s1,ct0,ct1}.npy`, `meta.json`, `latent_basis_train.npz` and the links
- **Scripts:** [`pipeline/lung/data_prep/44_build_moscot_npy.py`](../pipeline/lung/data_prep/44_build_moscot_npy.py), [`pipeline/lung/data_prep/126b_lung_latent_basis.py`](../pipeline/lung/data_prep/126b_lung_latent_basis.py)

## Step 5. Train Devo spatial and Devo no spatial

`lung_2_train.sh` starts the two models. `run_latent_fix.sh` sets the recipe (table in
[data and software](6_00_data_and_software.md)) and calls the training script of the aging section,
`pipeline/aging/training/38_train_lung_npy.py`. Devo spatial receives the mean expression of the 6 nearest spots of the source
spot; Devo no spatial has this embedding set to zero. During training, the cell-type label of the target is replaced by the null
label with a probability that rises linearly from 0 to 1 over the schedule, so the model learns to predict without this label.
The paper uses the checkpoint at 10,000 steps (`ckpt_010000.pt`, not the EMA weights). The wrapper links it as `model.pt` in a
folder with the suffix `_c10k`.

```bash
bash pipeline/lung/training/lung_2_train.sh 0 1
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/` (step 4); `$DEVO_PKG/src/devo`; `$DEVO_PKG/datasets/GPT_LUNG_embeddings_*.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/lung/lung15_latent_dyn_{nbrmean,nosp}/ckpt_010000.pt`, linked as `$DEVO_PAPER_WORK/lung/lung15_latent_dyn_{nbrmean,nosp}_c10k/model.pt`
- **Scripts:** [`pipeline/lung/training/lung_2_train.sh`](../pipeline/lung/training/lung_2_train.sh), [`pipeline/lung/training/run_latent_fix.sh`](../pipeline/lung/training/run_latent_fix.sh), [`pipeline/aging/training/38_train_lung_npy.py`](../pipeline/aging/training/38_train_lung_npy.py), [`pipeline/aging/training/lung_npy_dataset.py`](../pipeline/aging/training/lung_npy_dataset.py)
- **Resources:** 1 GPU per model, 10 loader workers

## Step 6. Predict the LUAD spots of the held-out patients

For each of the 24,000 held-out source spots, the script samples one prediction of the paired LUAD spot from each model. The
cell-type label of the target is withheld (`DEVO_LU_TGT_CT=unknown`). Sampler: Heun, 10 steps, bf16, batches of 4,096, torch seed
1003 (`eval_sampler.env`). The dump holds the source expression, the real paired target, the transition, the source cell type
and every prediction, including the training mean target per transition and source cell type. The wrapper then runs the two
scoring scripts of steps 1 and 2 of [accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md).

```bash
bash pipeline/lung/inference/lung_3_infer.sh 0 1
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/lung15_latent_dyn_{nbrmean,nosp}_c10k/model.pt` (step 5); [`pipeline/aging/configs/eval_sampler.env`](../pipeline/aging/configs/eval_sampler.env); `$DEVO_PKG/datasets/GPT_LUNG_embeddings_*.tsv`
- **Outputs:** `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz`
- **Scripts:** [`pipeline/lung/inference/39_deg_eval_lung15.py`](../pipeline/lung/inference/39_deg_eval_lung15.py), [`pipeline/lung/inference/lung_3_infer.sh`](../pipeline/lung/inference/lung_3_infer.sh)
- **Resources:** 1 GPU per model

## Step 7. Compute the checks of the optimal-transport pairs

The script uses all pairs of the store (training and held-out patients), per transition (AAH->AIS, AAH->LUAD, AIS->LUAD,
MIA->LUAD). It computes: the fraction of pairs with the same source and target cell type, against the expectation under
independence; the mean cosine between paired source and target expression for pairs of the same cell type, against targets
shuffled within the type; the Mantel r (600 source spots); the cell-type composition of the paired targets against the whole
target section; the fraction of distinct target spots; the matrix P(target cell type | source cell type); and a progression
score of source against paired target. It stores spot positions with 220 sampled pair links per held-out patient. Random draws
use seed 0.

```bash
python pipeline/lung/scoring/prep_lung_supp.py
```

- **Inputs:** `$DEVO_PAPER_WORK/lung/datasets/lung_moscot_npy/`; `$DEVO_PAPER_WORK/lung/results/lung_visium_s100_dyn10k_{nbrmean,nospat}/preds_dump.npz` (step 6)
- **Outputs:** `$DEVO_PAPER_WORK/lung/tables/lung/supp_align_{preservation,coherence,mantel,composition,reuse,matrix,progression}.csv`, `supp_align_3d.npz` (copies in `source_data/lung/`), and maps of three genes per held-out patient (`supp_maps*`)
- **Scripts:** [`pipeline/lung/scoring/prep_lung_supp.py`](../pipeline/lung/scoring/prep_lung_supp.py), [`pipeline/lung/scoring/linsc_lung.py`](../pipeline/lung/scoring/linsc_lung.py) (Linear sc, described in step 3 of [accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)), [`pipeline/lung/scoring/lung_4_tables.sh`](../pipeline/lung/scoring/lung_4_tables.sh) (wrapper of the table steps of this section)

## Step 8. Draw Figures S16A to S16D

The script draws one composite page with eight sub-panels (a to h). Figure S16 uses four of them. S16A is sub-panel a: precursor
and LUAD sections of held-out patients with sampled pairs (the page shows P1, P3 and P10; the figure shows P1 and P3). S16B is
sub-panel b: the fraction of pairs with the same cell type, against the fraction expected under independence. S16C is sub-panel
c: the cosine similarity of paired spots of the same cell type, against random pairs of that cell type. S16D is sub-panel f: the
cell-type fractions of the paired target spots against those of the whole target sections. Sub-panels d (Mantel r),
e (transition matrix), g (reuse of target spots) and h (progression score) are not part of the figure.

![Figure S16A to S16D](img/FigureS16/figS16_composite.png)

```bash
python code/lung/draw_figS16.py
```

- **Inputs:** `source_data/lung/{supp_align_3d.npz,supp_align_preservation.csv,supp_align_coherence.csv,supp_align_mantel.csv,supp_align_composition.csv,supp_align_reuse.csv,supp_align_matrix.csv,supp_align_progression.csv}` (step 7)
- **Outputs:** `panels/FigureS16/figS16_composite.{svg,pdf,png}`
- **Scripts:** [`code/lung/draw_figS16.py`](../code/lung/draw_figS16.py), [`code/aging/paperstyle.py`](../code/aging/paperstyle.py), [`code/aging/page_style.py`](../code/aging/page_style.py)

## Notes

- **`lung_moscot_clean.h5ad`.** Step 3 and step 4 of
  [spatial maps, pairing weight and the learned representation of the microenvironment](6_03_lung_maps_pairing_weight_niche_embedding.md)
  read `datasets/lung_moscot/lung_moscot_clean.h5ad`. Step 2 writes `lung_moscot.h5ad`, and no script of this repository makes
  the `clean` file from it. The wrapper `lung_1_data.sh` stops with a message before step 3 when the file is missing. A reader
  can provide the file, or set `DEVO_MOSCOT_H5AD=lung_moscot.h5ad`; the pairs can then differ from the pairs of the paper. The
  paired store links the expression matrix of step 1, so this file affects only which spots are paired.
- Step 1 also writes pair tables in which the target is a random spot of the same cell type at a later stage of the same
  patient (seed 0). Step 4 keeps the test pairs of these tables as `test_rand_*`. No table of the paper uses them.
- `39_deg_eval_lung15.py` also fits simple references and prints scores. Of its outputs, later steps use only `preds_dump.npz`.
<!-- nav -->
[Contents](README.md) | Previous: [Lung adenocarcinoma progression: data and software](6_00_data_and_software.md) | Next: [Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md)
