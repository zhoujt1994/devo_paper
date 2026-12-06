<!-- nav -->
[Contents](README.md) | Previous: [Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables](3_06_asd_mouse_cortex_data.md) | Next: [The ASD condition token: predicted effect, controls and interpretation](3_08_asd_token_effect.md)
# Developmental delay of the ASD mutants, measured and predicted

**Results section:** Development and its diversion by disease in human organoids  
**Paragraph of the main text:** "Along the wild-type developmental axis, mutant excitatory neurons lagged behind wild-type neurons ..."  
**Figures:** 3E

The question is whether a model of healthy development carries a disease phenotype forward from the state of the starting
cells. Mutant excitatory neurons lag behind wild-type neurons on the wild-type time axis at P4 and P14. A Devo model that is
trained on wild-type development only predicts the P4 and P14 state of every animal from its E14.5 cells, without any
genotype information, and the lag of the predictions is compared with the measured lag. The inputs are the pseudobulks,
the cells, the wild-type trajectories and the tables of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md) (below,
`H/` is `$DEVO_PAPER_WORK/organoid_disease/schwarz2026/`). Step 1 finds the genes that define the time axis. Steps 2 and 3
train the wild-type model and predict each animal. Step 4 computes the shifts and step 5 draws Figure 3E.

## Step 1. Test the change between stages with DESeq2

For each genotype (and wild type) and each pair of stages s < t, the script tests the animals at stage t against the animals
at stage s with DESeq2. All cells of an animal are pooled; animals with fewer than 20 cells are left out. The design is
`~sex + arm` where both arms hold both sexes, otherwise `~arm`. The log2 fold change is t over s. An existing output file is
not computed again. Step 4 reads the wild-type tables of consecutive stages.

```bash
python pipeline/organoid_disease/data_prep/schwarz_deseq_time.py
```

- **Inputs:** `H/pseudobulk/<tag>_ALL_{counts,groups}.csv` (step 2 of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md));
  [`configs/panel_human_mouse.tsv`](../pipeline/organoid_disease/configs/panel_human_mouse.tsv)
- **Outputs:** `H/deseq_time/<s>__<t>__<genotype>.csv` (36 files)
- **Scripts:** [`pipeline/organoid_disease/data_prep/schwarz_deseq_time.py`](../pipeline/organoid_disease/data_prep/schwarz_deseq_time.py),
  [`pipeline/organoid_disease/modules/deseq_util.py`](../pipeline/organoid_disease/modules/deseq_util.py)

## Step 2. Train the wild-type model of the mouse cortex

The gene-space embryo model `v2u_hoct_symdrop_s<seed>` (step 30,000) is trained for 20,000 more steps on the wild-type
trajectories only (data option `schwarz2_wt`; seeds 42, 1, 2; learning rate 1e-5; arm `symdrop`). The launcher sets the pair
sampler `full` with 25 % backward pairs, switches the cell-type holdout off (`HOLDOUT_CT=0`), freezes no module, and points
the stage, disease and drug tables to the tables of the mouse cortex chain. No mutant cell is used.

```bash
VAR=wt SEED=42 SAVE=10000 bash pipeline/organoid_disease/training/run_schwarz2_train.sh     # also SEED=1 and SEED=2
```

- **Inputs:** `H/zarr/schwarz_time.zarr` (step 4 of [the mouse cortex data page](3_06_asd_mouse_cortex_data.md)); tables of
  steps 3 and 5 of that page; `$DEVO_PAPER_WORK/embryo/checkpoints/v2u_hoct_symdrop_s<seed>/model_step030000.pt`
- **Outputs:** `$DEVO_PAPER_WORK/organoid_disease/checkpoints/v2u_schw2_wt_s<seed>/model_step050000.pt`
- **Scripts:** [`pipeline/organoid_disease/training/run_schwarz2_train.sh`](../pipeline/organoid_disease/training/run_schwarz2_train.sh),
  [`train_organoid_arm.sh`](../pipeline/organoid_disease/training/train_organoid_arm.sh),
  [`train_otv4_ar_organoid.py`](../pipeline/organoid_disease/training/train_otv4_ar_organoid.py)
- **Resources:** 1 GPU, 8 CPUs, 13 GB, 19 min per seed.

## Step 3. Predict the later stages of every animal from its own cells

For every animal (wild type and mutant), all of its cells at the earlier stage are moved to the later stage in one step (100
flow-matching steps, sampler seed 0). The condition is the healthy token without a gene token (`--tok 0`), so the genotype
is present only in the source cells. Two calls per seed: the default moves (E14.5 to P4 and P4 to P14) and the move E14.5 to
P14. The script saves the mean of the generated cells per animal over all cells (`ALL`) and per class of the source cell
(classes with at least 30 cells).

```bash
SEED=42 bash pipeline/organoid_disease/inference/run_clockpred.sh
SEED=42 MOVES=cx_e14:cx_p14 SUF=_e14p14 bash pipeline/organoid_disease/inference/run_clockpred.sh      # repeat both for SEED=1 and SEED=2
```

- **Inputs:** checkpoint of step 2; `H/build/cells.npz`; `H/gene_ko_labels.csv` and the tables of steps 3 and 5 of
  [the mouse cortex data page](3_06_asd_mouse_cortex_data.md)
- **Outputs:** `H/preds_cp/v2u_schw2_wt_s<seed>_step050000[_e14p14].npz`
- **Scripts:** [`pipeline/organoid_disease/inference/run_clockpred.sh`](../pipeline/organoid_disease/inference/run_clockpred.sh),
  [`pipeline/organoid_disease/inference/gen_clockpred.py`](../pipeline/organoid_disease/inference/gen_clockpred.py),
  [`pipeline/organoid_disease/modules/disease_common.py`](../pipeline/organoid_disease/modules/disease_common.py)
- **Resources:** 1 GPU, 8 CPUs, 2 to 5 GB, 12 min per seed.

## Step 4. Compute the shift of the mutants on the wild-type time axis

For a scored stage t, the axis d is the wild-type change over the interval that ends at t (real wild type at t minus real
wild type at the preceding sampled stage), on the 300 panel genes with the largest absolute DESeq2 statistic of wild type
over that interval (step 1). The position of a mean expression vector v is v·d / d·d, in fractions of the interval. Real
shift of a genotype: mean position of its animals at t minus mean position of the wild-type animals at t. Devo shift: the
same difference between the animals predicted from mutant cells and the animals predicted from wild-type cells (mean of the
3 seeds, asserted), so an error of the time step of the model cancels. Linear: the cells of each animal at the earlier stage
plus the wild-type change. The script also writes rank-sum tests with animals as replicates and the contribution of each
gene.

```bash
python pipeline/organoid_disease/scoring/score_clockpred.py
cp $DEVO_PAPER_WORK/organoid_disease/schwarz2026/clockpred_genotype_deseqall.csv source_data/organoid_disease/
```

- **Inputs:** `H/preds_cp/*.npz` (step 3); `H/deseq_time/<s>__<t>__WT.csv` (step 1); `H/build/cells.npz`; `configs/panel_human_mouse.tsv`
- **Outputs:** in `H/` (or in the folder given as the first argument): `clockpred_genotype_deseqall.csv` (one row per move,
  level, model and genotype), `clockpred_summary_deseqall.csv`, `clockpred_animals_deseqall.csv`,
  `clockpred_genes_deseqall.csv`; copy of the first in `source_data/organoid_disease/`
- **Scripts:** [`pipeline/organoid_disease/scoring/score_clockpred.py`](../pipeline/organoid_disease/scoring/score_clockpred.py),
  [`pipeline/organoid_disease/modules/schwarz_paths.py`](../pipeline/organoid_disease/modules/schwarz_paths.py)
- **Resources:** 1 CPU, a few minutes, less than 4 GB.

## Step 5. Draw Figure 3E

Figure 3E shows the shift of mutant excitatory neurons relative to wild type, as a percentage of the interval, for the
predictions from E14.5 to P4 and from E14.5 to P14. Bars: real, Devo (wild-type model; prediction from the E14.5 cells of each
animal) and Linear (E14.5 cells plus the wild-type change). One dot is one genotype (n = 11); the bar is the mean and the
error bar is the s.e.m. over genotypes.

![Figure 3E](img/Figure3/fig3e_mutant_delay.png)

```bash
python code/organoid_disease/plot_fig3e_delay.py
```

- **Inputs:** `source_data/organoid_disease/clockpred_genotype_deseqall.csv` (rows with `level == "Excitatory Neurons"`;
  columns `move`, `model`, `input`, `shift`)
- **Outputs:** `panels/Figure3/fig3e_mutant_delay.pdf`
- **Scripts:** [`code/organoid_disease/plot_fig3e_delay.py`](../code/organoid_disease/plot_fig3e_delay.py)

## Notes

- Steps 2 and 3 need a GPU.
- `score_clockpred.py` reads every file of `H/preds_cp/` and takes the model name from the file name. The chain of this page
  writes the rows of the model `wt`, of the real animals and of the linear reference; Figure 3E reads only these rows. The
  table in `source_data/` also holds rows of 7 other models (`e14`, `e14D`, `e14p4`, `p4`, `p4D`, `wtfA`, `wtfB`) whose
  training is not part of this repository.
<!-- nav -->
[Contents](README.md) | Previous: [Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables](3_06_asd_mouse_cortex_data.md) | Next: [The ASD condition token: predicted effect, controls and interpretation](3_08_asd_token_effect.md)
