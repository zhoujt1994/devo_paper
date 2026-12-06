<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md) | Next: [Comparison methods: CellFlow](2_09_baselines_cellflow.md)
# Comparison methods: Linear sc and Linear bulk

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."  
**Figures:** none on this page (the predictions of this page enter Figures 2B, 2C, 2F, S2 and S4)

Linear extrapolation is the analytical baseline for expression change: a line per gene is fitted over developmental time on the training stages and is evaluated at the target stage. The benchmark has two versions. Linear bulk fits the line on real pseudobulk, per cell type and for the pooled population. Linear sc fits one line per trajectory of the training data, so that every emitted cell has its own line. The inputs are the processed atlas ([preprocessing](2_01_embryo_atlases_and_gene_panel.md)), the training zarr with the optimal-transport trajectories ([trajectories](2_02_embryo_ot_trajectories.md)) and the evaluation zarrs ([inference](2_05_embryo_benchmark_inference.md)). Steps 1 to 3 write the rows of Tasks 1, 2, 5 and 6; the launcher of step 1 of [Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md) runs them in this order. Steps 4 and 5 write the rows of Tasks 3 and 4. The predictions are scored on the pages of [Tasks 1 and 2](2_06_expression_change_scores.md), [Tasks 3 and 4](2_14_celltype_specificity_scores.md) and [Tasks 5 and 6](2_15_celltype_transitions.md).

Paths that start with `work/` are below `$DEVO_PAPER_WORK`. The x axis of every fit is the developmental day that is read from the stage label.

## Step 1. Linear bulk: lines through real pseudobulk

`build_perct_linear.py` fits a least-squares line per gene through the pseudobulk of a cell type at the training stages (a cell type enters a stage with at least 30 cells), and the same line through the pooled pseudobulk. The paper uses the variant `adj`: the two training days that bracket the target, or the two nearest days on one side when the target is at a boundary. The fit has two emissions. The fitted profile itself is the row "Linear bulk (bulk-scored)" (`linbulk_*`). For the row "Linear bulk (sc emission)", the fitted change is added to each source cell of the evaluation zarr: `perctlin_adj` uses the fit of the cell type of the cell, `poplin_adj` the pooled fit. For mouse, the three held-out cell types have no fit (`DEVO_HELDOUT_CT=1`).

```bash
python pipeline/baselines/inference/build_perct_linear.py mouse    # and: zebrafish
```

- **Inputs:** processed atlas of the training stages; `work/embryo/scores/ref/test_zarrs/[zebrafish_]<source>_<target>_unknown.zarr` (source cells and their cell types)
- **Outputs:** `work/baselines/predictions/linear_bulk/pred_linbulk_ct_{adj,all}{_hoct|_zebra}_<target>_unknown.npz`, `pred_linbulk_pop{_hoct|_zebra}_<target>_unknown.npy`; `work/baselines/predictions/linear_bulk_sc/pred_perctlin_{adj,all}{_hoct|_zebra}_<target>_unknown.npy`, `pred_poplin_adj{_hoct|_zebra}_<target>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/build_perct_linear.py`](../pipeline/baselines/inference/build_perct_linear.py); helper modules [`lib/bpaths.py`](../pipeline/baselines/lib/bpaths.py), [`lib/stages.py`](../pipeline/baselines/lib/stages.py), [`lib/atlas_io.py`](../pipeline/baselines/lib/atlas_io.py)
- **Resources:** CPU, 18 GB, 24 s (mouse). A pair without an evaluation zarr is skipped without an error, so count the output files (mouse: 6 targets; zebrafish: 5 targets).

## Step 2. Linear sc: one line per trajectory, and the population half of Resample

The two scripts draw a pool of 40,000 trajectories from the training zarr (seed 0, frames of the training split only). From this pool, 2,500 trajectories are sampled with replacement, with weights that make their cell type distribution at the source day equal to that of the real source stage. For each sampled trajectory, a line per gene is fitted through the two training days adjacent to the target and is evaluated at the target day (`traj_linear_adj`, the row "Linear sc"). The scripts also write `copy_source`: 2,500 cells drawn with replacement from the whole atlas of the source stage, the population half of the Resample row. The mouse script applies the cell type holdout; the zebrafish script has none.

```bash
python pipeline/baselines/inference/compute_linear_baselines_otv4.py
LINBASE_SPECIES=zebrafish LINBASE_TAG=alltime python pipeline/baselines/inference/compute_linear_baselines_xspecies.py
```

- **Inputs:** `work/embryo/zarr/devo_<species>_ot_alltime_data.zarr`; processed atlas of the source stages
- **Outputs:** `work/baselines/predictions/linear_sc/pred_traj_linear_{adj,all}_<tag>_<target>_unknown.npy` with `<tag>` = `alltime_hoct` (mouse) or `alltime` (zebrafish); for mouse `srcct_traj_linear_{adj,all}_alltime_hoct_<target>_unknown.npy` (cell type at the source day of every emitted row; Tasks 5 and 6 read it as the source side); `work/baselines/predictions/resample/pred_copy_source_<tag>[_r<k>]_<target>_unknown.npy` (replicate draws for mouse only)
- **Scripts:** [`pipeline/baselines/inference/compute_linear_baselines_otv4.py`](../pipeline/baselines/inference/compute_linear_baselines_otv4.py) (mouse), [`pipeline/baselines/inference/compute_linear_baselines_xspecies.py`](../pipeline/baselines/inference/compute_linear_baselines_xspecies.py) (zebrafish)
- **Resources:** CPU; mouse 22 GB and 190 s; zebrafish 8 GB and 63 s

## Step 3. Linear sc: replicate draws

The line of a trajectory depends only on that trajectory. `gen_linear_sc_replicates.py` therefore predicts once for all 40,000 trajectories of the pool and draws 2,500 rows per replicate with seeds 1000, 1001 and 1002 (`_r0`, `_r1`, `_r2`). It does not fit again. It also builds the first draw (seed 0) from the pool and compares it with the file of step 2; it stops with an error if the two differ and does not overwrite that file. Run it after step 2.

```bash
python pipeline/baselines/inference/gen_linear_sc_replicates.py
LINBASE_SPECIES=zebrafish LINBASE_TAG=alltime python pipeline/baselines/inference/gen_linear_sc_replicates.py
```

- **Inputs:** the inputs of step 2; `work/baselines/predictions/linear_sc/pred_traj_linear_adj_<tag>_<target>_unknown.npy` (first draw)
- **Outputs:** `work/baselines/predictions/linear_sc/pred_traj_linear_adj_<tag>_r<k>_<target>_unknown.npy`, `srcct_traj_linear_adj_<tag>_r<k>_<target>_unknown.npy`
- **Scripts:** [`pipeline/baselines/inference/gen_linear_sc_replicates.py`](../pipeline/baselines/inference/gen_linear_sc_replicates.py)
- **Resources:** CPU, 14 GB, 91 s (mouse)

## Step 4. Linear bulk (sc emission) of Tasks 3 and 4

Tasks 3 and 4 score the interval from E12.5 to the held-out stage E13.5 on 12 cell types, from 12,000 real E12.5 seed cells (1,000 per cell type). `build_lincell_t3b.py` fits, per cell type and gene, a line through the real pseudobulk of E9.5, E10.5, E11.5 and E12.5 (x values: the stage indices 0 to 3) and evaluates it at the next index. The fitted change relative to the real E12.5 pseudobulk is added to every seed cell of that cell type. E13.5 is not read. The row "Linear bulk" at pseudobulk level has no generator: the scorer of Tasks 3 and 4 computes it from the same pseudobulk table.

```bash
python pipeline/baselines/inference/build_lincell_t3b.py
```

- **Inputs:** `work/embryo/scores/t34/pseudobulk_real_late.npz` (real pseudobulk: cell type x stage x gene) and `work/embryo/scores/t34/seed_t34_e125_exact.npz` (seed cells); both are written on the page of [Tasks 3 and 4](2_14_celltype_specificity_scores.md)
- **Outputs:** `work/baselines/predictions/linear_bulk_sc/t34/pred_lincell_bal_tde125_E13.5_unknown.npy` (12,000 cells x 1,925 genes), `seed_lincell_bal_tde125_unknown.npz` (the seed in the same row order)
- **Scripts:** [`pipeline/baselines/inference/build_lincell_t3b.py`](../pipeline/baselines/inference/build_lincell_t3b.py); helper module [`lib/t34_panel.py`](../pipeline/baselines/lib/t34_panel.py)
- **Resources:** CPU, below 2 GB, below 1 min

## Step 5. Linear sc of Tasks 3 and 4: lines along optimal-transport ancestors

Linear sc needs the ancestors of each seed cell at E11.5, E10.5 and E9.5. The training zarr holds only a subsample of 20,000 cells per stage, so `ot_trace_seed_late.py` solves the three couplings E9.5 to E10.5, E10.5 to E11.5 and E11.5 to E12.5 again, with every seed cell forced into the E12.5 subsample. It imports the solver functions and settings of the training couplings (epsilon 0.005, tau_a per stage pair from the table `TAU_A_REF`, tau_b 0.99995, rank 2,000). `ot_trace_build_linear.py` then follows the largest coupling mass backwards to one ancestor per stage, fits a line per cell and gene through the four points (days 9.5 to 12.5) and evaluates it at day 13.5. The launcher runs both scripts. Set `OT_PY` to the Python of the moscot environment and `BL_PY` to the Python of the other steps.

```bash
OT_PY=<python of the moscot environment> bash pipeline/baselines/inference/run_otrajlin_t34.sh
```

- **Inputs:** `work/embryo/scores/t34/seed_t34_e125_exact.npz`; processed atlas of E9.5, E10.5, E11.5 and E12.5; the integration files `integration_<s1>_<s2>.npz` of the three stage pairs (`BL_OT_INTEGRATION_DIR`, default `work/embryo/ot/allcools_integrations/pca-cca_rnF`) and the coupling builder [`pipeline/embryo/data_prep/precompute_ot_moscot_v2_all.py`](../pipeline/embryo/data_prep/precompute_ot_moscot_v2_all.py) (folder `BL_OT_CODE`), both from the page of the [trajectories](2_02_embryo_ot_trajectories.md)
- **Outputs:** `work/baselines/predictions/linear_sc/t34/otrajlin_seed_rows.npy`, `otrajlin_tm_<s1>_<s2>.npy` (3 transport matrices, 6 GB in total), `pred_otrajlin_bal_tde125_E13.5_unknown.npy` (12,000 cells x 1,925 genes), `seed_otrajlin_bal_tde125_unknown.npz`
- **Scripts:** [`pipeline/baselines/inference/run_otrajlin_t34.sh`](../pipeline/baselines/inference/run_otrajlin_t34.sh), [`pipeline/baselines/data_prep/ot_trace_seed_late.py`](../pipeline/baselines/data_prep/ot_trace_seed_late.py), [`pipeline/baselines/inference/ot_trace_build_linear.py`](../pipeline/baselines/inference/ot_trace_build_linear.py)
- **Resources:** couplings: 16 CPUs, no GPU, about 80 min (256 GB of memory requested); lines: 31 GB, below 2 min

## Notes

Rows, tags and folders (mouse tag / zebrafish tag):

| Row of the benchmark | Tag | Folder under `work/baselines/predictions/` | Written in |
|---|---|---|---|
| Linear bulk (bulk-scored) | `linbulk_ct_adj_hoct` + `linbulk_pop_hoct` / `linbulk_ct_adj_zebra` + `linbulk_pop_zebra` | `linear_bulk` | step 1 |
| Linear bulk (sc emission) | `perctlin_adj_hoct` + `poplin_adj_hoct` / `perctlin_adj_zebra` + `poplin_adj_zebra` | `linear_bulk_sc` | step 1 |
| Linear sc | `traj_linear_adj_alltime_hoct` / `traj_linear_adj_alltime`, with `_r0`, `_r1` | `linear_sc` | steps 2 and 3 |
| Resample, population | `copy_source_alltime_hoct` with `_r0`, `_r1` / `copy_source` | `resample` | step 2 |
| Linear bulk (sc emission), Tasks 3 and 4 | `lincell_bal` | `linear_bulk_sc/t34` | step 4 |
| Linear sc, Tasks 3 and 4 | `otrajlin_bal` | `linear_sc/t34` | step 5 |

- In the row "Linear bulk (sc emission)", `perctlin_adj` serves the per-cell-type metrics and Tasks 5 and 6, and `poplin_adj` serves the population metrics. The two rows of Linear bulk are one fit with two emissions.
- The zebrafish table reads the population half of Resample under the tag `copy_source`. The launcher of step 1 of [Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md) links `copy_source_alltime_<target>` under that name. When step 2 is run alone, make these links by hand.
- The scripts also write files that no table reads: the variant `all` of each fit (a line over all training days), the pickles in `linear_sc/pseudobulk_fits/` (switch them off with `--skip_pb`) and the draw `_r2`.
- Step 5 must be run again when the seed cells of Tasks 3 and 4 change, because the forced subsample changes with them.
<!-- nav -->
[Contents](README.md) | Previous: [Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md) | Next: [Comparison methods: CellFlow](2_09_baselines_cellflow.md)
