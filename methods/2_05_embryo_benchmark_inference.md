<!-- nav -->
[Contents](README.md) | Previous: [Embryo model: training of the deployed model and of the ablation arms](2_04_embryo_training.md) | Next: [Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)](2_06_expression_change_scores.md)
# Benchmark at held-out stages: inference of the Devo models

**Results section:** Devo iterates and steers cell-state transitions across embryogenesis  
**Paragraph of the main text:** "We trained Devo on mouse, zebrafish, and human embryos ..."; "The methods diverged when each was applied repeatedly to its own predictions ..."  
**Figures:** 2B, 2C, S2 (predictions; the panels are drawn in [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md))

The benchmark asks how well a model predicts a stage that it never saw as a target. Six mouse and five zebrafish stages are withheld from training. Each model is applied in two forms. In the one-step form it starts from real cells of the preceding stage. In the rollout form it starts from real cells of the first stage of the species and is applied stage after stage, so that after the first step its input is its own output. This page generates both kinds of prediction for every Devo model (the deployed model and the ablation arms) from the checkpoints of [Embryo model: training](2_04_embryo_training.md). The comparison methods generate their predictions in the pages 2_07 to 2_11. Step 2 puts the predictions of all methods into one folder, which the scorers of [Expression change (Tasks 1 and 2)](2_06_expression_change_scores.md) and of [Cell-type transitions](2_15_celltype_transitions.md) read.

## Step 1. Generate the one-step and rollout predictions of a Devo model

`run_benchmark_inference.sh` reads the checkpoint and the `DEVO_*` variables of `MODEL` from the model registry `manifest.py` (see [data and software](2_00_data_and_software.md)), clears every other per-model variable, and calls two scripts. `run_inference.py` writes the evaluation zarr store of each held-out pair (2,500 source cells, `random.seed(42)`) and generates one target cell per source cell. `run_inference_rollout.py` generates the whole stage chain, 2,500 cells per stage. `KIND=mouse`: the pairs (target:source) E5.25:E4.5, E6.75:E6.5, E7.75:E7.5, E8.25:E8.0, E8.5a:E8.25, E13.5:E12.5, then the rollout E3.5 to E13.5 (18 steps). `KIND=zebra`: hpf4.8:hpf4.3, hpf7:hpf6, hpf8:hpf7, hpf11:hpf10, hpf12:hpf11, then the rollout hpf3.3 to hpf24 (14 steps). The target cell type condition is `unknown`. An existing one-step prediction is kept; the rollout is always generated again.

```bash
export DEVO_PKG=/path/to/devo
MODEL=v2u_hoct_symdrop_latae200r5_s42 KIND=mouse bash pipeline/embryo/inference/run_benchmark_inference.sh
MODEL=v2u_hoct_symdrop_latae200r5_s42 KIND=zebra bash pipeline/embryo/inference/run_benchmark_inference.sh
# repeat for every model that this command lists:
python pipeline/embryo/scoring/manifest.py --models devo
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/checkpoints/<run_name>/model_step030000.pt`; the processed stage files and the condition tables in `$DEVO_PAPER_WORK/embryo/datasets/`; `$DEVO_PAPER_WORK/embryo/latent/basis_embryo_train.npz` (latent models)
- **Outputs:** `$DEVO_PAPER_WORK/embryo/predictions/<run_name>/pred_<MODEL>[_zebra][_rollout]_<stage>_unknown.npy`; evaluation zarr stores in `$DEVO_PAPER_WORK/embryo/scores/ref/test_zarrs/` and `test_zarrs_rollout/`
- **Scripts:** [`pipeline/embryo/inference/run_benchmark_inference.sh`](../pipeline/embryo/inference/run_benchmark_inference.sh), [`pipeline/embryo/inference/run_inference.py`](../pipeline/embryo/inference/run_inference.py), [`pipeline/embryo/inference/run_inference_rollout.py`](../pipeline/embryo/inference/run_inference_rollout.py), [`pipeline/embryo/inference/stages.py`](../pipeline/embryo/inference/stages.py), [`pipeline/embryo/inference/model_space.py`](../pipeline/embryo/inference/model_space.py), [`pipeline/embryo/scoring/manifest.py`](../pipeline/embryo/scoring/manifest.py), [`pipeline/embryo/scoring/eval_paths.py`](../pipeline/embryo/scoring/eval_paths.py)
- **Resources:** 1 GPU, 96 GB requested. Mouse: 15 min 55 s, peak memory 16.9 GB. Zebrafish: 11 min 37 s, peak memory 4.7 GB.

## Step 2. Link all predictions into one folder

The inference writes one folder per run, and the comparison methods write one folder per method. The scorers of Tasks 1, 2, 5 and 6 find the files of a model by name in one folder. The script makes this folder as symbolic links. Files in the sub-folders `t34/` and `steer/` belong to other tasks and are not linked. Two different files with the same name are an error.

```bash
python pipeline/embryo/scoring/link_predictions.py
```

- **Inputs:** `$DEVO_PAPER_WORK/embryo/predictions/*/pred_*.np[yz]`; `$DEVO_PAPER_WORK/baselines/predictions/*/pred_*.np[yz]` (pages 2_07 to 2_11, for example [CellFlow](2_09_baselines_cellflow.md) and [STATE](2_10_baselines_state.md))
- **Outputs:** `$DEVO_PAPER_WORK/embryo/pred_all/`
- **Scripts:** [`pipeline/embryo/scoring/link_predictions.py`](../pipeline/embryo/scoring/link_predictions.py)

## Notes

- The sampler of step 1 has no seed. A new inference gives another draw of the same distribution.
- The registry also lists second inferences of a checkpoint under another name: `_both` (the two arms with stage dropout, sampled with stage text and u) and `_emean` (the ZINB arm sampled with `DEVO_ZINB_EMIT=mean`). Their predictions go to the folder of the run.
- `run_inference.py`, `analyze_comprehensive.py` and the reference builder of the next page are also used by the organoid benchmark (section 3).
<!-- nav -->
[Contents](README.md) | Previous: [Embryo model: training of the deployed model and of the ablation arms](2_04_embryo_training.md) | Next: [Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)](2_06_expression_change_scores.md)
