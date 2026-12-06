# Walk-through of the analyses

These pages follow the Results section of the paper, paragraph by paragraph. Each page takes one part of the paper from its
input data to its figure panels. Read the pages in order to follow a whole analysis, or open the page of a panel to find the
code that produces it.

## How a page is organised

- The head of a page names the Results section, the paragraph of the main text (by its opening words) and the figure panels.
- A page is a list of steps, numbered from 1. A step states what it does, the command, the inputs, the outputs and the
  scripts. The scripts are separate files in `pipeline/` (data preparation, training, inference, scoring) and `code/`
  (plotting); the pages link to them.
- A figure panel is drawn by a step of its own, at the place where its input table is complete. The image of the panel is
  shown in that step.
- The first page of each Results section lists the data to download, the software and the folder conventions of that section.
- Commands are written for the root of the repository, after `source pipeline/env.sh`. This file sets `DEVO_PAPER_DATA`
  (downloaded data) and `DEVO_PAPER_WORK` (everything that the steps write).

## Devo iterates and steers cell-state transitions across embryogenesis

| page | panels drawn on the page | steps |
|---|---|---|
| [Embryo section: data, software and conventions](2_00_data_and_software.md) | - | - |
| [Embryo atlases: preprocessing and gene panel](2_01_embryo_atlases_and_gene_panel.md) | S1 | 5 |
| [Embryo atlases: optimal-transport trajectories](2_02_embryo_ot_trajectories.md) | - | 2 |
| [Embryo model: condition tables and training data](2_03_embryo_conditions_and_training_data.md) | - | 6 |
| [Embryo model: training of the deployed model and of the ablation arms](2_04_embryo_training.md) | - | 1 |
| [Benchmark at held-out stages: inference of the Devo models](2_05_embryo_benchmark_inference.md) | - | 2 |
| [Expression change at held-out stages, one-step and rollout (Tasks 1 and 2)](2_06_expression_change_scores.md) | - | 5 |
| [Comparison methods: Copy, Resample, Mean, 1-NN and Data ceiling](2_07_baselines_copy_resample_1nn.md) | - | 8 |
| [Comparison methods: Linear sc and Linear bulk](2_08_baselines_linear.md) | - | 5 |
| [Comparison methods: CellFlow](2_09_baselines_cellflow.md) | - | 3 |
| [Comparison methods: STATE](2_10_baselines_state.md) | - | 7 |
| [Comparison methods: text-to-cell generators (Cell2Sentence and InstructCell)](2_11_baselines_text_generators.md) | - | 4 |
| [Rollout: accuracy over the horizon and embedding of generated cells](2_12_rollout_horizon_and_embedding.md) | S3A, S3B | 4 |
| [Molecular programs: temporal gene programs and genes that reverse at E12.5](2_13_temporal_gene_programs.md) | 2D, 2E | 8 |
| [Molecular programs: cell-type specificity and non-linear dynamics (Tasks 3 and 4)](2_14_celltype_specificity_scores.md) | - | 3 |
| [Cell-type transitions (Tasks 5 and 6) and transition diagrams](2_15_celltype_transitions.md) | 2G and Figure S5 | 5 |
| [Attribution of predicted fates to the genes of the source cell](2_16_fate_attribution.md) | S6A, S6B, S6C, S6D | 5 |
| [Steering toward a specified fate (Task 7)](2_17_steering.md) | 2H, left, 2I, 2H, right | 7 |
| [Score cache and benchmark figures](2_18_score_cache_and_benchmark_figures.md) | 2B and 2C, 2F, S2 and S4 | 7 |
| [Component ablation](2_19_ablation.md) | S7 and S8 | 2 |

## Development and its diversion by disease in human organoids

| page | panels drawn on the page | steps |
|---|---|---|
| [Organoids and disease: data and software](3_00_data_and_software.md) | - | - |
| [Organoid atlases: preprocessing and trajectories within a study](3_01_organoid_atlases_and_trajectories.md) | - | 3 |
| [Organoid benchmark: Devo models and their predictions](3_02_organoid_benchmark_devo.md) | - | 4 |
| [Organoid benchmark: Copy, Linear, STATE and CellFlow](3_03_organoid_benchmark_comparison_methods.md) | - | 6 |
| [Organoid benchmark: scores, accuracy panels and cell-type composition](3_04_organoid_benchmark_scores_and_composition.md) | 3A, S9B, S9C, 3B | 7 |
| [Glioblastoma organoids: prediction from diseased starting cells](3_05_glioblastoma_organoids.md) | 3C, 3D | 11 |
| [Mouse cortex atlas of ASD mutants: cells, trajectories and condition tables](3_06_asd_mouse_cortex_data.md) | - | 5 |
| [Developmental delay of the ASD mutants, measured and predicted](3_07_asd_developmental_delay.md) | 3E | 5 |
| [The ASD condition token: predicted effect, controls and interpretation](3_08_asd_token_effect.md) | 3F, 3G and 3I, 3H, S9D | 11 |

## Devo predicts the response to untested morphogen combinations

| page | panels drawn on the page | steps |
|---|---|---|
| [Morphogen screen: data and software](4a_00_data_and_software.md) | - | - |
| [Morphogen screen: gene panels, design and deployed split](4a_01_morphogen_panels_design_and_split.md) | S10A | 6 |
| [Morphogen screen: held-out cocktails of the deployed split](4a_02_morphogen_heldout_combinations.md) | 4B | 10 |
| [Morphogen screen: transfer between induction backgrounds](4a_03_morphogen_background_transfer.md) | S10B | 6 |
| [Morphogen screen: cross-validation over factor sets](4a_04_morphogen_cross_validation.md) | S10C | 6 |
| [Morphogen screen: marker programs of known morphogen biology](4a_05_morphogen_marker_programs.md) | S10D, 4C and Figure S10E | 4 |
| [Morphogen screen: a dose level that is absent from training](4a_06_morphogen_heldout_dose.md) | S10F | 7 |

## Devo predicts how genetic knockouts alter zebrafish development

| page | panels drawn on the page | steps |
|---|---|---|
| [Zebrafish knockout atlas: data and software](4b_00_data_and_software.md) | - | - |
| [Zebrafish knockout atlas: atlas, embedding and held-out designs](4b_01_zebrafish_atlas_and_designs.md) | 4D, S11A | 8 |
| [Zebrafish knockout atlas: training and predictions of Devo, STATE and CellFlow](4b_02_zebrafish_training_and_predictions.md) | - | 9 |
| [Zebrafish knockout atlas: scores, and the held-out knockout x stage combinations](4b_03_zebrafish_heldout_combinations.md) | 4E, left, 4E, right, and Figure S11D, S11B, S11C | 11 |
| [Zebrafish knockout atlas: later stages predicted from early stages](4b_04_zebrafish_later_stages.md) | 4F, S11E, S11F | 3 |
| [Zebrafish knockout atlas: tissue defects of the knockouts](4b_05_zebrafish_tissue_defects.md) | S12A and S12F, 4G, 4H, S12B and S12C, S12D, 4I and S12E | 7 |
| [Zebrafish knockout atlas: held-out knockouts, held-out stages and the pretrained model](4b_06_zebrafish_heldout_knockouts_and_stages.md) | S11G, S11H, S11I | 3 |

## Devo predicts region-dependent aging of the mouse brain

| page | panels drawn on the page | steps |
|---|---|---|
| [Mouse brain aging: data and software](5_00_data_and_software.md) | - | - |
| [Mouse brain aging: atlas, registration and training pairs](5_01_aging_atlas_registration_pairs.md) | - | 6 |
| [Mouse brain aging: training, rollout and choice of the pairing rule](5_02_aging_training_rollout_pairing_rule.md) | S13A, S13B, S13C, S13D | 7 |
| [Mouse brain aging: accuracy of the predicted change and single genes](5_03_aging_change_accuracy_single_genes.md) | 5B and 5C, 5D, 5E, 5F, 5G, S14A, S14D, S14B, S14C | 9 |
| [Mouse brain aging: effect of the microenvironment and its attribution](5_04_aging_microenvironment_attribution.md) | 5H, 5I, 5J, S15A, S15B, S15C, S15D, S15E | 10 |
| [Mouse brain aging: regional rate of aging](5_05_aging_regional_rate.md) | S15F, 5K | 5 |

## Devo predicts the progression of lung precursor lesions

| page | panels drawn on the page | steps |
|---|---|---|
| [Lung adenocarcinoma progression: data and software](6_00_data_and_software.md) | - | - |
| [Lung adenocarcinoma progression: dataset, pairs, training and prediction](6_01_lung_dataset_pairs_training_prediction.md) | S16A to S16D | 8 |
| [Lung adenocarcinoma progression: accuracy of the predicted change, composition and cell states](6_02_lung_change_accuracy_composition_states.md) | 6B, 6C, 6D, S17A | 8 |
| [Lung adenocarcinoma progression: spatial maps, pairing weight and the learned representation of the microenvironment](6_03_lung_maps_pairing_weight_niche_embedding.md) | 6E, S17B, S17C, S17D, 6F, S17E | 10 |
