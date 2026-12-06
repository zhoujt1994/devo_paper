"""Declaration of which metric families each comparison method can have a value for (module; step 4 of
methods/2_18_score_cache_and_benchmark_figures.md).

make_baseline_pertask.py blanks every cell that this declaration excludes, in the table and in the per-data-point
records, so that a value that is not defined for a method cannot reach the score cache or a figure.

SPEC[label] has
  rollout       True if the method has an iterated (rollout) prediction; False blanks every `_Iter_` column
  invalid       metric families without a value for this method, with the reason
  invalid_cols  single columns without a value, with the reason
Seed rows of a method (label + " s1", " s2") have no entry and are not blanked.
"""

# metric families, by a test on the column name (columns are named by benchmark_tasks.colname)
FAM = {
    "perCT":       lambda c: "_perCT_" in c or "_profile_" in c,
    "pop":         lambda c: "_pop_" in c,
    "composition": lambda c: c.endswith("_prop_corr") or c.endswith("_CT_coverage"),
    "ctmap":       lambda c: "_ctmap_" in c or "_offdiag_" in c,
    "laststep":    lambda c: c.startswith(("Task3", "Task4")),
    "steer":       lambda c: c.startswith("Task7"),
}
ITER = lambda c: "_Iter_" in c  # noqa: E731

_NO_STEER = "the method cannot generate a specified fate"
_BULK = "bulk method: it predicts no cell-type distribution"
_NO_MAP = "prediction row i is not the descendant of source row i, so no transition map exists"
_ZERO = "the prediction equals the source pseudobulk at most targets, so the change is zero and the correlation undefined"
_ONE_PROFILE = "bulk emission: one repeated profile cannot answer a question about single cells"

SPEC = {
    # the exact source cells of the evaluation zarr; rollout = the cells of the first stage carried forward
    "Copy": dict(rollout=True, invalid={"steer": _NO_STEER}),
    # mean over the training time points of the bulk (per cell type, or pooled for the population columns)
    "Mean (bulk)": dict(rollout=False, invalid={"steer": _NO_STEER, "ctmap": _NO_MAP, "composition": _BULK}),
    # real cells of the target cell type from the nearest training stage, resampled
    "1-NN (cell retrieval)": dict(rollout=False, invalid={
        "laststep": "identical to Resample on the panel of Tasks 3 and 4 (the nearest training stage of E13.5 is "
                    "E12.5), so it is reported there once",
        "ctmap": _NO_MAP}),
    # the pseudobulk fit of `Linear bulk`, applied to each source cell and scored as cells
    "Linear bulk (sc emission)": dict(rollout=False, invalid={"steer": _NO_STEER}),
    # source-stage cells drawn with replacement (per-cell-type columns: drawn to the cell-type composition of the target)
    "Resample": dict(rollout=False, invalid={"steer": _NO_STEER, "ctmap": _NO_MAP}),
    # pseudobulk of the nearest training condition
    "1-NN (bulk)": dict(rollout=False, invalid={"composition": _BULK, "ctmap": _NO_MAP},
                        invalid_cols={**{f"Task{t}_{st}_{q}": _ZERO
                                         for t in (1, 2) for st in ("1step", "Iter")
                                         for q in ("perCT_delta", "perCT_logFC", "pop_delta", "pop_logFC")},
                                      "Task7_steer_multiclass": _ONE_PROFILE,
                                      "Task7_steer_pairwise": _ONE_PROFILE}),
    # real target cells drawn uniformly: the score of a perfect model at this number of cells
    "Data ceiling": dict(rollout=False, invalid={"ctmap": "no pairing with source cells"}),
    # source cell + change fitted per trajectory
    "Linear sc (all traj)": dict(rollout=False, invalid={"steer": _NO_STEER}),
    # source cell + pseudobulk change, scored with the known cell types of the source cells
    "Linear bulk (bulk-scored)": dict(rollout=False, invalid={
        "steer": _NO_STEER, "ctmap": "not scored in Tasks 5 and 6",
        "composition": "cell types are known by construction, so the composition would be that of the source"}),
}
for _f in ("gene", "pca", "vae"):
    SPEC[f"CellFlow-{_f} (rp)"] = dict(rollout=True, invalid={"steer": _NO_STEER})
for _f in ("expr", "embed"):
    SPEC[f"STATE-{_f} (rp)"] = dict(rollout=True, invalid={"steer": _NO_STEER})
for _t in ("C2S zero-shot", "InstructCell"):
    # cells generated from a text prompt that names the target cell type and day; mouse only
    SPEC[f"[textgen] {_t}"] = dict(rollout=False, species="mouse",
                                   invalid={"composition": "the cell type is given in the prompt, so proportions are an input",
                                            "ctmap": "no source cell"},
                                   invalid_cols={})
