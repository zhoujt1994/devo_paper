"""Configuration of Task 7 (steering to a forced fate): source populations, forced fates and model list (module).

Read by the steering inference (pipeline/embryo/inference/run_steer_infer.sh, run_distal_swap.py; step 3 of
methods/2_17_steering.md) and by the Task 7 scorers (score_fidelity.py, score_ladder.py, score_steer_split.py; steps 5 and 6 of methods/2_17_steering.md).

Design. A terminal fate is fixed as anchor and its lineage in the published lineage tree of mouse embryogenesis (TOME) is walked
back; at each ancestor the valid forced fates are the descendants of the ancestor at E8.5a. Two anchors:
  hindbrain (neural)  : rostral neuroectoderm -> epiblast (neural tier) -> pluripotent epiblast
  first heart field   : splanchnic mesoderm -> nascent mesoderm -> pluripotent epiblast
The pluripotent epiblast (E6.25, E5.5) is the last common ancestor of both anchors, so it is shared and takes all 9 fates.

Inputs
  scoring/manifest.py                         checkpoint and inference environment of every Devo model (kind `gfswap`)
  eval_paths.TEST_ZARRS/<name>.zarr           source zarr stores (see CONFIGS)
Outputs: none (constants; the command line prints one configuration or the model rows for the launcher).

    python ladder_config.py <index 0..7>      ->  <source zarr without .zarr>|<source cell type>|<tag>|<fate>|<fate>|...
    python ladder_config.py --models          ->  one line per model: <name>|<checkpoint>|<mode>|<KEY=VALUE;KEY=VALUE>
                                                  (T7_MODELS or T7_MODELS_FILE restricts the lines to the listed names)
"""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402
import manifest as _M  # noqa: E402

TZD = str(P.TEST_ZARRS)
TARGET_STAGE = "embryonic day 8.5a"
TARGET_STAGE_TAG = "E8.5a"
U_TARGET = 0.38

NEURAL = ["hindbrain", "forebrain/midbrain", "spinal cord"]
# Forced fates of the nascent mesoderm sources (naM7.25, naM7.0): the three E8.5a fates that the lineage tree
# (source_data/embryo/tome_edges.csv) reaches from E7.0 / E7.25 nascent mesoderm.
MESO = ["first heart field", "second heart field", "paraxial mesoderm b"]
FULL9 = ["hindbrain", "forebrain/midbrain", "spinal cord", "first heart field",
         "second heart field", "paraxial mesoderm b", "primitive erythroid cells",
         "endothelium", "gut"]

# each: tag, source zarr (without .zarr), source cell type, difference of the stage scalar u to E8.5a, forced fates, lineage tier.
# The five <source stage>_<next stage>_unknown stores are the evaluation zarr stores of the one-step inference
# (run_inference.create_test_zarr; 2,500 cells per stage). `mouse_unseen_bifur825` and `splanchnic_e8_e825` are two older
# stores of E8.0 cells (see step 2 of methods/2_17_steering.md).
CONFIGS = [
    dict(tag="rNE8.0",  src=f"{TZD}/mouse_unseen_bifur825",      ct="rostral neuroectoderm", du=0.06, targets=["hindbrain", "forebrain/midbrain"],            tier="H-committed"),
    dict(tag="epi7.25", src=f"{TZD}/E7.25_E7.5_unknown",         ct="epiblast",              du=0.13, targets=NEURAL,                                          tier="H-neural"),
    dict(tag="epi6.5",  src=f"{TZD}/E6.5_E6.75_unknown",         ct="epiblast",              du=0.19, targets=NEURAL,                                          tier="H-neural"),
    dict(tag="spM8.0",  src=f"{TZD}/splanchnic_e8_e825",         ct="splanchnic mesoderm",   du=0.06, targets=["first heart field", "second heart field"],     tier="C-committed"),
    dict(tag="naM7.25", src=f"{TZD}/E7.25_E7.5_unknown",         ct="nascent mesoderm",      du=0.13, targets=MESO,                                            tier="C-meso"),
    dict(tag="naM7.0",  src=f"{TZD}/E7.0_E7.25_unknown",         ct="nascent mesoderm",      du=0.15, targets=MESO,                                            tier="C-meso"),
    dict(tag="epi6.25", src=f"{TZD}/E6.25_E6.5_unknown",         ct="epiblast",              du=0.21, targets=FULL9,                                           tier="pluripotent"),
    dict(tag="epi5.5",  src=f"{TZD}/E5.5_E6.25_unknown",         ct="epiblast",              du=0.25, targets=FULL9,                                           tier="pluripotent"),
]

# sources over which each anchor is measured (the anchor must be among the forced fates of the source)
ANCHORS = {
    "hindbrain":         [c["tag"] for c in CONFIGS if "hindbrain" in c["targets"]],
    "first heart field": [c["tag"] for c in CONFIGS if "first heart field" in c["targets"]],
}


# ---------------------------------------------------------------------------------------------
# MODELS: (name, checkpoint, mode, environment). Generated from scoring/manifest.py, which holds the checkpoint and the
# inference environment of every Devo model, so that this list and the list that the figures read are the same.
#
# name   the manifest name without the prefix `v2u_` (manifest.pred_name(name, "T7")); the prediction files and the rows of
#        the score tables carry this name.
# mode   0 = stage text and stage scalar u both present; 1 = u only (the launcher sets DEVO_NO_TEXT_EMBED=1). The arms trained
#        with symmetric stage dropout take the mode of the manifest for kind `gfswap` (u only); every other arm has mode 0 and
#        any removal of a conditioning branch is carried by its environment.
def _hoct_rows():
    out = []
    for mm in _M.MODELS:
        if not mm["arm"].startswith("hoct-") or not mm.get("evaluated", True):
            continue
        env = dict(mm["env"]); env.update(mm.get("env_by_kind", {}).get("gfswap", {}))
        mode = 1 if (mm["arm"] in ("hoct-symdrop", "hoct-sym_srcdropk")
                     or str(mm.get("env_by_kind", {}).get("gfswap", {}).get("DEVO_NO_TEXT_EMBED", "")) == "1") else 0
        # the u-only mode is expressed by the mode field, not by a second entry in the environment
        if mode == 1:
            env.pop("DEVO_NO_TEXT_EMBED", None)
        out.append((_M.pred_name(mm["name"], "T7"), mm["ckpt"], mode,
                    ";".join(f"{k}={v}" for k, v in sorted(env.items()))))
    return out


MODELS = _hoct_rows()

# Comparison rows of Task 7. Their predictions are written by pipeline/baselines/ (no checkpoint), so the checkpoint field is
# the word "BASELINE" and the inference launcher skips them. The scorers only read predictions, so they score these rows as
# any other.
#   copy_source  source cells unchanged
#   1nn          cells of the nearest training condition (250 cells)
#   1nnbulk      the same retrieval at bulk resolution (mean over all cells of the nearest condition)
#   dataceil     250 real cells of the forced fate
MODELS += [("copy_source", "BASELINE", 0, ""), ("1nn", "BASELINE", 0, ""),
           ("1nnbulk", "BASELINE", 0, ""), ("dataceil", "BASELINE", 0, "")]
# Replicate draws: `1nn` and `dataceil` sample N_SUB cells from a pool, so they have r0, r1, r2 (seeds 1000, 1001, 1002).
# `1nnbulk` and `copy_source` contain no draw.
MODELS += [(f"{_b}_r{_r}", "BASELINE", 0, "") for _b in ("1nn", "dataceil") for _r in range(3)]

N_SUB = 250

_DEVO_NAMES = {_M.pred_name(m["name"], "T7"): m["name"] for m in _M.MODELS if m["arm"].startswith("hoct-")}


def pred_dir(model):
    """Folder of the steering predictions of one model: eval_paths.PRED/<run_name>/steer/ for a Devo model, and for a
    comparison row the folder under eval_paths.BASE_PRED that holds its files (<method>/ or <method>/steer/)."""
    if model in _DEVO_NAMES:
        return str(P.PRED / _M.run_name(_DEVO_NAMES[model]) / "steer")
    for pat in (f"{P.BASE_PRED}/*/steer/pred_{model}_*.npy", f"{P.BASE_PRED}/*/pred_{model}_*.npy"):
        hits = sorted(glob.glob(pat))
        # `1nn` must not match the files of `1nnbulk` or `1nn_r0`: require a source tag directly after the name
        hits = [h for h in hits if any(os.path.basename(h).startswith(f"pred_{model}_{c['tag']}_") for c in CONFIGS)]
        if hits:
            return os.path.dirname(hits[0])
    return str(P.BASE_PRED / "t7" / "steer")


def pred_file(model, tag, fate_slug):
    """Path of one prediction file, pred_<model>_<source tag>_<fate>.npy."""
    return f"{pred_dir(model)}/pred_{model}_{tag}_{fate_slug}.npy"


if __name__ == "__main__":
    if sys.argv[1] == "--models":
        # T7_MODELS_FILE (one name per line) or T7_MODELS (separated by commas or blanks) restricts the output.
        _f = os.environ.get("T7_MODELS_FILE", "").strip()
        _only = open(_f).read() if _f else os.environ.get("T7_MODELS", "").strip()
        _only = _only.strip()
        _sel = [x for x in _only.replace(",", " ").split() if x] if _only else None
        for row in MODELS:
            if _sel is not None and row[0] not in _sel:
                continue
            n, ck, nt = row[0], row[1], row[2]
            env = row[3] if len(row) > 3 else ""
            print(f"{n}|{ck}|{nt}|{env}")
    else:
        c = CONFIGS[int(sys.argv[1])]
        print(f"{c['src']}|{c['ct']}|{c['tag']}|{'|'.join(c['targets'])}")
