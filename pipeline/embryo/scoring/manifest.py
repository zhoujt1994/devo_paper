"""Registry of the evaluated models and of the seven benchmark tasks (module; used by every inference and scoring step, see methods/2_00_data_and_software.md).

One entry per evaluated model: name, family, checkpoint, the environment variables that the inference of this model needs
(`env`; `env_by_kind` replaces `env` for one kind of inference: mouse, zebra, e125 = Tasks 3 and 4, gfswap = Task 7), and
whether a rollout exists. The inference launchers and the scorers ask this file for the checkpoint, the environment and the
name that the prediction files of a model carry for a task; nothing of this is written a second time in a launcher.

This is the registry of the original evaluation reduced to the models that the paper reports: the Devo arms of the ablation
figures (16 arms x 3 seeds, trained with three mouse cell types held out), the latent model that the main figures report,
the two conditioning-mode companions (`_both`), the two models after one optimizer step (random-initialization null), and
the STATE, CellFlow and text-generator entries of the comparison. Names, environment variables and checkpoint steps are
unchanged.

    python manifest.py --models [family]         one line per model: name|family|checkpoint|env
    python manifest.py --tasks                   one line per task
    python manifest.py --predictions NAME TASK   prediction files that (model, task) needs
    python manifest.py --pred_name NAME TASK     name of the model in the prediction files of the task
    python manifest.py --score_name NAME TASK    model string that the Task 1 and 2 scorer expects
    python manifest.py --ctmap_extra T5|T6 [--rollout] [--only SUBSTR[,SUBSTR]]   `alias=prediction_tag,...` for Tasks 5 and 6
    python manifest.py --e125_seed               path of the seed file of Tasks 3 and 4
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_paths as P  # noqa: E402

TRAIN = str(P.CKPT)                       # <run_name>/model_step<N>.pt
EVALP = str(P.PRED_ALL)                   # flat folder of benchmark predictions (one-step and rollout)
PRED = str(P.PRED)                        # <run_name>/t34/ and <run_name>/steer/
DS = str(P.EMBED)                         # conditioning tables
BASE_MODELS = str(P.WORK / "baselines" / "models")     # checkpoints of STATE and CellFlow (pipeline/baselines/)
# The text generators (C2S, InstructCell) write one h5ad of generated cells per model (pipeline/baselines/).
TEXTGEN_H5AD = str(P.BASE_PRED / "textgen")
TEXTGEN_FILE = {"c2s_zeroshot": "generated_mouse_zeroshot.h5ad",
                "instructcell": "generated_mouse_instructcell.h5ad"}

# ---------------------------------------------------------------- stage lists
# Held-out (target, source) stage pairs. All are generated and scored for Tasks 1, 2, 5 and 6.
MOUSE_PAIRS = [("E5.25", "E4.5"), ("E6.75", "E6.5"), ("E7.75", "E7.5"),
               ("E8.25", "E8.0"), ("E8.5a", "E8.25"), ("E13.5", "E12.5")]
ZEBRA_PAIRS = [("hpf4.8", "hpf4.3"), ("hpf7", "hpf6"), ("hpf8", "hpf7"),
               ("hpf11", "hpf10"), ("hpf12", "hpf11")]
MOUSE_ROLLOUT_N = 18          # E3.5 -> E13.5
ZEBRA_ROLLOUT_N = 14          # hpf3.3 -> hpf24

# The off-diagonal scores of Tasks 5 and 6 need at least 4 target cell types after removal of the diagonal; mouse E5.25
# (4 annotated cell types) and zebrafish hpf4.8 (3) do not reach this, so the first pair of each species has no
# off-diagonal score.
CTMAP_DROP = {"mouse": ["E5.25"], "zebrafish": ["hpf4.8"]}

# Task 7: the marker correlation uses these 5 fates, generated from the E5.5 epiblast source.
T7_HARD = ["hindbrain", "forebrain/midbrain", "spinal cord",
           "first heart field", "second heart field"]
T7_SRC = "epi5.5"

# ---------------------------------------------------------------- models
_ONEHOT = {"stage": f"{DS}/onehot_embeddings_stage.tsv",
           "species": f"{DS}/onehot_embeddings_species.tsv",
           "gf": f"{DS}/onehot_embeddings_growth_factor.tsv"}
_HELD = dict(heldout_ct=True, heldout_cts=("first heart field", "forebrain/midbrain", "hindbrain"),
             heldout_ct_species="mouse")

MODELS = []

# Ablation arms: one component changed from `ctrl`. The value is the environment that inference must carry because the
# arm was trained with it.
_HOCT_ENV = {
    "ctrl": {}, "srcdropk": {}, "nomom": {}, "noot": {}, "ssrep": {},
    "diff": {"DEVO_FM": "false"},
    "stage1h": {"DEVO_STAGE_EMBED_PATH": _ONEHOT["stage"]},
    "species1h": {"DEVO_SPECIES_EMBED_PATH": _ONEHOT["species"]},
    "gf1h": {"DEVO_GF_EMBED_PATH": _ONEHOT["gf"]},
    "nou": {"DEVO_NO_U_EMBED": "1"},
    "nodu": {"DEVO_DELTA_U_COND": "false"},
    "legacy": {"DEVO_SCM": "legacy"},
    "notext": {"DEVO_NO_TEXT_EMBED": "1"},      # stage text removed in training, so also in inference
    "symdrop": {}, "sym_srcdropk": {},
}
# Conditioning mode of the models trained with symmetric dropout of the stage text and of the scalar u: one mode per kind
# of inference. Mouse, Tasks 3 and 4 and Task 7 use u only; zebrafish uses the stage text only.
_HOCT_MODE = {"mouse": {"DEVO_NO_TEXT_EMBED": "1"}, "e125": {"DEVO_NO_TEXT_EMBED": "1"},
              "gfswap": {"DEVO_NO_TEXT_EMBED": "1"}, "zebra": {"DEVO_NO_U_EMBED": "1"}}
_HOCT_SEEDS = (42, 1, 2)
for _arm, _env in _HOCT_ENV.items():
    for _s in _HOCT_SEEDS:
        _n = f"v2u_hoct_{_arm}_s{_s}"
        _m = dict(name=_n, family="devo", arm=f"hoct-{_arm}",
                  ckpt=f"{TRAIN}/{_n}/model_step030000.pt", env=dict(_env),
                  train=dict(steps=30000, **_HELD))
        if _arm in ("symdrop", "sym_srcdropk"):
            _m["env_by_kind"] = {k: dict(v) for k, v in _HOCT_MODE.items()}
        MODELS.append(_m)

# Latent model (reported in the main figures): the `symdrop` recipe with the flow in a learned 200-dimensional latent space.
# Inference must carry the same DEVO_LATENT* variables as training, otherwise the gene-space model is built and the
# checkpoint does not load.
_LAT200 = {"DEVO_LATENT": "ae", "DEVO_LATENT_K": "200",
           "DEVO_LATENT_BASIS": str(P.EMB / "latent" / "basis_embryo_train.npz")}
for _s in _HOCT_SEEDS:
    _n = f"v2u_hoct_symdrop_latae200r5_s{_s}"
    MODELS.append(dict(name=_n, family="devo", arm="hoct-symdrop_latae200r5",
                       ckpt=f"{TRAIN}/{_n}/model_step030000.pt",
                       env=dict(_LAT200), env_by_kind={_k: {**_LAT200, **_v} for _k, _v in _HOCT_MODE.items()},
                       train=dict(steps=30000, **_HELD)))

# Random-initialization null: the `symdrop` recipe and the latent recipe after one optimizer step (the training run saves
# model_step000000.pt after the first update), seed 42.
for _n, _env in (("v2u_hoct_symdrop_init_s42", {}),
                 ("v2u_hoct_symdrop_latae200r5_init_s42", dict(_LAT200))):
    MODELS.append(dict(name=_n, family="devo", arm="hoct-" + _n[len("v2u_hoct_"):-len("_s42")],
                       ckpt=f"{TRAIN}/{_n}/model_step000000.pt",
                       env=dict(_env), env_by_kind={_k: {**_env, **_v} for _k, _v in _HOCT_MODE.items()},
                       train=dict(steps=1, **_HELD)))

# `_both`: the two symmetric-dropout arms inferred with stage text AND u present (no environment). Separate entries
# (separate prediction names) that share the checkpoint of the arm.
for _arm in ("symdrop", "sym_srcdropk"):
    for _s in _HOCT_SEEDS:
        _base = f"v2u_hoct_{_arm}_s{_s}"
        MODELS.append(dict(name=f"{_base}_both", family="devo", arm=f"hoct-{_arm}_both",
                           ckpt=f"{TRAIN}/{_base}/model_step030000.pt", env={},
                           train=dict(steps=30000, **_HELD)))

# ZINB arms: auxiliary ZINB loss on the `ctrl` recipe, trained on the raw-count zarr. `zinb_ctrl_fx` emits the ordinary flow
# output (the ZINB head is a loss only); `_emean` is a second inference of the same checkpoints that emits the mean of the
# negative binomial (DEVO_ZINB_EMIT=mean).
for _s in _HOCT_SEEDS:
    _base = f"v2u_hoct_zinb_ctrl_fx_s{_s}"
    MODELS.append(dict(name=_base, family="devo", arm="hoct-zinb_ctrl_fx",
                       ckpt=f"{TRAIN}/{_base}/model_step030000.pt", env={}, train=dict(steps=30000, **_HELD)))
    MODELS.append(dict(name=f"{_base}_emean", family="devo", arm="hoct-zinb_ctrl_fx_emean",
                       ckpt=f"{TRAIN}/{_base}/model_step030000.pt",
                       env={"DEVO_ZINB_EMIT": "mean"}, train=dict(steps=30000, **_HELD)))

# STATE (pipeline/baselines/): target-u conditioning on the cross-species aligned u, final checkpoint at 48,000 steps.
# `expr` predicts expression (X_hvg), `se` predicts the SE embedding. `_bal` is the expression model trained with a species
# share of 1/3 per step; it is the STATE (expression) entry of the figures. Seeds: 42 (no suffix), 1, 2.
for _v, _ek in (("expr", "X_hvg"), ("se", "X_se")):
    for _sd in ("", "_s1", "_s2"):
        _n = f"state_{_v}_nc_tgt{_sd}"
        MODELS.append(dict(name=_n, family="state", arm=f"STATE-{_v}-nc-tgt",
                           ckpt=f"{BASE_MODELS}/{_n}/run/checkpoints/final.ckpt", env={"EMBED_KEY": _ek},
                           train=dict(max_steps=48000, set_len=512, batch=16, batch_encoder=True, shared_u=True,
                                      src_cond=False, fourier=False, train_seed=int(_sd[2:]) if _sd else 42)))
for _sd in ("", "_s1", "_s2"):
    _n = f"state_expr_nc_tgt_bal{_sd}"
    MODELS.append(dict(name=_n, family="state", arm="STATE-expr-nc-tgt-bal",
                       ckpt=f"{BASE_MODELS}/{_n}/run/checkpoints/final.ckpt",
                       # STATE_DATA: the data build on which the arm was trained (its perturbation feature table)
                       env={"EMBED_KEY": "X_hvg", "STATE_DATA": "models/state_expr_nc_tgt"},
                       train=dict(max_steps=48000, set_len=512, batch=16, batch_encoder=True, shared_u=True,
                                  src_cond=False, fourier=False, step_balance=True,
                                  train_seed=int(_sd[2:]) if _sd else 42)))

# CellFlow (pipeline/baselines/): aligned-u, target-u conditioning, seeds 0, 1, 2, checkpoint at 180,000 iterations, in
# gene, PCA and VAE space. The name is the prediction tag.
for _sp in ("gene", "pca", "vae"):
    for _cfseed in (0, 1, 2):
        _dir = f"{BASE_MODELS}/_abl/cellflow_{_sp}_abl_aln_u_s{_cfseed}"
        _pfx = f"cf_{_sp}_abl_aln_u_s{_cfseed}_it180000"
        MODELS.append(dict(name=f"cf_{_sp}_alnu_s{_cfseed}_it180000", family="cellflow", arm=f"CF-{_sp}-alnu-sweep",
                           space=_sp, armdir=_dir, ckpt=f"{_dir}/checkpoint/sweep/{_pfx}_CellFlow.pkl",
                           ckpt_dir=f"{_dir}/checkpoint/sweep", ckpt_prefix=_pfx, rollout=True,
                           train=dict(max_iters=180000, shared_u=True, src_cond=False, balanced=True,
                                      train_seed=_cfseed, data_seed=_cfseed)))

# Two reference rows without a checkpoint (generated by pipeline/baselines/).
MODELS += [dict(name="resamplectfulln2500_mouse", family="baseline", arm="resample-perCT", ckpt=None, env={}),
           dict(name="dataceil_mouse", family="baseline", arm="data-ceiling", ckpt=None, env={})]
# Text generators: no source cell, scored on Tasks 1, 3 and 7 only.
MODELS += [dict(name=n, family="textgen", arm=n, ckpt=None, env={}, train={}) for n in ("c2s_zeroshot", "instructcell")]

BY_NAME = {m["name"]: m for m in MODELS}

# ---------------------------------------------------------------- tasks
# Seed of Tasks 3 and 4: real E12.5 cells, balanced across cell types, the same file for every model.
CANONICAL_E125_SEED = f"{P.T34}/seed_t34_e125_exact.npz"

TASKS = [
    dict(id="T1", name="mouse expression change", species="mouse", infer="mouse",
         parts=len(MOUSE_PAIRS), families=("devo", "cellflow", "state", "textgen")),
    dict(id="T2", name="zebrafish expression change", species="zebrafish", infer="zebra",
         parts=len(ZEBRA_PAIRS), families=("devo", "cellflow", "state")),
    dict(id="T3", name="cell-type specificity", species="mouse", infer="e125",
         parts=3, families=("devo", "cellflow", "state", "textgen")),
    dict(id="T4", name="non-linear dynamics", species="mouse", infer="e125",
         parts=3, families=("devo", "cellflow", "state")),
    dict(id="T5", name="mouse cell-type transition", species="mouse", infer=None,
         parts=len(MOUSE_PAIRS) - len(CTMAP_DROP["mouse"]), families=("devo", "cellflow", "state")),
    dict(id="T6", name="zebrafish cell-type transition", species="zebrafish", infer=None,
         parts=len(ZEBRA_PAIRS) - len(CTMAP_DROP["zebrafish"]), families=("devo", "cellflow", "state")),
    dict(id="T7", name="language-based cell generation", species="mouse", infer="gfswap",
         parts=len(T7_HARD), families=("devo", "textgen")),
]
BY_ID = {t["id"]: t for t in TASKS}

# The Task 7 predictions and score rows carry the model name without the prefix `v2u_`. Tasks 5 and 6 read the Task 1 and 2
# predictions (full name) and key their rows by the name without the prefix (the alias of --ctmap_extra).
_STRIP_V2U = ("T7",)


def run_name(name):
    """Training run (checkpoint folder) of a model: the name without an inference-variant suffix."""
    return re.sub(r"_(both|emean)$", "", name)


def pred_name(name, task_id):
    """Name that the prediction files of this model carry for this task."""
    if task_id in _STRIP_V2U:
        return name.replace("v2u_", "")
    return name


def score_name(name, task_id):
    """Model string that analyze_comprehensive.py expects. The scorer builds pred_<model>_<target>_unknown.npy, and the
    zebrafish predictions carry the infix `_zebra`, so for Task 2 the infix is part of the model string."""
    n = pred_name(name, task_id)
    if task_id == "T2" and not n.endswith("_zebra"):
        return f"{n}_zebra"
    return n


def predictions_for(name, task_id):
    """Files that (model, task) must have produced. A glob is returned as (pattern, expected count)."""
    t = BY_ID[task_id]
    fam = BY_NAME[name]["family"] if name in BY_NAME else "devo"
    n = pred_name(name, task_id)
    if fam == "textgen":
        return [f"{TEXTGEN_H5AD}/{TEXTGEN_FILE[name]}"]
    if t["id"] == "T1":
        return [f"{EVALP}/pred_{n}_{t_}_unknown.npy" for t_, _ in MOUSE_PAIRS]
    if t["id"] == "T2":
        return [f"{EVALP}/pred_{n}_zebra_{t_}_unknown.npy" for t_, _ in ZEBRA_PAIRS]
    if t["id"] in ("T3", "T4"):
        return [f"{PRED}/{run_name(name)}/t34/pred_{n}_tde125_E13.5_unknown.npy"]
    if t["id"] in ("T5", "T6"):
        return predictions_for(name, "T1" if t["id"] == "T5" else "T2")     # no new files
    if t["id"] == "T7":
        return [(f"{PRED}/{run_name(name)}/steer/pred_{n}_{T7_SRC}_*.npy", 9)]
    return []


if __name__ == "__main__":
    a = sys.argv[1:] or ["--tasks"]
    if a[0] == "--models":
        fam = a[1] if len(a) > 1 else None
        for m in MODELS:
            if fam and m["family"] != fam:
                continue
            env = ";".join(f"{k}={v}" for k, v in m["env"].items())
            print(f"{m['name']}|{m['family']}|{m['ckpt'] or '-'}|{env}")
    elif a[0] == "--tasks":
        for t in TASKS:
            print(f"{t['id']}|{t['name']}|infer={t['infer']}|parts={t['parts']}|"
                  f"families={','.join(t['families'])}")
    elif a[0] == "--ctmap_extra":
        # compute_ct_transition.py takes CTMAP_EXTRA as "alias=prediction_tag,...": the rows of the transition tables are
        # keyed by the alias. --rollout gives the rollout prediction tags (the rollout map scores generated source ->
        # generated target, so both ends come from the chain). --only keeps the models whose name contains one of the
        # comma-separated substrings.
        _roll = "--rollout" in a
        t = BY_ID[a[1]]
        _only = a[a.index("--only") + 1].split(",") if "--only" in a else None
        pairs = []
        for m in MODELS:
            if m["family"] not in t["families"] or not m.get("evaluated", True):
                continue
            if _only and not any(o and o in m["name"] for o in _only):
                continue
            if a[1] == "T5":
                tag = pred_name(m["name"], "T5")
                if _roll:
                    tag = f"{tag}_rollout"
            else:
                tag = pred_name(m["name"], "T2")
                if not tag.endswith("_zebra"):
                    tag += "_zebra"
                if _roll:
                    tag = f"{tag}_rollout"        # <model>_zebra_rollout_<stage>
            alias = m["name"].replace("v2u_", "")
            pairs.append(f"{alias}={tag}")
        # Copy floor of the rollout map: the cells of the first stage of the chain, copied unchanged to every later
        # stage. It has no checkpoint, so it is added here.
        if "--rollout" in a:
            pairs.append("copy_rollout=copyroll")
        print(",".join(pairs))
    elif a[0] == "--score_name":
        print(score_name(a[1], a[2]))
    elif a[0] == "--e125_seed":
        print(CANONICAL_E125_SEED)
    elif a[0] == "--pred_name":
        print(pred_name(a[1], a[2]))
    elif a[0] == "--predictions":
        for f in predictions_for(a[1], a[2]):
            print(f if isinstance(f, str) else f"{f[0]}  (expect {f[1]})")
    else:
        raise SystemExit(__doc__)
