"""Bars of the component-ablation figures (Figures S7 and S8) and the names of each model in every score table (module).

For each bar, `bars()` gives the label, the model names per score source and seed, and the components that differ from the
reference model. The names are derived from manifest.py, so the launchers, the scorers and the figures use one list.

Score sources and the form of the model name in each:
  sub / zsub        mouse and zebrafish expression change (ev_*.csv): full name; the rollout tables append `_rollout`,
                    the zebrafish tables carry the infix `_zebra`
  td                laststep_onestep_anova.csv (Tasks 3 and 4): full name
  ctm / ctmz        ct_alignment_{mouse,zebrafish}.csv (Tasks 5 and 6): name without the prefix `v2u_`
  ctmroll / ctmzroll  the rollout tables of Tasks 5 and 6, same names
  t6                the Task 7 tables: name without the prefix `v2u_`

    python hoct_manifest.py            list the bars
    python hoct_manifest.py sub        names of one score source, in bar order
    python hoct_manifest.py --json F   write the bars of the deployed mode to F (ablation_arms.json)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import manifest as EV  # noqa: E402

SEEDS = (42, 1, 2)
SOURCES = ["sub", "zsub", "td", "ctm", "ctmz", "ctmroll", "ctmzroll", "t6"]


def _tags(arm):
    """The name of one arm in every score source, one entry per seed, from the model registry."""
    ms = [m for m in EV.MODELS if m["arm"] == f"hoct-{arm}" and m.get("evaluated", True)]

    def _seed(m):                                   # `_both` names end in "_s42_both": read the seed before the suffix
        t = m["name"].rsplit("_s", 1)[1]
        return SEEDS.index(int(t.split("_")[0]))
    ms.sort(key=_seed)
    full = [m["name"] for m in ms]
    short = [EV.pred_name(m["name"], "T7") for m in ms]
    return {"sub": full, "zsub": full, "td": full, "ctm": short, "ctmz": short,
            "ctmroll": short, "ctmzroll": short, "t6": short}


# (label, arm, {component: level}). The reference model is `ctrl` (all text embeddings, no dropout). The order follows the
# rows of the design matrix of the figure.
BARS = [
    ("control (all-LLM)",   "ctrl",         {}),
    ("stage/U dropout",     "symdrop",      {"drop": "on"}),
    ("dropout + latent",    "symdrop_latae200r5", {"drop": "on", "latent": "on"}),
    ("known-gf src drop",   "srcdropk",     {"srcdrop": "on"}),
    ("dropout + src drop",  "sym_srcdropk", {"drop": "on", "srcdrop": "on"}),
    ("no stage text",       "notext",       {"stage": "off"}),
    ("stage one-hot",       "stage1h",      {"stage": "1h"}),
    ("species one-hot",     "species1h",    {"species": "1h"}),
    ("gf one-hot",          "gf1h",         {"gf": "1h"}),
    ("no U",                "nou",          {"u": "off"}),
    ("no delta-U",          "nodu",         {"du": "off"}),
    ("no moment",           "nomom",        {"moment": "off"}),
    ("legacy src-cond",     "legacy",       {"srccond": "legacy"}),
    ("SS re-predict",       "ssrep",        {"ss": "rep"}),
    # Both ZINB bars are trained on the raw-count zarr with the ZINB loss; the first emits the flow output, the second the
    # mean of the negative binomial.
    ("ZINB loss (raw ct)",  "zinb_ctrl_fx",       {"zinb": "on"}),
    ("ZINB emit mean",      "zinb_ctrl_fx_emean", {"zinb": "on"}),
    ("diffusion",           "diff",         {"proc": "ddpm"}),
    ("no OT coupling",      "noot",         {"ot": "shuf"}),
]

# Arms trained with symmetric dropout are scored in the conditioning mode in which they are used (u only for mouse, stage
# text only for zebrafish); every other arm has one mode, with text and u.
MODE_FORCED = {"symdrop", "sym_srcdropk", "symdrop_latae200r5"}
# Arms scored in the deployed mode only (absent from mode "both").
DEP_ONLY = {"symdrop_latae200r5"}

MODES = ("dep", "both")

# Models that enter the score cache in the deployed mode without being bars of the ablation figure.
CACHE_EXTRA = [("Devo (latent)", "symdrop_latae200r5", {"latent": "on"}),
               ("Null (random init, gene)", "symdrop_init", {}),
               ("Null (random init, latent)", "symdrop_latae200r5_init", {"latent": "on"})]


def bars(mode="dep", cache=False):
    """[(label, names per score source, mode_forced, components)] in bar order.

    mode="dep"   the symmetric-dropout arms in their single-branch mode, every other arm in its one mode.
    mode="both"  stage text and u present in every bar: the symmetric-dropout arms are replaced by their `_both` inference.
    cache=True   adds CACHE_EXTRA (deployed mode only).
    """
    out = []
    for lab, arm, ov in BARS:
        if mode == "both" and arm in DEP_ONLY:
            continue
        a = f"{arm}_both" if (mode == "both" and arm in MODE_FORCED) else arm
        out.append((lab, _tags(a), arm in MODE_FORCED and mode == "dep", ov))
    if cache and mode == "dep":
        out += [(lab, _tags(arm), True, ov) for lab, arm, ov in CACHE_EXTRA]
    return out


def tags(source, mode="dep"):
    """Every name of one score source, in bar order, without duplicates."""
    out = []
    for _, t, _, _ in bars(mode):
        for x in t[source]:
            if x not in out:
                out.append(x)
    return out


def arms_json():
    """The bars of the deployed mode in the form of source_data/embryo/ablation_scores/ablation_arms.json."""
    arm_of = {lab: arm for lab, arm, _ in BARS}
    return [dict(label=lab, arm=arm_of[lab], overrides=ov, mode_forced=forced, tags=t)
            for lab, t, forced, ov in bars("dep")]


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--json":
        json.dump(arms_json(), open(sys.argv[2], "w"), indent=1)
    elif len(sys.argv) > 1 and sys.argv[1] in SOURCES:
        print(" ".join(tags(sys.argv[1])))
    else:
        n = 0
        for lab, t, forced, ov in bars():
            n += len(t["sub"])
            print(f"{lab:22s} seeds={len(t['sub'])} forced={int(forced):d} {ov}")
        print(f"\n{len(BARS)} arms, {n} models")
