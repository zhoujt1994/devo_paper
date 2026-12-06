"""Task 7, pairwise two-way steering accuracy over the eight source populations (step 5 of methods/2_17_steering.md).

For each anchor fate (hindbrain, first heart field), each model, each source population in which the anchor is forced, and
each other forced fate X of that source: the cells forced to the anchor and the cells forced to X (same source cells, same
noise) are classified as anchor or X.
  two_way         projection on the real anchor-X axis of the 30 genes with the largest |difference of the real centroids|,
                  boundary at the real midpoint; mean of the two fractions that fall on the correct side; chance = 0.5
  ceiling         the same rule applied to the real cells of the two fates
  norm_steer      (two_way - 0.5) / (ceiling - 0.5)
  two_way_zmk, ceiling_zmk, norm_steer_zmk
                  the same in the marker z-space across the forced fates of the source, each side standardised by its own
                  statistics (steer_zself.two_way_zself; markers: 20 per fate, then the 30 genes that separate the pair)
  pair_dist       1 - Pearson correlation of the two real centroids (1,925 genes)
  forced_cos      cosine of the two generated mean profiles
  du              difference of the stage scalar u between the source stage and E8.5a (from ladder_config)

Environment (pinned by the launcher run_t7_score.sh)
  DEVO_NO_CLIP_GEN=1   generated expression is scored as written, without a floor at 0 (the tables of the paper are `_noclip`)
  LADDER_MODELS        optional, comma-separated subset of ladder_config.MODELS
  LADDER_OUT           output csv (default eval_paths.T7/pairwise_metrics.csv)
  LADDER_MERGE=1       with LADDER_MODELS: replace the rows of the scored models in an existing csv, keep the other rows

Inputs
  eval_paths.ATLAS/mouse_data/seurat_object_E8.5a_processed.h5ad       real cells of the target stage
  <ladder_config.pred_dir(model)>/pred_<model>_<source tag>_<fate>.npy generated cells (step 3 of methods/2_17_steering.md, pipeline/baselines/)
Outputs
  LADDER_OUT (one row per model, anchor, source, other fate) -> source_data/embryo/ablation_scores/pairwise_metrics_noclip.csv
  and the Task 7 files of source_data/embryo/model_cache/; a text summary on standard output.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t34"))
import eval_paths as P
import ladder_config as C
import steer_zself as SZ
from gen_floor import floor_gen  # shared floor of generated expression; no change of the values under DEVO_NO_CLIP_GEN=1

slug = lambda f: f.replace('/', '_').replace(' ', '')

lx = lambda a: (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X))
real = anndata.read_h5ad(f"{P.ATLAS}/mouse_data/seurat_object_{C.TARGET_STAGE_TAG}_processed.h5ad").to_memory()
rct = real.obs["cell_type"].astype(str).str.lower().values
rX = lx(real).astype(np.float32); VAR = real.var_names.values
CTS = sorted(set(C.FULL9))
Xof = {ct: rX[rct == ct] for ct in CTS}                       # real cells per fate
cent_full = {ct: Xof[ct].mean(0) for ct in CTS}               # centroid over the 1,925 genes

def markers(a, b, k=30):
    d = np.abs(cent_full[a] - cent_full[b])
    return np.argsort(d)[::-1][:k]

def two_way(predA, predB, a, b):
    g = markers(a, b)
    cA, cB = cent_full[a][g], cent_full[b][g]
    mid, dirn = 0.5 * (cA + cB), (cA - cB)
    to_a = lambda M: ((M[:, g] - mid) @ dirn) > 0                 # nearest centroid = sign of the projection
    accA = to_a(predA).mean(); accB = (~to_a(predB)).mean()
    ceilA = to_a(Xof[a]).mean(); ceilB = (~to_a(Xof[b])).mean()
    return 0.5 * (accA + accB), 0.5 * (ceilA + ceilB)

# Marker set of the self-standardised score: per source configuration (the forced fates of the source), 20 genes per fate,
# the same definition as score_fidelity.MARKER_K. The cut to 30 genes inside two_way_zself is a later, separate step.
_MK = {}
def marker_idx(targets):
    k = tuple(targets)
    if k not in _MK:
        _MK[k] = SZ.marker_index(cent_full, list(targets), rX, rct, k=20)
    return _MK[k]

def pair_dist(a, b):                                             # 1 - pearson of the centroids
    return 1.0 - np.corrcoef(cent_full[a], cent_full[b])[0, 1]

cfg_by_tag = {c["tag"]: c for c in C.CONFIGS}
MODEL_NAMES = [m[0] for m in C.MODELS]
_only = os.environ.get("LADDER_MODELS")
if _only:
    _want = [x.strip() for x in _only.split(",") if x.strip()]
    _miss = [w for w in _want if w not in MODEL_NAMES]
    if _miss: raise SystemExit(f"not in ladder_config.MODELS: {_miss}")
    MODEL_NAMES = _want
_dest = os.environ.get("LADDER_OUT", f"{P.mkdir(P.T7)}/pairwise_metrics.csv")

rows = []
for MODEL in MODEL_NAMES:
    for anchor, tags in C.ANCHORS.items():
        for tag in tags:
            cfg = cfg_by_tag[tag]
            others = [t for t in cfg["targets"] if t != anchor]
            try:
                pA = floor_gen(np.load(C.pred_file(MODEL, tag, slug(anchor))).astype(np.float32))
            except FileNotFoundError:
                continue
            # the self-standardised transform is across fates, so every forced fate of this configuration is loaded
            # before any pair is scored; a fate whose file is missing is left out of the shared statistics.
            GEN = {}
            for _f in cfg["targets"]:
                _p = C.pred_file(MODEL, tag, slug(_f))
                GEN[_f] = floor_gen(np.load(_p).astype(np.float32)) if os.path.exists(_p) else None
            _gi = marker_idx(cfg["targets"])
            for X in others:
                try:
                    pX = floor_gen(np.load(C.pred_file(MODEL, tag, slug(X))).astype(np.float32))
                except FileNotFoundError:
                    continue
                acc, ceil = two_way(pA, pX, anchor, X)
                acc_z, ceil_z = SZ.two_way_zself(cent_full, cfg["targets"], _gi, GEN, Xof,
                                                 anchor, X, k=30)
                norm = (acc - 0.5) / (ceil - 0.5) if ceil > 0.5 else np.nan
                norm_z = ((acc_z - 0.5) / (ceil_z - 0.5)
                          if (ceil_z == ceil_z and ceil_z > 0.5) else np.nan)
                on = pA.mean(0) / np.linalg.norm(pA.mean(0)); ox = pX.mean(0) / np.linalg.norm(pX.mean(0))
                rows.append(dict(model=MODEL, anchor=anchor, dist_tag=tag, tier=cfg["tier"],
                                 du=cfg["du"], target=X, pair_dist=round(pair_dist(anchor, X), 3),
                                 two_way=round(acc, 3), ceiling=round(ceil, 3),
                                 two_way_zmk=round(float(acc_z), 3),
                                 ceiling_zmk=round(float(ceil_z), 3),
                                 norm_steer_zmk=round(float(norm_z), 3),
                                 norm_steer=round(norm, 3), forced_cos=round(float(on @ ox), 3)))

df = pd.DataFrame(rows)
# LADDER_MERGE=1: put a run on a subset of models back into the existing csv (same rule as FIDELITY_MERGE).
if os.environ.get("LADDER_MERGE") == "1" and _only and os.path.exists(_dest):
    _prev = pd.read_csv(_dest)
    _kept = _prev[~_prev.model.isin(df.model.unique())]
    print(f"  merged: kept {len(_kept)} rows for {_kept.model.nunique()} untouched models")
    df = pd.concat([_kept, df], ignore_index=True)
df.to_csv(_dest, index=False)

# --- text summary ---
L = ["# Task 7: pairwise two-way steering over the source populations (chance=0.5)\n"]
for anchor in C.ANCHORS:
    L.append(f"\n## anchor: {anchor}")
    for MODEL in MODEL_NAMES:
        s = df[(df.anchor == anchor) & (df.model == MODEL)]
        L.append(f"### {MODEL}")
        for tag in C.ANCHORS[anchor]:
            d = s[s.dist_tag == tag]
            if not len(d): continue
            cfg = cfg_by_tag[tag]
            items = ", ".join(f"vs {r.target}: {r.two_way:.2f}(norm {r.norm_steer:.2f}, pd {r.pair_dist:.2f})"
                              for _, r in d.iterrows())
            L.append(f"  {tag} (du={cfg['du']}, {cfg['tier']}): {items}")
print("\n".join(L))
_floor_mode = "UNCLIPPED" if os.environ.get("DEVO_NO_CLIP_GEN") == "1" else "CLIPPED(0-floor)"
print(f"\nwrote {_dest}  ({len(df)} pairs)  [{_floor_mode}]")
