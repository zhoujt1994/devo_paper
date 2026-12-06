"""Task 7, fidelity of forced-fate cells to the real cells of the forced fate (step 5 of methods/2_17_steering.md).

For each model and each pluripotent source (E5.5 and E6.25 epiblast; all 9 fates forced), and for each forced fate X:
  landed_acc          fraction of generated cells whose nearest real E8.5a fate centroid (cosine in the marker z-space, both
                      sides standardised by the REAL statistics across fates) is X
  landed_acc_zself    the same assignment with the generated cells standardised by their own statistics across fates
                      (steer_zself.landed_zself); n_fates_zself = number of fates that entered these statistics
  ceiling             the same assignment applied to the real cells of X
  marker_corr         for each of the top MARKER_K marker genes of X: Pearson correlation, across the fates, of the real
                      centroids with the generated per-fate means; mean over the genes (steer_zself.marker_corr_across_ct);
                      marker_corr_ngene / marker_corr_nfate = genes and fates that entered
  marker_corr_own20   Pearson across the top MARKER_K marker genes of X, generated mean of X against real centroid of X
  marker_corr_panel   the same across the union of the marker genes of all fates
  plurality_landed    fate on which the largest number of the generated cells land

Markers: per fate, the MARKER_K = 20 genes with the largest (centroid of the fate - mean of the real cells of the other 8
fates); the union over the 9 fates is the marker panel.

Environment (pinned by the launcher run_t7_score.sh)
  DEVO_NO_CLIP_GEN=1   generated expression is scored as written, without a floor at 0 (the tables of the paper are `_noclip`)
  FIDELITY_MODELS      optional, comma-separated subset of ladder_config.MODELS
  FIDELITY_OUT         output csv (default eval_paths.T7/fidelity_metrics.csv)
  FIDELITY_MERGE=1     with FIDELITY_MODELS: replace the rows of the scored models in an existing csv, keep the other rows
  T7_SRCS              source tags, default "epi5.5,epi6.25"

Inputs
  eval_paths.ATLAS/mouse_data/seurat_object_E8.5a_processed.h5ad       real cells of the target stage
  <ladder_config.pred_dir(model)>/pred_<model>_<source tag>_<fate>.npy generated cells (250 x 1,925), step 3 of methods/2_17_steering.md and
                                                                       pipeline/baselines/
Outputs
  FIDELITY_OUT (one row per model, source, forced fate) -> source_data/embryo/ablation_scores/fidelity_metrics_noclip.csv
  and the Task 7 files of source_data/embryo/model_cache/; a text summary on standard output.
"""
import os, sys
from pathlib import Path
import numpy as np, pandas as pd, anndata

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "t34"))
import eval_paths as P
from gen_floor import floor_gen  # shared floor of generated expression; no change of the values under DEVO_NO_CLIP_GEN=1
import ladder_config as C
import steer_zself as SZ

slug = lambda f: f.replace('/', '_').replace(' ', '')
SRCS = os.environ.get("T7_SRCS", "epi5.5,epi6.25").split(",")   # pluripotent sources: all 9 fates forced
TARGETS = C.FULL9

lx = lambda a: (a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X))
real = anndata.read_h5ad(f"{P.ATLAS}/mouse_data/seurat_object_{C.TARGET_STAGE_TAG}_processed.h5ad").to_memory()
rct = real.obs["cell_type"].astype(str).str.lower().values
rX = lx(real).astype(np.float32); VAR = real.var_names.values
Xof = {ct: rX[rct == ct] for ct in TARGETS}
cent = {ct: Xof[ct].mean(0) for ct in TARGETS}

# MARKER_K = markers taken per fate. The union over the nine fates is 125 genes.
MARKER_K = 20
# marker set for the multi-way classification: top MARKER_K genes per fate against the other 8
pmask = np.isin(rct, TARGETS)
mk = []
for f in TARGETS:
    d = cent[f] - rX[pmask & (rct != f)].mean(0)
    mk += list(VAR[np.argsort(d)[::-1][:MARKER_K]])
mk = list(dict.fromkeys(mk)); gidx = np.array([np.where(VAR == m)[0][0] for m in mk])
CM = np.stack([cent[f][gidx] for f in TARGETS])                    # (9, G) centroids
mu, sd = CM.mean(0), CM.std(0) + 1e-8
def z(M):
    Mz = (M - mu) / sd; return Mz / (np.linalg.norm(Mz, axis=1, keepdims=True) + 1e-8)
CZ = z(CM)
def landed(M): return (z(M[:, gidx]) @ CZ.T).argmax(1)            # nearest real centroid among all 9

# The self-standardised variant (steer_zself.py) uses the same marker set (gidx is in order of discovery here and sorted
# there; the z-score is per gene and the score is a cosine over the gene axis, so only the set matters).
assert np.array_equal(np.sort(gidx), SZ.marker_index(cent, TARGETS, rX, rct, k=MARKER_K)), \
    "steer_zself.marker_index no longer reproduces this script's marker set"

# landed ceiling of the real cells (per fate)
ceil = {f: (landed(Xof[f]) == i).mean() for i, f in enumerate(TARGETS)}

_MODEL_NAMES = [m[0] for m in C.MODELS]
_only = os.environ.get("FIDELITY_MODELS")
if _only:
    _want = [x.strip() for x in _only.split(",") if x.strip()]
    _miss = [w for w in _want if w not in _MODEL_NAMES]
    if _miss:
        raise SystemExit(f"not in ladder_config.MODELS: {_miss}")
    _MODEL_NAMES = _want
_OUT_CSV = os.environ.get("FIDELITY_OUT", f"{P.mkdir(P.T7)}/fidelity_metrics.csv")

rows, L = [], ["# Task 7: fidelity to real cells (multi-way landed accuracy + marker correlation)\n",
               f"markers={len(mk)} | real-cell landed ceiling (avg)={np.mean(list(ceil.values())):.2f}\n"]
for MODEL in _MODEL_NAMES:
    for SRC in SRCS:
        conf = np.zeros((len(TARGETS), len(TARGETS)))
        # Load every forced fate that this (model, source) has before any of them is scored: the self-standardised
        # transform is across fates. A partial fate set is scored too; `n_fates_zself` records how many fates entered.
        GEN = {}
        for f in TARGETS:
            _p = C.pred_file(MODEL, SRC, slug(f))
            if os.path.exists(_p):
                GEN[f] = floor_gen(np.load(_p).astype(np.float32))
        if not GEN:
            continue
        acc_z, conf_z = SZ.landed_zself(cent, TARGETS, gidx, GEN)
        _nz = len(GEN)
        for i, f in enumerate(TARGETS):
            if f not in GEN:
                continue                     # the fates are scored independently
            P_ = GEN[f]
            a = landed(P_)
            for j in range(len(TARGETS)): conf[i, j] = (a == j).mean()
            fg = np.argsort(cent[f] - rX[pmask & (rct != f)].mean(0))[::-1][:MARKER_K]
            mcorr, _mng, _mnf = SZ.marker_corr_across_ct(cent, TARGETS, fg, GEN)
            mcorr20 = np.corrcoef(P_[:, fg].mean(0), cent[f][fg])[0, 1]
            mcorrpan = np.corrcoef(P_[:, gidx].mean(0), cent[f][gidx])[0, 1]
            closest = TARGETS[int(np.bincount(a, minlength=len(TARGETS)).argmax())]
            rows.append(dict(model=MODEL, src=SRC, forced=f, landed_acc=round(conf[i, i], 3),
                             landed_acc_zself=round(float(acc_z.get(f, np.nan)), 3),
                             n_fates_zself=_nz,
                             ceiling=round(ceil[f], 3), marker_corr=round(float(mcorr), 3),
                             marker_corr_own20=round(float(mcorr20), 3),
                             marker_corr_panel=round(float(mcorrpan), 3),
                             marker_corr_ngene=_mng, marker_corr_nfate=_mnf,
                             plurality_landed=closest))

df = pd.DataFrame(rows)
# FIDELITY_MERGE=1: put a run on a subset of models back into the existing csv. The rows of the scored models are dropped
# first, so a model that now has fewer fates leaves no old rows.
if os.environ.get("FIDELITY_MERGE") == "1" and _only and os.path.exists(_OUT_CSV):
    _prev = pd.read_csv(_OUT_CSV)
    _kept = _prev[~_prev.model.isin(df.model.unique())]
    df = pd.concat([_kept, df], ignore_index=True)
    print(f"  merged: kept {len(_kept)} rows for {_kept.model.nunique()} untouched models, "
          f"replaced {len(_prev) - len(_kept)} rows for {df.model.nunique() - _kept.model.nunique()}")
df.to_csv(_OUT_CSV, index=False)

for MODEL in _MODEL_NAMES:
    d = df[(df.model == MODEL) & (df.src == "epi5.5")]
    if not len(d): continue
    L.append(f"## {MODEL} (epi5.5)  [landed_acc | ceiling | marker_corr | plurality]")
    for _, r in d.iterrows():
        flag = "" if r.landed_acc >= 0.5 * r.ceiling else "  <-- LOW fidelity"
        L.append(f"  force {r.forced:24s}: landed {r.landed_acc:.2f} (ceil {r.ceiling:.2f})  "
                 f"mkcorr {r.marker_corr:.2f}  ->{r.plurality_landed}{flag}")
_fm = "UNCLIPPED" if os.environ.get("DEVO_NO_CLIP_GEN") == "1" else "CLIPPED(0-floor)"
print("\n".join(L)); print(f"\nwrote {_OUT_CSV} ({len(df)} rows)  [{_fm}]")
