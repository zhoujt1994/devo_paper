#!/usr/bin/env python
"""Registry and loaders of the organoid studies (module; used by most steps of the pages methods/3_01 to 3_05).

What it holds
  ORGANOID_CONFIG     one entry per unit that can be coupled or evaluated: the pooled organs, every single study of the
                      five-fold benchmark (keys brain_*, int_*, lung_*, panc_*), the glioblastoma patients (gbm_*)
  KSWEEP_STUDIES      the single studies with their sampled culture days
  ORGANOID_FOLDS      the five folds of the benchmark (20 held-out studies) and ORGANOID_FOLD_TRAIN_ONLY (4 studies)
  load_organoid_adata / load_stage_matrix / load_coupling_adata   cell loaders with the scale convention below
  to_model_space      converts counts or off-scale log values to the model scale

Scale convention. The model input is log1p(counts / total * 10,000) with the total taken over the 1,925 panel genes (the
normalisation is applied AFTER subsetting to the panel, as in the embryo data). The loaders always start from the integer count
layer of the atlas. The disease atlas has no count layer; there the log values are converted back with expm1 and renormalised
over the panel genes (`norm_mode = "lognorm_repair"`), which is exact because the per-cell constant cancels.
The OT coupling is computed in a different gene space: the 2,000 highly variable genes of the study, chosen from the full
transcriptome (DEVO_ORG_COUPLING_SPACE=hvg, the default; `panel` couples in the 1,925 panel genes).

Inputs (see methods/3_00_data_and_software.md and step 1 of methods/3_01_organoid_atlases_and_trajectories.md)
  DATA/organoid_disease/hnoca/hnoca_cleanedmeta.h5ad                      full HNOCA atlas, 36,842 genes, layer counts_lengthnorm
  WORK/organoid_disease/atlases/hnoca_cleanedmeta_processed.h5ad          panel subset (step 1 of methods/3_01_organoid_atlases_and_trajectories.md) and splits_hnoca_cleanedmeta.npz
  WORK/organoid_disease/atlases/gut_scpoli_integration_<organ>_processed.h5ad   HEOCA per organ (step 1 of methods/3_01_organoid_atlases_and_trajectories.md) and its splits
  WORK/organoid_disease/atlases/disease_atlas_processed.h5ad              disease atlas, panel subset (step 1 of methods/3_01_organoid_atlases_and_trajectories.md)
  gene panel: filtered_genes.npy (1,925 genes; made by the embryo pipeline), path from DEVO_GENE_LIST

The module can be imported in the environment of the CCA step (ALLCools) and of the OT step (moscot).
"""
import os
import sys
import hashlib
from pathlib import Path

import numpy as np
import scanpy as sc

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code"))
from common.paths import DATA, WORK

DD = str(WORK / "organoid_disease" / "atlases")            # processed atlas files and cell splits (step 1 of methods/3_01_organoid_atlases_and_trajectories.md)
GENE_LIST_PATH = os.environ.get("DEVO_GENE_LIST", str(WORK / "embryo" / "datasets" / "filtered_genes.npy"))
KSWEEP_DIR = str(WORK / "organoid_disease" / "ksweep" / "datasets_ksweep_hvg")   # within-study OT builds (HVG coupling)
MAX_CELLS_OT = 20000  # per-stage subsample for the OT solve (and CCA), as in the embryo pipeline

COUNT_LAYER = "counts_lengthnorm"   # integer counts, same sparsity as X
NORM_TARGET = 1e4                   # must equal the embryo target_sum
RAW_COUNT_MODE = True               # the loaders always start from the count layer

# Coupling gene space. The coupling (CCA and OT) uses the HVGs of the study chosen from the full atlas; the model input uses the
# 1,925 panel, normalised after subsetting. Each is normalised over its own gene set.
FULL_H5AD = str(DATA / "organoid_disease" / "hnoca" / "hnoca_cleanedmeta.h5ad")      # 36,842 genes, layers/counts_lengthnorm
COUPLING_SPACE = os.environ.get("DEVO_ORG_COUPLING_SPACE", "hvg").strip()   # hvg | panel
N_HVG = int(os.environ.get("DEVO_ORG_NHVG", "2000"))
_HVG_CACHE = {}



def _assert_counts(X, where):
    """Fail loudly if we are about to lognorm something that is NOT raw counts.

    scanpy only warns ("seems to be already log-transformed"), which is easy to miss in a batch
    log, so this check raises instead."""
    import scipy.sparse as _sp
    v = X.data[:200000] if _sp.issparse(X) else np.asarray(X).ravel()[:200000]
    if len(v) == 0:
        return
    frac_int = float(np.isclose(v, np.round(v)).mean())
    vmax = float(v.max())
    LOG_CEIL = 30.0          # log1p(1e4) ~ 9.2; anything under this could be already-transformed
    if vmax < LOG_CEIL and frac_int < 0.90:
        raise ValueError(
            f"{where}: input looks ALREADY LOG-TRANSFORMED (max={vmax:.3f}, "
            f"{100*frac_int:.1f}% integer). Refusing to normalise it again.")
    if frac_int < 0.90:
        print(f"[organoid_common] {where}: FRACTIONAL counts ({100*frac_int:.1f}% integer, "
              f"max={vmax:.0f}) -- count-scale, length/multimapping-normalised; accepted",
              flush=True)
    else:
        print(f"[organoid_common] {where}: counts verified ({100*frac_int:.1f}% integer, "
              f"max={vmax:.0f})", flush=True)


_GUT_RAW_CACHE = {}


def _gut_raw_adata(config):
    """HEOCA studies: the full-gene matrix for the HVG coupling space.

    The per-organ HEOCA files keep integer counts only for the 3,000 integration genes; `raw` holds
    25,645 genes as LOGNORM, not counts. The HVG path needs a full-transcriptome profile, so this
    returns that study's rows of `raw` with X = expm1(lognorm), i.e. counts up to a per-cell
    constant. normalize_total + log1p downstream cancels that constant exactly. Each study is one
    contiguous row block in these files (asserted below), so it is read as one slice."""
    import anndata as _ad, h5py as _h5, scipy.sparse as _sp
    pub = config["publication"]
    if pub in _GUT_RAW_CACHE:
        return _GUT_RAW_CACHE[pub]
    obs_all = _ad.read_h5ad(config["h5ad"], backed="r").obs
    rows = np.flatnonzero(obs_all["publication"].astype(str).values == pub)
    assert len(rows) and rows.max() - rows.min() + 1 == len(rows), f"{pub}: rows not contiguous"
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    with _h5.File(config["h5ad"], "r") as h:
        rx = h["raw"]["X"]; ip = rx["indptr"][r0:r1 + 1]
        dat = rx["data"][ip[0]:ip[-1]]; ind = rx["indices"][ip[0]:ip[-1]]
        vi = h["raw"]["var"].attrs.get("_index", "_index")
        genes = [g.decode() if isinstance(g, bytes) else str(g) for g in h["raw"]["var"][vi][:]]
    X = _sp.csr_matrix((np.expm1(dat.astype(np.float32)), ind, ip - ip[0]), shape=(r1 - r0, len(genes)))
    a = _ad.AnnData(X=X, obs=obs_all.iloc[r0:r1].copy())
    a.var_names = genes
    print(f"[organoid_common] gut raw for {pub}: {a.n_obs} cells x {a.n_vars} genes (expm1 of raw lognorm)", flush=True)
    _GUT_RAW_CACHE[pub] = a
    return a


def coupling_genes(config, days):
    """HVGs for this study, computed ONCE over all its days so every pair shares one basis.
    A per-pair HVG set would make consecutive couplings live in different spaces."""
    import scanpy as _sc, anndata as _ad
    pub = config.get("publication")
    key = (pub, config.get("group"), tuple(days), N_HVG)
    if key in _HVG_CACHE:
        return _HVG_CACHE[key]
    _gut = config.get("coupling_source") == "gut_raw"
    a = _gut_raw_adata(config) if _gut else _ad.read_h5ad(FULL_H5AD, backed="r")
    obs = a.obs
    day = (obs[config["age_col"]].astype(int).values if config.get("age_col")
           else np.array([_parse_stage_day(x) for x in obs[config["stage_col"]].values]))
    keep = np.isin(day, list(days))
    if pub:
        keep &= (obs["publication"].astype(str).values == pub)
    gm = group_mask(obs, config)
    if gm is not None:
        keep &= gm                          # HVGs are chosen over THIS group's cells only
    split = np.load(config["splits"], allow_pickle=True)[config["split_key"]]
    keep &= obs.index.isin(set(split.tolist()))
    idx = np.where(keep)[0]
    if len(idx) > 30000:                    # HVG rank is stable well below the full set
        idx = np.sort(np.random.default_rng(0).choice(idx, 30000, replace=False))
    if _gut:
        sub = a[idx].copy()                 # X is expm1(lognorm): counts up to a per-cell constant
    else:
        sub = a[idx].to_memory()
        a.file.close()
        sub.X = sub.layers[COUNT_LAYER].copy()
        _assert_counts(sub.X, "coupling_genes")
    _sc.pp.normalize_total(sub, target_sum=NORM_TARGET); _sc.pp.log1p(sub)
    _sc.pp.highly_variable_genes(sub, n_top_genes=N_HVG, flavor="seurat")
    genes = list(sub.var_names[sub.var["highly_variable"].values])
    print(f"[organoid_common] HVG space for {pub}: {len(genes)} of {sub.n_vars} genes "
          f"(from {len(idx)} cells)", flush=True)
    _HVG_CACHE[key] = genes
    return genes


def load_coupling_adata(config, days):
    """Cells for the coupling, in HVG space, lognorm to NORM_TARGET over that space."""
    import scanpy as _sc, anndata as _ad
    if COUPLING_SPACE == "panel":
        return None                          # caller falls back to the 1925 panel
    genes = coupling_genes(config, days)
    _gut = config.get("coupling_source") == "gut_raw"
    a = _gut_raw_adata(config) if _gut else _ad.read_h5ad(FULL_H5AD, backed="r")
    obs = a.obs
    day = (obs[config["age_col"]].astype(int).values if config.get("age_col")
           else np.array([_parse_stage_day(x) for x in obs[config["stage_col"]].values]))
    keep = np.isin(day, list(days))
    pub = config.get("publication")
    if pub:
        keep &= (obs["publication"].astype(str).values == pub)
    gm = group_mask(obs, config)
    if gm is not None:
        keep &= gm
    split = np.load(config["splits"], allow_pickle=True)[config["split_key"]]
    keep &= obs.index.isin(set(split.tolist()))
    idx = np.where(keep)[0]
    if _gut:
        sub = a[idx][:, genes].copy()       # expm1(lognorm); normalize_total below removes the per-cell constant
    else:
        sub = a[idx].to_memory(); a.file.close()
        sub = sub[:, genes].copy()
        sub.X = sub.layers[COUNT_LAYER][:, [sub.var_names.get_loc(g) for g in genes]].copy() \
                if COUNT_LAYER in sub.layers else sub.X
        _assert_counts(sub.X, "load_coupling_adata")
    _sc.pp.normalize_total(sub, target_sum=NORM_TARGET); _sc.pp.log1p(sub)
    sub.obs["stage_day"] = day[idx]
    sub.uns["ct_col"] = config["ct_col"]
    print(f"[organoid_common] coupling adata: {sub.n_obs} cells x {sub.n_vars} HVGs", flush=True)
    return sub

# ---- authoritative 42 brain TRAINING stages (day numbers), from
# hnoca_cleanedmeta_trainset.zarr stage[0] == 05-1 notebook cell 17 uncommented list.
BRAIN_TRAIN_DAYS = [
    7, 9, 10, 12, 16, 20, 21, 23, 28, 30, 31, 35, 36, 38, 40, 45, 53, 55, 56, 61,
    63, 70, 80, 83, 89, 90, 92, 98, 105, 107, 113, 119, 120, 127, 130, 147, 149,
    150, 175, 178, 192, 450,
]


def stage_label(day):
    """The stage string used in the training data."""
    return f"organoid culture day {day}"


# Gut-derived organoids (intestine/lung/pancreas) come from per-tissue processed h5ads
# (gut_scpoli_integration_{organ}_processed.h5ad, 3000 genes -> subset to 1925), CT col
# `real_cell_type`, an existing `stage`="organoid culture day D" column, and per-organ
# splits. Authoritative TRAINING days = the train-zarr stage lists (deliberate subsets;
# the split also contains held-out days + junk stages like nan/long/short, all excluded).
GUT_TRAIN_DAYS = {
    "intestine": [0, 3, 7, 13, 21, 28, 30, 40, 42, 54, 77, 84, 98],
    "lung": [0, 21, 28, 42, 46, 70],
    "pancreas": [0, 10, 13, 16, 20, 21, 25, 27, 31, 180, 360],
}

ORGANOID_CONFIG = {
    "brain": {
        "species_label": "human",
        "h5ad": f"{DD}/hnoca_cleanedmeta_processed.h5ad",
        "splits": f"{DD}/splits_hnoca_cleanedmeta.npz",
        "split_key": "train",
        "age_col": "organoid_age_days",   # int day column
        # annot_level_2, not cell_type. Measured atlas-wide: `cell_type` is
        # "unknown" for 17.0% of cells and for 12 of 27 studies ENTIRELY (256,185 cells,
        # brain_fio among them). annot_level_2 is 0% unknown everywhere, and its 17 labels are
        # EXACTLY the disease atlas's annot_level_2_plus vocabulary, so training and the disease
        # evaluation share one label set with no mapping.
        "ct_col": "annot_level_2",
        # ot_stages == training_stages: chain OT directly between consecutive
        # TRAINING days (held-out timepoints are excluded from training entirely,
        # 42 training days). No cell-type holdout for organoid.
        "ot_days": BRAIN_TRAIN_DAYS,
        "training_days": BRAIN_TRAIN_DAYS,
        "held_out_cts": set(),
        "n_trajectories": 40000,
    },
}
for _organ, _days in GUT_TRAIN_DAYS.items():
    ORGANOID_CONFIG[_organ] = {
        "species_label": "human",
        "h5ad": f"{DD}/gut_scpoli_integration_{_organ}_processed.h5ad",
        "splits": f"{DD}/splits_gut_scpoli_integration_{_organ}.npz",
        "split_key": "train",
        "stage_col": "stage",             # existing "organoid culture day D" strings
        "ct_col": "real_cell_type",
        "count_layer": "counts",          # gut builds: plain UMI counts, not counts_lengthnorm
        "ot_days": _days,
        "training_days": _days,
        "held_out_cts": set(),
        "n_trajectories": 20000,
    }

# Held-out timepoints per organ (in the atlas but NOT in training_days) — the Siyu
# generalization test. Kept in sync with organoid_make_testzarr.HELDOUT_DAYS.
HELDOUT_DAYS = {
    "brain": [11, 15, 18, 26, 27, 32, 34, 46, 47, 60, 100, 101, 108, 109, 166, 168, 180, 190, 300],
    "intestine": [6, 14, 56, 59],
    "lung": [56],
    "pancreas": [14, 23, 28],
}


def alltime_days(organ):
    """Full ordered day chain (training + held-out) for the all-timepoint OT build."""
    return sorted(set(ORGANOID_CONFIG[organ]["training_days"]) | set(HELDOUT_DAYS.get(organ, [])))


def stage_subsample_key(config, day):
    """Key for deterministic_stage_subsample. For a STUDY-scoped organ the cell pool at a
    given day is a subset of the pooled pool, so the key must include the study or two
    organs would draw the same indices out of different-length pools. CCA and OT must call
    this identically or the emitted cells stop matching the coupling.

    The GROUP enters for exactly the same reason: three Paulsen (genotype, line)
    groups share d35 and two share d90, so without it two groups at one day would draw the
    SAME row indices out of different-length pools. An ungrouped config returns the old key
    unchanged -- byte-for-byte -- so every existing build stays reproducible."""
    pub = config.get("publication")
    grp = config.get("group")
    if grp:
        return f"{pub}|{grp}|{day}"
    return f"{pub}|{day}" if pub else day


def group_mask(obs, config):
    """Boolean mask for this config's sub-study group, or None when ungrouped.

    The group is defined by an EXPLICIT list of `group_col` values, never a regex or a prefix
    rule: Paulsen's state_exact strings (`SUV_Mito210_1m28d`, `ARID1B_Mito210_3m`, ...) encode
    genotype, line and age in one field with no consistent separator, and a pattern that looked
    right would silently mis-assign a replicate. Every listed value must be present, so a
    renamed or dropped category fails loudly instead of yielding a smaller group."""
    grp = config.get("group")
    if not grp:
        return None
    col, vals = config["group_col"], list(config["group_values"])
    have = set(obs[col].astype(str).values)
    missing = [v for v in vals if v not in have]
    if missing:
        raise ValueError(f"group {grp!r}: {col} values absent from the data: {missing}")
    return np.isin(obs[col].astype(str).values, vals)


def deterministic_stage_subsample(stage_key, n, max_cells=MAX_CELLS_OT):
    """Per-STAGE deterministic subsample indices (sorted), seeded by the stage key.
    The SAME stage always returns the SAME indices, so a stage's cells are consistent
    across both of its couplings and across the CCA and OT steps -> the trajectory
    writer emits exactly the cells the coupling indexes.
    Returns arange(n) if n<=max_cells."""
    if n <= max_cells:
        return np.arange(n)
    sd = int(hashlib.md5(str(stage_key).encode()).hexdigest()[:8], 16)
    return np.sort(np.random.default_rng(sd).choice(n, max_cells, replace=False))


_ADATA_CACHE = {}


def _parse_stage_day(s):
    """Parse the trailing int day from an 'organoid culture day D' string; -1 if none
    (junk stages like 'organoid culture nan/long/short' -> -1, never in training_days)."""
    try:
        return int(str(s).strip().split()[-1])
    except (ValueError, IndexError):
        return -1


def load_organoid_adata(config):
    """Load the processed organoid h5ad restricted to the split's cells, with an int
    'stage_day' column and config['ct_col'] recorded in .uns. Cached per process.
    X is lognorm expression (subset to the 1925 gene space happens in load_stage_matrix)."""
    key = (config["h5ad"], config["splits"], config.get("split_key"), config.get("publication"))
    if key in _ADATA_CACHE:
        return _ADATA_CACHE[key]
    a = sc.read_h5ad(config["h5ad"])
    # PROVENANCE, stamped HERE -- immediately after the read and before EVERY filter (split,
    # publication, group), so `_src_row` really is the row number in the file on disk. Stamping it
    # even one filter later silently makes it an index into a subset, which is how the first
    # version of this broke: the relabeller looked up label[src_row] in a study-filtered obs of
    # 8,453 rows using an index of 1,403,151.
    #
    # It exists so a built zarr can be mapped back to its source cells forever: changing which
    # column supplies a LABEL then costs a lookup, not an OT rebuild, because the coupling is
    # solved on expression and never reads the label. Positional index rather than obs_names:
    # unique by construction whatever a future file does, 8 bytes, immune to renaming.
    a.obs["_src_row"] = np.arange(a.n_obs, dtype=np.int64)
    # split_key "all"/None -> NO split filter. fig2's scorer (analyze_comprehensive.load_real)
    # reads the whole stage h5ad, so a MIN_CELLS=30 bar there is on the full population; applying
    # the same 30 to a ~10% test split is a ~10x stricter filter and was collapsing n_ct_kept to
    # 0-3. The real pseudobulk and the KNN reference are properties of the DATA, not model inputs,
    # so using every real cell leaks nothing.
    if config.get("split_key") in (None, "all"):
        print(f"[organoid_common] split filter DISABLED (full population): {a.n_obs} cells", flush=True)
    else:
        split = np.load(config["splits"], allow_pickle=True)[config["split_key"]]
        # split entries are obs_names (barcodes); intersect preserving h5ad order.
        keep = a.obs_names.isin(set(split.tolist()))
        a = a[keep].copy()
    # STUDY-scoped organ: restrict to one publication BEFORE any day
    # selection, so every consecutive OT coupling stays inside one lab/protocol.
    pub = config.get("publication")
    if pub:
        n0 = a.n_obs
        a = a[a.obs["publication"].astype(str).values == pub].copy()
        print(f"[organoid_common] study filter {pub!r}: {n0} -> {a.n_obs} cells", flush=True)
        if a.n_obs == 0:
            raise ValueError(f"no cells for publication {pub!r} in {config['h5ad']}")
    gm = group_mask(a.obs, config)
    if gm is not None:
        n0 = a.n_obs
        a = a[gm].copy()
        print(f"[organoid_common] group filter {config['group']!r}: {n0} -> {a.n_obs} cells",
              flush=True)
        if a.n_obs == 0:
            raise ValueError(f"no cells for group {config['group']!r}")
    if config.get("day_map"):
        # Jacob 2019's time axis lives in `condition` (2wk/8wk/24wk) and its `age` is NaN for
        # every cell, so the pipeline cannot see it -- a plumbing gap, not a biological limit.
        # An explicit mapping exposes it. Unmapped values are dropped, not silently coerced:
        # `Tumor` is the parental tumour, a different physical object from a culture timepoint,
        # and must not become a day on the chain.
        col, dm = config["day_col"], config["day_map"]
        v = a.obs[col].astype(str).values
        keep = np.isin(v, list(dm))
        if not keep.all():
            print(f"[organoid_common] day_map on {col!r}: dropping {int((~keep).sum())} cells "
                  f"in {sorted(set(v[~keep]))}", flush=True)
            a = a[keep].copy(); v = v[keep]
        a.obs["stage_day"] = np.array([dm[x] for x in v], dtype=int)
    elif config.get("age_col"):
        # via float: the disease atlas stores `age` as a CATEGORICAL of strings, and Li's are
        # "120.0" while Jabali's are "33" -- astype(int) rejects the former. float-then-int gives
        # the identical answer for clean integer strings, so existing configs are unaffected.
        _age = a.obs[config["age_col"]].astype(str).astype(float)
        assert np.allclose(_age, _age.round()), \
            f"non-integer ages in {config['age_col']}: {sorted(set(_age))[:5]}"
        a.obs["stage_day"] = _age.astype(int).values
    else:
        a.obs["stage_day"] = [_parse_stage_day(s) for s in a.obs[config["stage_col"]].values]
    a.uns["ct_col"] = config["ct_col"]
    # NORMALISATION.
    # HNOCA ships X = log1p(count/total * ~68,653) normalised over the FULL transcriptome, whose
    # max is 10.5 -- so the guard never fired and the atlas scale went straight into training.
    # Measured against the embryo zarrs the model was pretrained on:
    #   embryo   : every cell sums to EXACTLY 10,000 over the 1925 genes (normalised AFTER
    #              gene subsetting)
    #   organoid : median 108,603, range 74k-153k -- 10.9x off AND not constant cell-to-cell,
    #              because full-transcriptome normalisation does not survive gene subsetting
    # We now always start from the integer COUNT layer and normalise ourselves, in the same
    # order the embryo pipeline used.
    if config.get("norm_mode") == "lognorm_repair":
        # The disease atlas ships NO counts -- verified directly: `layers` is empty, there is
        # no /raw, and X is 0% integer with min 0.0878. Raw counts do not exist in any HNOCA
        # deposit for these 11 studies. So X stays as the file's lognorm here and
        # load_stage_matrix applies expm1 -> renormalise on the panel -> log1p, which is exact
        # because the per-cell library constant cancels.
        print(f"[organoid_common] lognorm_repair: no count layer in {os.path.basename(config['h5ad'])}; "
              f"X kept as lognorm, repaired at gene-subset time", flush=True)
    else:
        cands = [config.get("count_layer"), COUNT_LAYER, "counts"]
        layer = next((c for c in cands if c and c in a.layers), None)
        if layer is None:
            raise ValueError("no count layer (tried %s) in %s"
                             % ([c for c in cands if c], config["h5ad"]))
        a.X = a.layers[layer].copy()
        _chk = a.X[:200].toarray() if hasattr(a.X[:200], "toarray") else np.asarray(a.X[:200])
        _int = float(np.mean(np.abs(_chk - np.round(_chk)) < 1e-6))
        if _int < 0.99:
            raise ValueError("layer %s in %s is %.1f%% integer -- not raw counts"
                             % (layer, config["h5ad"], 100 * _int))
        print("[organoid_common] using raw counts from layers/%s (%.0f%% integer)"
              % (layer, 100 * _int), flush=True)
    _ADATA_CACHE[key] = a
    return a


def to_model_space(X, target=None, where="to_model_space"):
    """Put an expression array into the space the MODEL was trained on: log1p(TP10K) over the
    genes present. Accepts raw counts, atlas-scale lognorm, or already-correct lognorm, and is
    IDEMPOTENT -- calling it twice is a no-op.

    Why this exists. The test zarrs hold RAW COUNTS: load_organoid_adata sets X = layers[counts]
    and the normalisation lives in load_stage_matrix, which the test-zarr builders never call.
    Training zarrs are log1p(TP10K) at exactly 1e4. So the model was being conditioned on inputs
    40-1000x off its training scale, and every baseline derived from frame 0 (copy, dtlin) was
    being SCORED in count space against a lognorm reference -- which is why copy came out
    negative on every delta metric. Rather than rebuild 178 zarrs, the conversion belongs at the
    consumer boundary, so a zarr can hold either representation and nothing downstream cares.

    The three cases, distinguished by measurement rather than by a flag:
      counts            max > LOG_CEIL, mostly integer     -> normalise + log1p
      lognorm, off-scale  expm1 row sums far from `target` -> expm1, renormalise, log1p
      lognorm, on-scale   expm1 row sums ~= `target`       -> pass through unchanged

    Shape [..., G]; normalisation is per row over the LAST axis, matching load_stage_matrix
    (normalise AFTER gene subsetting, so each cell sums to `target` over the genes the model
    actually sees)."""
    target = NORM_TARGET if target is None else target
    # Type- and device-preserving: utils.get_test_data returns a CUDA torch tensor
    # (`torch.stack(videos).float().to('cuda')`), while the baselines read numpy straight from
    # zarr. Converting to numpy here would break the sampler and force a needless round trip.
    is_torch = type(X).__module__.startswith("torch")
    if is_torch:
        import torch
        xp, A = torch, X.float()
        expm1, log1p, clip = torch.expm1, torch.log1p, torch.clamp
        nanmax = lambda t: float(torch.nan_to_num(t, nan=0.0).max())
        median = lambda t: float(t.median())
        _round = torch.round
    else:
        A = np.asarray(X, dtype=np.float32)
        expm1, log1p = np.expm1, np.log1p
        clip = lambda t, min=None, max=None: np.clip(t, min, max)
        nanmax = lambda t: float(np.nanmax(t))
        median = lambda t: float(np.median(t))
        _round = np.round
    flat = A.reshape(-1, A.shape[-1])
    if flat.shape[0] == 0:
        return X
    sample = flat[: min(int(flat.shape[0]), 512)]
    mx = nanmax(sample)
    # TWO INDEPENDENT SIGNALS, because either alone has a known failure mode here:
    #
    #   magnitude   log1p(x/lib*T) <= log1p(T) ~ 9.2 for T=1e4 even if one gene takes the whole
    #               library, so a max above 30 cannot be lognorm. Principled, not a heuristic.
    #   integerness measured on NON-ZERO entries only. Over ALL entries it barely separates --
    #               sparse lognorm reads 0.83-0.93 "integer" because zeros are integers, against
    #               0.99-1.00 for counts. Over non-zeros it is 0.000 vs 0.945-1.000.
    #
    # Neither is used alone. A strict integer test would reject Fleck, whose counts_lengthnorm
    # values are legitimately FRACTIONAL (length/multimapping-normalised, 0.945 integer on
    # non-zeros) -- that exact guard has already misfired on that exact study in this project.
    # And magnitude alone would misread a lognorm array normalised to a huge target. They should
    # always agree; if they do not, the input is something neither branch was written for, so
    # fail rather than silently pick one.
    nzs = sample[sample != 0]
    int_nz = float((abs(nzs - _round(nzs)) < 1e-6).sum()) / max(float(nzs.shape[0]), 1.0)
    by_mag, by_int = mx <= 30.0, int_nz < 0.50
    if by_mag != by_int:
        raise ValueError(
            f"{where}: cannot tell counts from lognorm -- max={mx:.3f} says "
            f"{'lognorm' if by_mag else 'counts'} but non-zero integer fraction={int_nz:.3f} says "
            f"{'lognorm' if by_int else 'counts'}. Inspect the array before scoring it.")
    looks_log = by_mag
    if looks_log:
        med = median(expm1(clip(sample, min=0, max=30)).sum(-1))
        if abs(med - target) <= 0.02 * target:
            return X                            # already in model space; idempotent, no copy
        C = expm1(clip(A, min=0, max=30))       # undo the file's log1p, then renormalise
        note = f"lognorm off-scale (median expm1 total {med:.0f})"
    else:
        C = clip(A, min=0)
        note = f"counts (max {mx:.0f})"
    lib = C.sum(-1, keepdims=True)
    lib = clip(lib, min=1e-12)
    out = log1p(C / lib * target)
    print(f"[organoid_common] {where}: {note} -> log1p(TP{int(target)})"
          f"{' [torch]' if is_torch else ''}", flush=True)
    return out if is_torch else out.astype(np.float32)


def stage_cell_indices(adata, day):
    """Row indices (into adata) of all split-cells at this stage day, in h5ad order."""
    return np.where(adata.obs["stage_day"].values == day)[0]


def load_stage_matrix(adata, day, gene_list=None, config=None, already_normed=False,
                      subsample=True, return_src_rows=False):
    """Return (X[1925 lognorm float32], cell_type[str, original casing]) for a stage,
    after the per-stage deterministic subsample. Aligned across CCA and OT steps.

    return_src_rows=True appends the cells' positions in the UNFILTERED h5ad, taken from the
    SAME `rows_sub` that selects X -- one selection, so the two cannot drift."""
    rows = stage_cell_indices(adata, day)
    if subsample:
        sub = deterministic_stage_subsample(
            stage_subsample_key(config, day) if config is not None else day, len(rows))
        rows_sub = rows[sub]
    else:
        rows_sub = rows
    Xa = adata[rows_sub]
    if gene_list is not None:
        # processed h5ad is already the 1925 gene_list, but guard/reorder anyway
        Xa = Xa[:, gene_list]
    X = Xa.X.toarray() if hasattr(Xa.X, "toarray") else np.asarray(Xa.X)
    if config is not None and config.get("norm_mode") == "lognorm_repair" and not already_normed:
        # expm1 undoes the file's log1p; the renormalisation below then puts every cell on
        # NORM_TARGET over the genes the model sees. Same order and same target as the
        # raw-count path -- normalise AFTER subsetting -- so the two are interchangeable.
        X = np.expm1(X)
    elif RAW_COUNT_MODE and not already_normed:
        _assert_counts(X, "load_stage_matrix")
        # ORDER MATTERS. Normalise AFTER subsetting to the model's gene space, so every cell
        # sums to NORM_TARGET over the genes the model actually sees -- which is what the embryo
        # zarrs do (verified: every embryo cell sums to exactly 10,000 over the 1925 genes).
        # Normalising before subsetting is what the atlas files do, and
        # after subsetting its cells summed to 74k-153k instead of a constant.
    if not already_normed and (RAW_COUNT_MODE or
                               (config is not None and config.get("norm_mode") == "lognorm_repair")):
        lib = X.sum(1, keepdims=True)
        lib[lib == 0] = 1.0
        X = np.log1p(X / lib * NORM_TARGET)
    ct = adata.obs[adata.uns["ct_col"]].astype(str).values[rows_sub]
    if return_src_rows:
        if "_src_row" not in adata.obs:
            raise KeyError("_src_row missing: this adata did not come through "
                           "load_organoid_adata, so its provenance cannot be stamped")
        return X.astype(np.float32), ct, adata.obs["_src_row"].values[rows_sub].astype(np.int64)
    return X.astype(np.float32), ct


# ---------------------------------------------------------------------------------------
# STUDY-SCOPED ORGANS.
#
# The pooled brain OT chains consecutive days across whatever publication happens to cover
# each day, and 66% of the 61 brain days are covered by exactly ONE publication. Measured:
# two studies at the SAME day differ by median L1 1.720 in CT composition, while a single
# study's ADJACENT days differ by 0.333 -- a 5.17x batch/biology ratio. So a pooled coupling
# transports mostly lab difference. These entries restrict the whole pipeline (CCA -> OT ->
# test zarr -> rollout) to ONE publication, so every coupling stays inside one lab.
#
# Registering them in ORGANOID_CONFIG rather than adding a --study flag to each script means
# organoid_cca / precompute_ot_organoid / organoid_make_testzarr / organoid_rollout all work
# unchanged with --organ brain_uzq.
#
# Day lists are that study's OWN sampled days, read from the h5ad.
# Uzquiano days 113 and 127 are 100% Quadrato-2017 UNGUIDED while its other 11 days are 100%
# Velasco-2019 guided -- they are KEPT in the chain (rollout is saved for every day) so the
# scoring step can include or exclude them later.
KSWEEP_STUDIES = {
    "brain_uzq": {
        "organ": "brain", "publication": "Uzquiano, 2022",
        "days": [23, 35, 45, 47, 60, 61, 90, 113, 119, 127, 147, 149, 192],
    },
    "brain_bha": {
        "organ": "brain", "publication": "Bhaduri, 2020",
        "days": [21, 35, 56, 70, 105, 168],
    },
    "brain_tre": {
        "organ": "brain", "publication": "Treutlein, 2023",
        "days": [7, 15, 30, 60, 90, 120, 180],
    },
    # PANCREAS. The only non-brain study that clears "5+ days in one
    # publication" with clean data: 52,615 train cells, 6 days spanning 0 -> 360, and 0% of the
    # pancreas atlas is perturbation arms (intestine 9.7%, lung 33.4%). It starts at day 0, so it
    # has better early coverage than any brain study, and pancreas is the organ where the embryo
    # pretrain helped MOST (+0.142/+0.169/+0.280) -- the opposite regime to data-rich brain.
    "panc_aug": {
        "organ": "pancreas", "publication": "Augsornworawat_NatCellBio_2023",
        "days": [0, 14, 21, 28, 180, 360],
    },
}

# ADDITIONAL BRAIN STUDIES. The original registry took only publications with
# >=5 timepoints, which is stricter than an OT build needs -- one coupling needs TWO days. These
# 9 clear ">=2 days with >=500 cells", the same per-day floor the existing entries use, and add
# 499,095 cells (28% of the HNOCA brain atlas), taking per-study OT coverage from 8 studies to 17.
#
# Velasco 2019 is the notable one: 5 days at >=500 cells and 156,220 cells, so it met the ORIGINAL
# >=5-day criterion and was simply never added -- an omission, not an exclusion. None of the nine
# carries a perturbation arm (`treatment` is "unknown" throughout), so none needs the filtering
# that the intestine (9.7%) and lung (33.4%) atlases do.
#
# The point of adding them is the coupling, not the cell count: the pooled brain build couples
# >=82% of its mass ACROSS studies because most days are dominated by one lab, so widening the
# per-study set is what lets a model see more of the atlas WITHOUT learning protocol differences
# as development.
BRAIN_STUDIES_PENDING_OT = {
    "brain_vel": dict(organ="brain", publication="Velasco, 2019",
                      days=[101, 109, 113, 166, 190]),
    "brain_bow": dict(organ="brain", publication="Bowles, 2021",
                      days=[60, 120, 180]),
    "brain_pel": dict(organ="brain", publication="Pellegrini, 2020",
                      days=[27, 46, 53, 55]),
    "brain_tru": dict(organ="brain", publication="Trujillo, 2019",
                      days=[30, 90, 180, 300]),
    "brain_sam": dict(organ="brain", publication="Samarasinghe, 2021",
                      days=[56, 70, 100]),
    "brain_xia": dict(organ="brain", publication="Xiang, 2019", days=[34, 89]),
    "brain_hua": dict(organ="brain", publication="Huang, 2021", days=[20, 40]),
    "brain_and": dict(organ="brain", publication="Andersen, 2020", days=[45, 53]),
    "brain_miu": dict(organ="brain", publication="Miura, 2020", days=[80, 83]),
}
# CELL-TYPE ANNOTATION STATUS in the atlas column `cell_type` (the pipeline uses annot_level_2, see above):
#   ANNOTATED  brain_vel 10 CTs (156,220 cells) | brain_bow 10 (202,090)
#              brain_xia  8 CTs ( 10,568)       | brain_pel  4 ( 25,033)   -> 393,911 cells
#   UNKNOWN    brain_tru | brain_sam | brain_hua | brain_and | brain_miu   -> 105,184 cells
#              every cell carries the single label "unknown" (not NaN -- one real category).
# They are kept for TRAINING: the expression trajectories and the OT couplings are real, the
# couplings are solved on expression rather than labels, and the CT label only reaches the model
# through the `gf` slot, which symdrop already drops for a fraction of trajectories -- so an
# always-unknown study is a case the training distribution already contains. Precedent: brain_fio
# is 100% unannotated and has been in the registry throughout.
# They are USELESS for per-CT EVAL, exactly like brain_fio. organoid_metric_validity.blank_invalid
# detects n_cell_types < 2 FROM THE DATA and NaNs the per-CT metrics, so nothing has to remember
# this list -- but do not report a per-CT number for them.
"""NOT merged into KSWEEP_STUDIES until their per-study OT is built.

Merging early would be a silent change to published results: training_studies() derives the
Delta-t-linear baseline's fit set from KSWEEP_STUDIES, so the baseline would jump from a
7-study fit to a 16-study one with nothing in the output saying so, and organoid_allstudy would
try to read 17 zarrs of which 9 do not exist. Call merge_pending_ot() once the builds land, which
merges only the studies whose zarr is actually present."""


# HEOCA NON-BRAIN STUDIES (organoid five-fold benchmark). One chain per study, restricted by
# SAMPLE so that no consecutive-day coupling crosses a culture-condition arm. Removed: Yu d40 dose
# arms except the standard 100EGF_0NRG1 and both transplants (d56, d84); Holloway vascularised vHIO;
# Capeling ENR arm and the d28 suspension sample (alginate -> suspension); Hein iBTO organoids;
# Augsornworawat transplanted islets (txpscislet1-3); Wiedenmann d20 and d27 (< 500 cells).
# Chemistry changes (10x v2 -> v3: Yu d40, Holloway d59) are KEPT, by decision: the embryo pretrain
# also mixes platforms. Coupled in HVG space from the full-gene `raw` slot (_gut_raw_adata).
# Pending until each zarr exists, exactly like BRAIN_STUDIES_PENDING_OT.
HEOCA_STUDIES_PENDING_OT = {
    "int_yu": dict(organ="intestine", publication="Yu_Cell_2021", days=[7, 14, 28, 30, 40],
                   samples=["H9_HIO_ENR_D7", "H9_HIO_ENR_D14", "H9_HIO_ENR_D28", "H9_HIO_ENR_D30",
                            "H9_HIO_100EGF_0NRG1_D40"]),
    "int_hol": dict(organ="intestine", publication="Holloway_DevCell_2020", days=[0, 3, 7, 14, 59],
                    samples=["HIO_control_0d", "HIO_control_3d", "HIO_control_7d", "HIO_control_14d",
                             "HIO_control_59d"]),
    "int_cap": dict(organ="intestine", publication="Capeling_CellRep_2022", days=[3, 7, 14],
                    samples=["Day3_HIO_alginate", "Day7_HIO_EGF_algenate", "Day14_HIO_EGF_algenate"]),
    "lung_hei": dict(organ="lung", publication="Hein_Dev_2022", days=[0, 21, 42, 70],
                     samples=["Spheroids", "3_week_LPO_Batch1", "3_week_LPO_Batch2", "6_week_LPO_Batch1",
                              "6_week_LPO_Batch2", "10_week_LPO"]),
    "panc_augv": dict(organ="pancreas", publication="Augsornworawat_NatCellBio_2023",
                      days=[0, 14, 21, 28, 180, 360],
                      samples=["GSM5979665_scislet1", "GSM5979667_scislet2", "GSM5979673_week2",
                               "GSM5979675_week3", "GSM5979677_week4", "GSM6571152_month6",
                               "GSM6571154_month12"]),
    "panc_wie": dict(organ="pancreas", publication="Wiedenmann_NatBME_2021", days=[13, 14, 16, 23, 31],
                     samples=["day13", "day14", "day16", "day23", "day31_300cells", "day31_600cells"]),
    "panc_li": dict(organ="pancreas", publication="Li_StemCR_2020", days=[10, 13, 25],
                    samples=["Stage4", "Stage5", "Stage6"]),
}
for _k, _v in HEOCA_STUDIES_PENDING_OT.items():
    _base = ORGANOID_CONFIG[_v["organ"]]
    ORGANOID_CONFIG[_k] = {
        **{kk: _base[kk] for kk in ("species_label", "h5ad", "splits", "split_key", "ct_col", "count_layer", "stage_col")},
        "publication": _v["publication"],
        "group": _k, "group_col": "sample_name", "group_values": list(_v["samples"]),
        "coupling_source": "gut_raw",
        "ot_days": list(_v["days"]), "training_days": list(_v["days"]),
        "held_out_cts": set(), "n_trajectories": 20000,
    }
    HELDOUT_DAYS[_k] = []


# ORGANOID FIVE-FOLD BENCHMARK: ONE model for all organs, split by STUDY (not by lab). Test studies = every study with
# >= 3 days (13 brain + 7 HEOCA). Folds balanced on scored transitions (days - 1): 18 / 18 / 19 / 18 / 19, and every fold holds
# at least one non-brain study. The 2-day brain studies (xia, hua, and, miu) are never held out: training only.
ORGANOID_FOLDS = {
    1: ["brain_pau", "brain_sam", "int_cap", "panc_li"],
    2: ["brain_uzq", "brain_bow", "int_yu"],
    3: ["brain_fle", "brain_bha", "lung_hei", "panc_wie"],
    4: ["brain_tre", "brain_vel", "brain_kan", "int_hol"],
    5: ["brain_he", "brain_fio", "brain_pel", "brain_tru", "panc_augv"],
}
ORGANOID_FOLD_TRAIN_ONLY = ["brain_xia", "brain_hua", "brain_and", "brain_miu"]


def merge_pending_ot(ks_dir=None, verbose=True):
    """Merge the pending studies whose per-study OT zarr EXISTS. Returns the merged keys.

    Gated on the artifact, not on intent: a study whose build failed or is still running stays
    out, so a half-finished fan-out cannot quietly widen a baseline's fit set.
    """
    import os as _os
    ks_dir = ks_dir or _os.environ.get("DEVO_KSWEEP_DIR", KSWEEP_DIR)
    merged = []
    for k, v in {**BRAIN_STUDIES_PENDING_OT, **HEOCA_STUDIES_PENDING_OT}.items():
        z = f"{ks_dir}/devo_organoid_{k}_ot_alltime_data.zarr"
        if _os.path.exists(z):
            KSWEEP_STUDIES[k] = v
            merged.append(k)
    if verbose:
        print(f"[organoid_common] merge_pending_ot: {len(merged)} of "
              f"{len(BRAIN_STUDIES_PENDING_OT) + len(HEOCA_STUDIES_PENDING_OT)} pending studies have OT and were merged: "
              f"{merged}", flush=True)
    return merged


# The five remaining brain studies with >=5 timepoints, needed for
# leave-one-STUDY-out. Days filtered to >=500 cells so every consecutive pair can be OT-coupled
# (Fleck's d16 has too few and is dropped).
KSWEEP_STUDIES.update({
    "brain_pau": dict(organ="brain", publication="Paulsen, 2022",
                      days=[28, 32, 35, 36, 38, 90, 92, 98, 105, 107, 108, 178, 190]),
    "brain_fle": dict(organ="brain", publication="Fleck, 2022",
                      days=[9, 11, 12, 18, 21, 26, 31, 61]),
    "brain_fio": dict(organ="brain", publication="Fiorenzano, 2021",
                      days=[15, 30, 60, 90, 120]),
    "brain_he":  dict(organ="brain", publication="He, 2022",
                      days=[15, 32, 46, 60, 63]),
    "brain_kan": dict(organ="brain", publication="Kanton, 2019",
                      days=[10, 15, 30, 60, 120]),
})

# ORGANOID_CONFIG entries are built for KSWEEP_STUDIES *and* the pending ones: the CCA/OT
# builders resolve a study through ORGANOID_CONFIG, so a pending study needs a config to be
# buildable at all -- while staying out of KSWEEP_STUDIES, which is what training_studies()
# reads for the Delta-t-linear fit set. Keeping the two separate is the whole point: a study
# becomes trainable/fittable only via merge_pending_ot(), once its zarr exists.
for _k, _v in {**KSWEEP_STUDIES, **BRAIN_STUDIES_PENDING_OT}.items():
    _base = ORGANOID_CONFIG[_v["organ"]]
    ORGANOID_CONFIG[_k] = {
        **{kk: _base[kk] for kk in
           ("species_label", "h5ad", "splits", "split_key", "ct_col")},
        **{kk: _base[kk] for kk in ("count_layer",) if kk in _base},
        # brain keys on an int age column; the gut organs parse the day out of `stage`
        **({"age_col": _base["age_col"]} if "age_col" in _base
           else {"stage_col": _base["stage_col"]}),
        "publication": _v["publication"],
        "ot_days": list(_v["days"]),
        "training_days": list(_v["days"]),
        "held_out_cts": set(),
        "n_trajectories": 20000,
    }
    # No held-out DAYS: days are withheld at TRAINING time via
    # DEVO_EXCLUDE_STAGES, not by marking the zarr, so one OT build serves every k.
    HELDOUT_DAYS[_k] = []


# =======================================================================================
# PAULSEN GENOTYPE x LINE groups (not used by the figures of the paper; kept because other entries are built the same way).
#
# WHY THESE ARE SEPARATE STUDIES. `brain_pau` is ONE 13-frame chain over every Paulsen day,
# and read back from the built zarr, 0 of its 12 consecutive transitions stay inside a single
# (genotype, line): d28 SUV/Mito210 -> d32 control/GM08330 -> d35 ARID1B -> d36 SUV/GM23338 ...
# A culture does not change genotype or donor line as it ages, so every trajectory that build
# supplies is an alignment between different knockouts on different donors. Chains must
# therefore be scoped to one (genotype, line), which is what `group` does.
#
# WHY ONLY FOUR. Grouping Paulsen by (genotype, line) gives ten groups; six sit at a single
# day and cannot be coupled at all. These are the four with >=2 days, read from the obs table:
#
#   genotype/line          days                cells per day
#   SUV420H1 / Mito 210    28, 35, 90, 92      23,047 / 12,619 / 7,998 / 19,584
#   ARID1B   / Mito 210    35, 90              36,739 / 14,480
#   unedited / GM08330     32, 98              17,265 / 23,143
#   CHD8     / HUES 66     107, 190            17,658 / 18,336
#
# ARID1B and SUV420H1 are both on Mito 210 at BOTH d35 and d90 -- the same line, the same two
# days, two different knockouts. That is the only clean genotype contrast in either atlas.
# CONFOUND TO CARRY: no line-matched wild type exists (unedited Mito 210 appears only at d178),
# so this is knockout-vs-knockout and must never be written as "predicts the disease effect".
#
# `group_values` lists state_exact strings EXPLICITLY rather than matching a prefix: that field
# packs genotype, line and age with no consistent separator (`SUV_Mito210_1m28d`,
# `ARID1B_Mito210_3m`, `CHD8_HUES66_6m`), and a pattern that looked right would silently
# mis-assign a replicate. group_mask() asserts every listed value is present.
#
# `drug_label` is the perturbation token written to the zarr's `drug` slot -- the ESM-2 route
# (ESM2_embeddings_drug_geneko.tsv, keyed `human_drug_<GENE>`), mirroring how `tahoe` swaps that
# slot to MoLFormer at its own dimension. SUV420H1 is UniProt Q4FZB7 = KMT5B, which is also the
# symbol Li 2023 uses, so the two substrates share the token. The unedited control keeps `none`
# (the zero vector), which is what every healthy organoid and embryo cell already carries.
# =======================================================================================
# JACOB 2019 (HNOCA disease extension): patient-derived glioblastoma organoids.
#
# Unit = PATIENT, because each tumour is its own genome; `batch_in_data` is exactly the
# patient id (8036 / 8165C / 8165PV / 8167). Two culture timepoints each, and the grid is not
# shared -- 8036 is 2wk/8wk, the other three are 2wk/24wk -- so each patient is its own chain
# and nothing is pooled across them.
#
# `Tumor` is EXCLUDED. It is the parental tumour tissue, not a culture timepoint: the
# tumour -> 2wk step is dissociation and culture establishment, a different physical process
# from culture ageing and the only thing in the chain the model was never trained on any
# analogue of. day_map drops it by omission and says so in the log.
#
# ZERO-SHOT BY CONSTRUCTION: Jacob is in the disease atlas, not HNOCA, so no organoid model
# has ever seen it. No token, no finetune -- the question is whether a model trained on
# healthy organoid development predicts a tumour-organoid trajectory at all.
#
# DEPTH CAVEAT, to state with any result: Jacob averages 104 detected genes per cell on the
# 1,925 panel against ~250 for healthy tissue and 274 for the embryo pretrain reference. It is
# the shallowest study in the atlas bar Wang. Report detected-gene depth beside every number;
# a depth difference of this size can produce an apparent biological result.
JACOB_DAY_MAP = {"2wk": 14, "8wk": 56, "24wk": 168}     # Tumor deliberately absent
JACOB_PATIENTS = {
    "gbm_8036":   dict(patient="8036",   days=[14, 56]),
    "gbm_8165C":  dict(patient="8165C",  days=[14, 168]),
    "gbm_8165PV": dict(patient="8165PV", days=[14, 168]),
    "gbm_8167":   dict(patient="8167",   days=[14, 168]),
}
for _k, _v in JACOB_PATIENTS.items():
    ORGANOID_CONFIG[_k] = {
        "species_label": "human",
        "h5ad": f"{DD}/disease_atlas_processed.h5ad",
        "splits": f"{DD}/splits_disease_atlas.npz",
        # Full population, not the train split: nothing was trained on this atlas, so there is
        # no leakage to avoid, and the pseudobulk/KNN references are properties of the DATA.
        "split_key": None,
        "ct_col": "annot_level_2_plus",
        "day_col": "condition",
        "day_map": JACOB_DAY_MAP,
        "norm_mode": "lognorm_repair",          # no counts exist anywhere in this file
        "publication": "Jacob, 2019",
        "group": f"patient_{_v['patient']}",
        "group_col": "batch_in_data",
        "group_values": [_v["patient"]],
        "ot_days": list(_v["days"]),
        "training_days": list(_v["days"]),
        "held_out_cts": set(),
        "n_trajectories": 20000,
    }
    HELDOUT_DAYS[_k] = []


# =======================================================================================
# SINGLE-TIMEPOINT DISEASE UNITS (not used by the figures of the paper). Each disease is observed at exactly ONE day, so there is
# no later timepoint to score against: the design starts FROM that day and predicts the
# unmeasured ones, judged against prior knowledge. Every unit is registered TWICE -- the disease
# arm and its own control arm -- so the two trajectories can be compared day by day.
#
# Units are declared by `condition`, not by the atlas `disease` column, which pools distinct
# conditions: Morelli's "myotonic_dystrophy" also contained MECP2/Rett (41% of its cells) and
# Papes' "pitt_hopkins" also contained a treated rescue arm (33%). See disease_similarity.py.
#
# EXCLUDED, and why: Wang 2020 (microcephaly) records `age` as PASSAGE number (P12-P14), not
# days, and Notaras 2022 has no age at all -- neither can be placed on the day axis without
# information the atlas does not carry. Jacob is D1's substrate, not D2's (it has 2 timepoints).
D2_ASKABLE_DAYS = [0, 3, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 21, 23, 25, 26, 27, 28, 30,
                   31, 32, 34, 35, 36, 38, 40, 42, 45, 46, 47, 53, 54, 55, 56, 58, 59, 60, 61, 63,
                   70, 77, 80, 83, 84, 89, 90, 92, 98, 100, 101, 105, 107, 108, 109, 113, 119, 120,
                   127, 130, 147, 149, 150, 166, 168, 175, 178, 180, 190, 192, 300, 360, 450]
"""The organoid days carrying a U value in stage_U_label_v2.tsv -- the only days the model can be
asked about. U is monotone in day over this set (0.00-0.97)."""

D2_UNITS = {
    # key: (publication, observed day, case conditions, control conditions, disease name)
    # The last field is DOCUMENTATION ONLY -- it names the biology for the write-up. It is not a
    # model input: see the note in register_d2 on why no disease token is conditioned on.
    # Li: the ASD arm is every knockout pooled. The per-genotype units are registered separately
    # below (D2_LI_GENOTYPES) -- pooling first gives the design one well-powered unit to validate
    # on before fanning out to 30 thinly-sampled ones.
    "li_asd":      ("Li, 2023",       120, "ALL_KO",                      ["Control2"],
                    "Autism spectrum disorder"),
    "als_szeb":    ("Szebenyi, 2021", 150, ["ALS/FTD"],                   ["control"],
                    "Amyotrophic Lateral Sclerosis"),
    "dm_morelli":  ("Morelli, 2022",  180, ["DM600", "DM1200"],           ["Control"],
                    "Myotonic dystrophy"),
    "rett_morelli":("Morelli, 2022",  180, ["MECP2_MECP2"],               ["MECP2_WT"],
                    "Rett syndrome"),
    "fxs_kang":    ("Kang, 2021",      56, ["FXS"],                       ["CTRL"],
                    "Fragile-X syndrome"),
    "pths_pallial":("Papes, 2022",     56, ["pallial_patient"],           ["pallial_parent"],
                    "Pitt-hopkins syndrome"),
    "pths_gaba":   ("Papes, 2022",     56, ["GABAergic-enriched_patient"],
                    ["GABAergic-enriched_parent"], "Pitt-hopkins syndrome"),
    "het_jabali":  ("Jabali, 2022",    34, ["EML1"],                      ["Control"],
                    "Neuronal heterotopia"),   # observed d33 -> nearest askable day 34
    "het_klaus":   ("Klaus, 2019",     55, ["Dchs1", "Fat4"],             ["Control"],
                    "Neuronal heterotopia"),
    "ad_vanova":   ("Vanova, 2023",    84, ["AD"],                        ["NDC"],
                    "Alzheimer\u2019s diseases"),  # observed d85 -> nearest askable day 84
}
# Observed days that had to be SNAPPED to an askable neighbour, recorded so the approximation is
# visible in the registry rather than buried: {unit: (true observed day, day used)}.
D2_SNAPPED = {"het_jabali": (33, 34), "ad_vanova": (85, 84)}

# The Li knockouts taken forward individually, chosen by li_screen.py on effect size against an
# n-MATCHED null (counts span 157-9,064, and both the delta norm and the CT total-variation
# distance grow as n falls from sampling alone). 22 of 36 clear both nulls at z>3 with split-half
# reliability >0.5; these 7 are the set D2 runs, and the last two are controls ON PURPOSE:
#   KMT2A  expression moves hard (z=28.8) while composition does not (z=-0.1) -> separates
#          "the extrapolation follows expression" from "it follows composition"
#   ASH1L  clears neither null -> its trajectory should be indistinguishable from control; if it
#          is not, the design is broken rather than interesting
D2_LI_GENOTYPES = {
    "KMT2C":  dict(ct_z=30.5, role="positive"),
    "KAT2B":  dict(ct_z=17.5, role="positive"),
    "CIC":    dict(ct_z=14.1, role="positive"),
    "PHF3":   dict(ct_z=13.9, role="positive"),
    "ARID1B": dict(ct_z=9.6,  role="positive; also a Paulsen genotype"),
    "KMT2A":  dict(ct_z=-0.1, role="dissociation control (expr yes, CT no)"),
    "ASH1L":  dict(ct_z=-0.6, role="null control"),
}


def d2_day_grid(day, n_fwd=8):
    """The askable days AFTER `day`, as one ordered chain beginning at `day` itself.

    FORWARD ONLY, and this is a hard limit of the model rather than a choice. The rollout is
    autoregressive in u, u is monotone increasing in day, and every training pair ran forward in
    time; frame 0 of the chain is the real source and each later frame is generated from the one
    before. A chain containing earlier days would put the observed day in the MIDDLE, leaving the
    earlier frames with no source to be generated from -- build_rollout_zarr raises on exactly
    that ("no test cells at the rollout START day"), which is how this was caught.

    So backward extrapolation -- "what did this disease look like at an earlier stage" -- is NOT
    available from this model, even though it is the direction where prior knowledge is often
    strongest (progenitor-stage phenotypes). It would need a model trained on reversed pairs, or
    a source at the early day, which single-timepoint studies by definition lack. State this as a
    limitation of D2 rather than quietly reporting only the forward half.
    """
    if day not in D2_ASKABLE_DAYS:
        raise ValueError(f"day {day} is not askable; nearest are "
                         f"{sorted(D2_ASKABLE_DAYS, key=lambda x: abs(x - day))[:3]}")
    return [day] + [d for d in D2_ASKABLE_DAYS if d > day][:n_fwd]


def d2_day_grid_back(day, n_back=8):
    """The askable days BEFORE `day`, as a DECREASING chain beginning at `day` itself.

    Backward extrapolation. The model never saw a backward pair -- training draws j > i strictly
    (train_utils.py:1318) -- so every Delta-u here is negative and out of distribution. That makes
    it a question to measure, not a reason to skip: nothing in the sampler or the builder forbids
    it, and "the model produces nothing sensible running backwards" is itself a result worth
    having. Report it as extrapolation outside the training support, always.
    """
    if day not in D2_ASKABLE_DAYS:
        raise ValueError(f"day {day} is not askable")
    return [day] + [d for d in reversed(D2_ASKABLE_DAYS) if d < day][:n_back]


def register_d2():
    """Register the D2 units into ORGANOID_CONFIG. Call explicitly; idempotent.

    NOT called at import: it opens the disease atlas to resolve Li's knockout list, and
    organoid_common is imported by every brain-study script, none of which needs these units.
    Registering at import would put a file read and a hard dependency on the disease h5ad into
    the path of pipelines that have nothing to do with D2.
    """
    global _D2_REGISTERED
    if _D2_REGISTERED:
        return sorted(k for k in ORGANOID_CONFIG if k.startswith("d2_"))
    _D2_REGISTERED = True
    return _do_register_d2()


def _do_register_d2():
    base = ORGANOID_CONFIG["brain"]
    dis_h5ad = ORGANOID_CONFIG["gbm_8036"]["h5ad"]
    dis_splits = ORGANOID_CONFIG["gbm_8036"]["splits"]
    import anndata as _ad
    _obs = _ad.read_h5ad(dis_h5ad, backed="r").obs
    for key, (pub, day, case_c, ctrl_c, token) in D2_UNITS.items():
        chain = d2_day_grid(day)
        if case_c == "ALL_KO":      # every non-control condition of that publication
            g = _obs[_obs["publication"].astype(str).values == pub]
            case_c = sorted(set(g["condition"].astype(str)[
                g["disease"].astype(str).values != "control"]))
        for arm, conds in (("dis", case_c), ("ctl", ctrl_c)):
            name = f"d2_{key}_{arm}"
            ORGANOID_CONFIG[name] = {
                "species_label": "human",
                "h5ad": dis_h5ad, "splits": dis_splits, "split_key": None,
                "ct_col": "annot_level_2_plus",
                # A snapped unit relabels its real cells onto the askable day; without this the
                # chain's own start day would contain zero cells. day_map wins over age_col.
                **({"day_col": "age",
                    "day_map": {str(D2_SNAPPED[key][0]): D2_SNAPPED[key][1]}}
                   if key in D2_SNAPPED else {"age_col": "age"}),
                "norm_mode": "lognorm_repair",
                "publication": pub,
                "group": f"{key}_{arm}",
                "group_col": "condition",
                "group_values": conds,          # None -> group_mask returns None (no filter)
                # NO disease token. build_rollout_zarr hardcodes disease="healthy", drug="none",
                # growth_factor="unknown" on every frame of every arm (organoid_make_testzarr:282),
                # and that is correct here: no organoid model was trained with a disease token, so
                # conditioning on one would be asking for an untrained input. The ONLY conditioning
                # that varies along the chain is the day (stage -> U), which IS trained, on embryo
                # and organoid data. The disease therefore enters solely through the SOURCE CELLS.
                # An earlier version stored a `disease_label` here; it was never read by anything.
                "ot_days": [day], "training_days": [day],
                "held_out_cts": set(), "n_trajectories": 20000,
            }
            HELDOUT_DAYS[name] = [d for d in chain if d != day]

    # per-genotype Li units: same shape, one condition each, sharing Li's Control2 arm
    li_chain = d2_day_grid(120)
    for gene in D2_LI_GENOTYPES:
        name = f"d2_li_{gene}_dis"
        ORGANOID_CONFIG[name] = {
            "species_label": "human",
            "h5ad": dis_h5ad, "splits": dis_splits, "split_key": None,
            "ct_col": "annot_level_2_plus", "age_col": "age",
            "norm_mode": "lognorm_repair", "publication": "Li, 2023",
            "group": f"li_{gene}", "group_col": "condition", "group_values": [gene],
            "ot_days": [120], "training_days": [120],
            "held_out_cts": set(), "n_trajectories": 20000,
        }
        HELDOUT_DAYS[name] = [d for d in li_chain if d != 120]
    return sorted(k for k in ORGANOID_CONFIG if k.startswith("d2_"))


_D2_REGISTERED = False


def study_days(study):
    """The ordered day list for a study, for the two registries that hold one.

    KSWEEP_STUDIES carries `days` for the 8 brain HNOCA studies the models train on. The
    zero-shot disease-atlas studies (the Jacob GBM patients) are not in it -- they are registered
    only in ORGANOID_CONFIG, where the same list is `ot_days`. Callers that hardcoded
    KSWEEP_STUDIES[study]["days"] raised KeyError on those, which is why this accessor exists:
    one definition, so the scorer and the baselines cannot disagree about what a study's days are.
    """
    if study in KSWEEP_STUDIES:
        return list(KSWEEP_STUDIES[study]["days"])
    cfg = ORGANOID_CONFIG.get(study)
    if cfg and cfg.get("ot_days"):
        return list(cfg["ot_days"])
    raise KeyError(f"no day list for study {study!r} in KSWEEP_STUDIES or ORGANOID_CONFIG")


PAULSEN_GENO = {
    "pau_suv_m210": dict(
        days=[28, 35, 90, 92], group="SUV420H1_Mito210", drug_label="KMT5B",
        group_values=["SUV_Mito210_1m28d", "SUV_Mito210_1m35d",
                      "SUV_Mito210_3mr2", "SUV_Mito210_3mr1"]),   # 3mr2=d90, 3mr1=d92
    "pau_arid_m210": dict(
        days=[35, 90], group="ARID1B_Mito210", drug_label="ARID1B",
        group_values=["ARID1B_Mito210_1mr1", "ARID1B_Mito210_1mr2", "ARID1B_Mito210_3m"]),
    "pau_ctrl_gm": dict(
        days=[32, 98], group="unedited_GM08330", drug_label="none",
        group_values=["GM_1mon", "GM_3mon"]),
    "pau_chd8_h66": dict(
        days=[107, 190], group="CHD8_HUES66", drug_label="CHD8",
        group_values=["CHD8_HUES66_3mr2", "CHD8_HUES66_6m"]),
}

for _k, _v in PAULSEN_GENO.items():
    _base = ORGANOID_CONFIG["brain"]
    ORGANOID_CONFIG[_k] = {
        **{kk: _base[kk] for kk in
           ("species_label", "h5ad", "splits", "split_key", "ct_col", "age_col")},
        **{kk: _base[kk] for kk in ("count_layer",) if kk in _base},
        "publication": "Paulsen, 2022",
        "group": _v["group"],
        "group_col": "state_exact",
        "group_values": _v["group_values"],
        "drug_label": _v["drug_label"],
        "ot_days": list(_v["days"]),
        "training_days": list(_v["days"]),
        "held_out_cts": set(),
        "n_trajectories": 20000,
    }
    HELDOUT_DAYS[_k] = []



def pool_source(videos, where="pool_source"):
    """Source pooling over K nearest cells. It is not used by any model of the paper (DEVO_SRC_POOL_K is never set), so this
    function returns its input; it is kept because the inference scripts call it."""
    k = int(os.environ.get("DEVO_SRC_POOL_K", "0") or 0)
    if k > 1:
        raise NotImplementedError("source pooling (DEVO_SRC_POOL_K) is not part of the released pipeline")
    return videos
