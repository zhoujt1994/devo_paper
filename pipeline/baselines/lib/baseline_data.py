"""Data access shared by the CellFlow and STATE baselines (helper module; used by the data preparation, training
and inference scripts of both methods, methods/2_09_baselines_cellflow.md and methods/2_10_baselines_state.md).

It reads the training zarr of each species (cells of the training frames, optionally deduplicated to unique cells)
and the processed atlas of each stage (1,925 genes, log1p of counts scaled to 10,000 per cell).

Inputs  work/embryo/zarr/devo_<species>_ot_alltime_data.zarr     training zarr with all time points; the frame axis
                                                                 carries the split, and only `train` frames are read
        work/embryo/datasets/<species>_data/...                     processed atlas per stage
        optional: the zarr of the training stages only (BL_OTV4_FIXED_DIR, same cells and stage order; used only for
        the stage list by load_raw_species_frames) and the organoid zarrs (BL_ORGANOID_ZARR_DIR; used by the organoid
        pipeline, not by the embryo benchmark)
"""
import os, re, numpy as np, anndata

from bpaths import ZARR_DIR, ATLAS_DIR, WORK

MOUSE_DIR = str(ATLAS_DIR / "mouse_data")

# (target, source) adjacent pairs — byte-for-byte from eval/stages.py
HELDOUT_PAIRS = [("E5.25","E4.5"),("E6.75","E6.5"),("E7.75","E7.5"),("E8.0","E7.5"),
                 ("E8.25","E8.0"),("E8.5a","E8.25"),("E13.5","E12.5")]
SEEN_PAIRS = [("E4.5","E3.5"),("E5.5","E4.5"),("E6.25","E5.5"),("E6.5","E6.25"),
              ("E7.0","E6.5"),("E7.25","E7.0"),("E7.5","E7.25"),("E8.0","E7.5"),
              ("E9.5","E8.0"),("E10.5","E9.5"),("E11.5","E10.5"),("E12.5","E11.5")]
HELDOUT_STAGES = {"E5.25","E6.75","E7.75","E8.25","E8.5a","E13.5"}


def stage_time(stage):
    """E8.0 -> 8.0, E8.5a -> 8.5, E13.5 -> 13.5, E5.25 -> 5.25."""
    return float(re.match(r"E(\d+\.?\d*)", stage).group(1))


def _densify(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def load_stage(stage, max_cells=None, seed=0):
    """Return (X[n,1925] float32 lognorm, cell_type[n] str, var_names[1925])."""
    a = anndata.read_h5ad(f"{MOUSE_DIR}/seurat_object_{stage}_processed.h5ad", "r").to_memory()
    X = _densify(a.X).astype(np.float32)
    ct = a.obs["cell_type"].astype(str).values
    if max_cells and a.n_obs > max_cells:
        idx = np.random.RandomState(seed).choice(a.n_obs, max_cells, replace=False)
        X, ct = X[idx], ct[idx]
    return X, ct, a.var_names.values


# --- OT-coupled training data, 3 species, all in the shared 1925-gene space ---
# The baselines are trained on the three species together, as Devo is.
# Zarr with the training stages only (same cells; not read by the benchmark models, which use the alltime zarr below).
_OTV4_DIR = os.environ.get("BL_OTV4_FIXED_DIR", str(ZARR_DIR))
OTV4_ZARRS = {s: f"{_OTV4_DIR}/devo_{s}_ot_training_data.zarr" for s in ("mouse", "zebrafish", "human")}
# ALLTIME zarr: same cells but ALL timepoints incl. the held-out ones, so the FRAME axis must
# be filtered by split before anything is read. (The otv4_fixed zarrs above contain only the 13
# training stages, which is why the old row-wise `split[:, 0]` read was harmless there -- it is
# NOT harmless here: split varies along FRAMES (axis 1), so a row-wise read filters nothing.)
_ALLTIME_DIR = str(ZARR_DIR)
ALLTIME_ZARRS = {s: f"{_ALLTIME_DIR}/devo_{s}_ot_alltime_data.zarr" for s in ("mouse", "zebrafish", "human")}
OTV4_ZARR = OTV4_ZARRS["mouse"]   # back-compat
# mouse video frames (13 training stages; held-out stages NOT here). zebra/human read from zarr.
OTV4_FRAMES = ["E3.5","E4.5","E5.5","E6.25","E6.5","E7.0","E7.25","E7.5",
               "E8.0","E9.5","E10.5","E11.5","E12.5"]


def _frame_time(stage_str):
    """Parse a numeric developmental time from a species stage string (species-specific scale):
    'embryonic day 3.5'->3.5, 'hours postfertilization 24'->24, 'carnegie stage 13-14'->13.5."""
    import re
    nums = re.findall(r"[0-9]+\.?[0-9]*", stage_str)
    if not nums: return float("nan")
    return float(nums[0]) if len(nums) == 1 else (float(nums[0]) + float(nums[-1])) / 2


# Fixed random projection for cheap row-identity hashing (unique_cells=). Seeded so every call
# and every process agrees on which rows are duplicates.
_UNIQ_W = np.random.RandomState(12345).standard_normal(4096).astype(np.float64)


def load_otv4_species_frames(species, max_cells=None, split="train", seed=0, alltime=False,
                             chunk_aligned=True, unique_cells=False):
    """Per-species cells in the 1925-gene space, with frame stage/time + species.

    split filters the FRAME axis (timepoints), which is how `split` is stored: shape
    (n_rows, n_frames) with the label constant down a column. Only the selected frames are
    READ from the zarr, so held-out timepoints never touch memory and the I/O is proportional
    to the frames actually used.

    alltime=True uses the 20-frame alltime zarr (13 train + 7 held-out) and, with
    split="train", yields exactly the same 13 stages as the otv4_fixed zarr -- i.e. the same
    timepoints Devo trains on under DEVO_TRAIN_SPLIT_ONLY=1.
    """
    import zarr
    z = zarr.open((ALLTIME_ZARRS if alltime else OTV4_ZARRS)[species], mode="r")
    stages = [s.decode() if isinstance(s, bytes) else s for s in np.asarray(z["stage"][0])]
    fsplit = np.char.decode(np.asarray(z["split"][0, :]).astype("S"), "utf-8")   # per FRAME
    keep = [i for i in range(len(stages)) if (split is None or fsplit[i] == split)]
    n = z["video"].shape[0]
    rows = np.arange(n)
    if max_cells and len(rows) > max_cells:
        # CHUNK-ALIGNED sampling. video is chunked (64, n_frames, n_genes), i.e. 6250 row-chunks of
        # ~9.85 MB each. A scattered draw of 20000 of 400000 rows lands in essentially EVERY chunk,
        # so zarr must read all 6250 (~61 GB) to return 3 GB of cells -- a 20x read amplification.
        # Drawing whole chunks instead reads only the ~313 it needs. The rows are effectively
        # shuffled on disk (per-chunk cell-type composition matches a scattered draw to within a few
        # percent), so this is unbiased; chunk_aligned=False restores the old behaviour exactly.
        rng = np.random.RandomState(seed)
        crow = int(z["video"].chunks[0])
        if chunk_aligned and crow > 1 and max_cells >= crow:
            nch = int(np.ceil(max_cells / crow))
            starts = rng.choice(int(np.ceil(n / crow)), size=min(nch, int(np.ceil(n / crow))),
                                replace=False)
            rows = np.concatenate([np.arange(c * crow, min((c + 1) * crow, n)) for c in np.sort(starts)])
            rows = rows[:max_cells]
        else:
            rows = np.sort(rng.choice(rows, max_cells, replace=False))
    out = []
    for fi in keep:                                   # read ONLY the kept frames
        Xf = np.asarray(z["video"][rows, fi, :], dtype=np.float32)
        ctf = np.char.decode(np.asarray(z["real_cell_type"][rows, fi]).astype("S"), "utf-8")
        if unique_cells:
            # The zarr's rows are OT TRAJECTORIES, not cells: the same real cell recurs in many
            # trajectories, and early stages are tiny embryos, so a frame of 400000 rows can hold
            # as few as 67 distinct cells (mouse frame 1; frame 0 has 90, i.e. 4444x duplication).
            # Sampling rows therefore buys almost no diversity at early stages while inflating the
            # row count. Deduplicating gives every REAL cell equal weight.
            #
            # NOTE this is a distributional change: trajectory frequency reflects OT coupling mass,
            # and dedup replaces that with uniform-over-unique-cells. For STATE that is the right
            # call because STATE never uses our coupling -- RandomMappingStrategy pairs each
            # perturbed cell with a RANDOM control from the same group.
            keyv = Xf @ _UNIQ_W[: Xf.shape[1]]
            _, ui = np.unique(np.round(keyv, 6), return_index=True)
            ui = np.sort(ui)
            Xf, ctf = Xf[ui], ctf[ui]
        out.append(dict(species=species, stage=stages[fi], time=_frame_time(stages[fi]),
                        X=Xf, ct=ctf))
    return out


def species_caps(per_species_cells=26000, alltime=True, split="train", per_unit="frame"):
    """Per-species `max_cells` that equalises TOTAL cells across species.

    load_otv4_species_frames caps ROWS (trajectories), and every kept frame contributes that many
    cells, so a fixed cap makes the pool proportional to each species' FRAME COUNT -- mouse 13,
    zebrafish 10, human 3 under alltime/train. With the historical MAXC=2000 that yields mouse 26000
    (50.0%), zebrafish 20000 (38.5%), human 6000 (11.5%): the baselines were trained on the natural
    frame proportions while Devo balances species to roughly a third each by sampling weight, so a
    Devo-vs-baseline comparison had a training-composition confound baked in.

    This returns cap[sp] = per_species_cells // n_frames[sp], so each species contributes the same
    number of cells. The default 26000 matches what mouse already had, so NO species is downsampled
    relative to the previous runs -- zebrafish and human are sampled UP instead (all species have
    400000 trajectories available, so the caps are always satisfiable).
    """
    import zarr
    caps = {}
    for sp, path in (ALLTIME_ZARRS if alltime else OTV4_ZARRS).items():
        z = zarr.open(path, mode="r")
        fsplit = np.char.decode(np.asarray(z["split"][0, :]).astype("S"), "utf-8")
        nfr = int((fsplit == split).sum()) if split else len(fsplit)
        navail = z["video"].shape[0]
        # per_unit="frame": pool scales with the number of FRAMES (CellFlow reads each frame once).
        # per_unit="transition": it scales with n_frames-1 (the STATE builder emits one record per
        # adjacent PAIR), so dividing by n_frames leaves the species unequal -- mouse 48000 vs human
        # 34664 on a first attempt.
        units = max(nfr - 1, 1) if per_unit == "transition" else max(nfr, 1)
        cap = max(1, per_species_cells // units)
        if cap > navail:
            raise ValueError(f"{sp}: need {cap} trajectories, only {navail} available")
        caps[sp] = cap
    return caps


def load_otv4_transition(source_stage, target_stage, max_cells=None, split="train", seed=0):
    """OT-COUPLED (source_X, target_X) for an adjacent training transition.

    Row i of source_X is OT-coupled to row i of target_X (from our moscot couplings),
    so this is paired data CellFlow can consume directly. Returns dict with source/target
    X [n,1925], target_time, and the coupled cell_types per side.
    """
    import zarr
    z = zarr.open(OTV4_ZARR, mode="r")
    fi, fj = OTV4_FRAMES.index(source_stage), OTV4_FRAMES.index(target_stage)
    n = z["video"].shape[0]
    if split is not None:
        sp = np.char.decode(np.asarray(z["split"][:, fj]).astype("S"), "utf-8")
        rows = np.where(sp == split)[0]
    else:
        rows = np.arange(n)
    if max_cells and len(rows) > max_cells:
        rows = np.random.RandomState(seed).choice(rows, max_cells, replace=False)
    rows = np.sort(rows)
    sX = np.asarray(z["video"][rows, fi, :], dtype=np.float32)
    tX = np.asarray(z["video"][rows, fj, :], dtype=np.float32)
    dec = lambda a: np.char.decode(np.asarray(a).astype("S"), "utf-8")
    return dict(target=target_stage, source=source_stage, target_time=stage_time(target_stage),
                source_X=sX, target_X=tX,
                source_ct=dec(z["real_cell_type"][rows, fi]),
                target_ct=dec(z["real_cell_type"][rows, fj]), coupled=True)


def build_pairs(pairs, max_cells=None):
    """For a list of (target,source), yield dicts with source/target X + meta.

    control = source cells, perturbed = target cells, condition = target time.
    Source and target are UNPAIRED sets (different n) — both models learn a
    set->set map, not per-cell correspondence.
    """
    out = []
    for tgt, src in pairs:
        sX, sct, _ = load_stage(src, max_cells)
        tX, tct, var = load_stage(tgt, max_cells)
        out.append(dict(target=tgt, source=src, target_time=stage_time(tgt),
                        source_time=stage_time(src), source_X=sX, source_ct=sct,
                        target_X=tX, target_ct=tct, var_names=var))
    return out


if __name__ == "__main__":
    d = build_pairs([("E8.0", "E7.5")], max_cells=500)[0]
    print("smoke:", d["source"], "->", d["target"], "t=", d["target_time"],
          "| src", d["source_X"].shape, "tgt", d["target_X"].shape,
          "| genes match:", len(d["var_names"]))


# --- RAW ATLAS frames (all cells, not the OT zarr's ~20000/stage cap) ---------------------------
_RAW_DIR = str(ATLAS_DIR)
_RAW_SUB = {"mouse": "mouse_data", "zebrafish": "zebrafish_data", "human": "human_data"}


def _short_stage(species, s):
    """otv4 zarr stage label -> the short name used in the raw h5ad filenames."""
    import re
    m = re.search(r"([\d.\-]+)$", s)
    tail = m.group(1) if m else s
    if species == "mouse":
        return "E" + tail
    if species == "zebrafish":
        return "hpf" + tail
    return "CS" + tail                       # 'carnegie stage 13-14' -> 'CS13-14'


def load_raw_species_frames(species, split="train"):
    """Same shape as load_otv4_species_frames, but every cell from the RAW per-stage h5ads.

    Why this exists. The otv4 zarr is capped at ~20000 cells per stage, which is invisible until
    you compare it with the atlas: mouse E11.5 holds 19696 of 455124 real cells (4%), E10.5 7%,
    E12.5 7%, E9.5 17%, while every stage up to E8 is complete and zebrafish is complete
    end-to-end. Mouse overall is 136802 of 1189788 -- 11%. A build that reads the zarr therefore
    cannot see most of late mouse development no matter how it samples.

    Legitimate for STATE specifically because STATE never uses our OT coupling: its
    RandomMappingStrategy pairs each perturbed cell with a RANDOM control from the same
    (cell_type, perturbation) group, so the trajectory structure buys it nothing and only
    duplicates rows. Do NOT reuse this for anything that consumes the coupling.

    Stage identity and ORDER come from the otv4 zarr so the frames match what Devo trains on;
    only the cells come from the atlas.
    """
    import anndata
    import zarr as _zarr
    z = _zarr.open(OTV4_ZARRS[species], mode="r")
    stages_long = [s.decode() if isinstance(s, bytes) else s for s in np.asarray(z["stage"][0])]
    fsplit = np.char.decode(np.asarray(z["split"][0, :]).astype("S"), "utf-8")
    keep = [i for i in range(len(stages_long)) if (split is None or fsplit[i] == split)]

    out = []
    if species == "human":
        # one file, split by obs['stage'] ('CS12', 'CS13-14', 'CS15-16')
        a = anndata.read_h5ad(f"{_RAW_DIR}/{_RAW_SUB[species]}/human_embryo_processed.h5ad")
        st = a.obs["stage"].astype(str).values
        for fi in keep:
            want = _short_stage(species, stages_long[fi]).replace("CS", "")
            m = st == ("CS" + want) if ("CS" + want) in set(st) else st == want
            if not m.any():
                raise KeyError(f"human stage {want!r} not in {sorted(set(st))}")
            sub = a[m]
            out.append(dict(species=species, stage=stages_long[fi],
                            time=_frame_time(stages_long[fi]),
                            X=_densify(sub.X).astype(np.float32),
                            ct=sub.obs.get("final_annotation",
                                           sub.obs.get("annotation")).astype(str).values))
        return out

    for fi in keep:
        sh = _short_stage(species, stages_long[fi])
        cands = [sh, f"{sh}.0", f"{sh}a"]              # zarr says 'E7'/'E8', files are E7.0/E8.0
        f = next((c for c in cands
                  if os.path.exists(f"{_RAW_DIR}/{_RAW_SUB[species]}/seurat_object_{c}_processed.h5ad")),
                 None)
        if f is None:
            raise FileNotFoundError(f"{species} stage {sh}: none of {cands} found")
        a = anndata.read_h5ad(f"{_RAW_DIR}/{_RAW_SUB[species]}/seurat_object_{f}_processed.h5ad")
        out.append(dict(species=species, stage=stages_long[fi], time=_frame_time(stages_long[fi]),
                        X=_densify(a.X).astype(np.float32),
                        ct=a.obs["cell_type"].astype(str).values))
    return out


# ---------------------------------------------------------------------------------------------
# ORGANOID. The organoid alltime zarrs have the SAME layout as the species
# alltime zarrs -- video (n, T, 1925), per-frame `stage`/`split`, `real_cell_type`, chunks
# (64, T, 1925) -- so this MIRRORS load_otv4_species_frames rather than generalising it: the
# embryo path is used by every released baseline and is not worth the regression risk.
#
# The `unit` here is the ORGAN, not the species. Time is the organoid culture DAY, and the shared
# developmental coordinate comes from the SAME stage_U table Devo conditions on
# (`human_organoid culture day N`, 74 entries) via baseline_cond.u_of_stage("human", stage) --
# so "aligned u" means the identical coordinate for CellFlow/STATE and for Devo, not a
# separately-fitted one.
_ORGANOID_DIR = os.environ.get("BL_ORGANOID_ZARR_DIR", str(WORK / "organoid" / "zarr"))
ORGANOID_ZARRS = {o: f"{_ORGANOID_DIR}/devo_organoid_{o}_ot_alltime_data.zarr"
                  for o in ("brain", "intestine", "lung", "pancreas")}
ORGANOID_ORGANS = list(ORGANOID_ZARRS)


def organoid_day(stage_str):
    """'organoid culture day 7' -> 7.0"""
    import re
    m = re.findall(r"[0-9]+\.?[0-9]*", str(stage_str))
    return float(m[-1]) if m else float("nan")


def load_organoid_organ_frames(organ, max_cells=None, split="train", seed=0,
                               chunk_aligned=True, unique_cells=False, max_unique=None):
    """Per-ORGAN cells in the 1925-gene space, with frame stage/day + organ.

    Same contract as load_otv4_species_frames: a list of dicts, one per kept frame, with keys
    species (= the organ, so downstream code that groups by 'species' groups by organ), stage,
    time, X, ct.
    """
    import zarr
    z = zarr.open_group(ORGANOID_ZARRS[organ], mode="r")
    stages = [s.decode() if isinstance(s, bytes) else s for s in np.asarray(z["stage"][0])]
    fsplit = np.char.decode(np.asarray(z["split"][0, :]).astype("S"), "utf-8")
    keep = [i for i in range(len(stages)) if (split is None or fsplit[i] == split)]
    n = z["video"].shape[0]
    rows = np.arange(n)
    if max_cells and len(rows) > max_cells:
        rng = np.random.RandomState(seed)
        crow = int(z["video"].chunks[0])
        if chunk_aligned and crow > 1 and max_cells >= crow:
            nch = int(np.ceil(max_cells / crow))
            starts = rng.choice(int(np.ceil(n / crow)),
                                size=min(nch, int(np.ceil(n / crow))), replace=False)
            rows = np.concatenate([np.arange(c * crow, min((c + 1) * crow, n))
                                   for c in np.sort(starts)])
            rows = rows[:max_cells]
        else:
            rows = np.sort(rng.choice(rows, max_cells, replace=False))
    out = []
    for fi in keep:
        Xf = np.asarray(z["video"][rows, fi, :], dtype=np.float32)
        ctf = np.char.decode(np.asarray(z["real_cell_type"][rows, fi]).astype("S"), "utf-8")
        if unique_cells:
            # Same reason as the species loader: rows are OT TRAJECTORIES, so one real cell recurs
            # in many of them and a frame's distinct-cell count is far below its row count.
            keyv = Xf @ _UNIQ_W[: Xf.shape[1]]
            _, ui = np.unique(np.round(keyv, 6), return_index=True)
            ui = np.sort(ui)
            Xf, ctf = Xf[ui], ctf[ui]
        if max_unique and len(Xf) > max_unique:
            # PER-FRAME cap, applied AFTER dedup so it caps REAL CELLS, not trajectories.
            # Needed because pair expansion is quadratic in frames: brain has 42 train frames ->
            # 861 ordered pairs, so every frame is emitted 41 times. Uncapped that is 19.2M rows
            # (148 GB) for brain alone, 160 GB over the 4 organs, which the X_hvg copy then
            # doubles -- measured before launching, not discovered by an OOM.
            sel = np.sort(np.random.RandomState(seed + 977 + fi).choice(len(Xf), max_unique,
                                                                       replace=False))
            Xf, ctf = Xf[sel], ctf[sel]
        out.append(dict(species=organ, stage=stages[fi], time=organoid_day(stages[fi]),
                        X=Xf, ct=ctf))
    return out
