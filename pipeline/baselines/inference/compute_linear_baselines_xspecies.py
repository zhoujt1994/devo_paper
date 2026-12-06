"""Linear sc baseline and whole-stage resample of the zebrafish pairs (step 2 of
methods/2_08_baselines_linear.md). Species-aware variant of compute_linear_baselines_otv4.py, without the
cell-type holdout (the held-out cell types are a mouse vocabulary).

    LINBASE_SPECIES=zebrafish LINBASE_TAG=alltime python pipeline/baselines/inference/compute_linear_baselines_xspecies.py

Cell-level predictions (pred_<name>_<target>_unknown.npy, 2,500 x 1,925):
  B0  copy_source         2,500 cells drawn with replacement from the full atlas of the source stage
                          (no row correspondence with the test zarr). One draw (seed 0).
  B1a traj_linear_all     2,500 trajectories of the training zarr are sampled with replacement, weighted
                          so that their cell-type distribution at the source day mirrors the real source
                          stage. For each trajectory, a per-gene line is fitted over all training days and
                          evaluated at the target day.
  B1b traj_linear_adj     the same sample, per-gene line through the 2 training days adjacent to the
                          target (the day before and the day after; at the boundary, the two days before).
                          This is the row "Linear sc" of the benchmark.

Pseudobulk-level fits (pickles; not read by any table of the paper, kept because the script writes them
unless --skip_pb is given):
  B2a/b per_ct_linear_{all,adj}   per-(cell type, gene) line across the days where the cell type appears.
  B3a/b pop_linear_{all,adj}      whole-population per-gene line.

The pool is 40,000 trajectories drawn without replacement from the zarr (seed 0), restricted to the
frames with split == "train". The x axis is the developmental day read from the stage label.

Options (environment), with the values of the paper as defaults:
  LINBASE_SPECIES     zebrafish (default) | human | mouse.
  LINBASE_ZARR        the training zarr (default: the all-time zarr of the species).
  LINBASE_TAG         tag in the output names (default `alltime`; empty gives pred_<name>_<target>).
Arguments: --pairs_only, --skip_cell, --skip_pb, --seed (default 0).

Inputs  work/embryo/zarr/devo_<species>_ot_alltime_data.zarr
        work/embryo/datasets/<species>_data/seurat_object_<source>_processed.h5ad
Outputs work/baselines/predictions/resample/pred_copy_source_alltime_<target>_unknown.npy
        work/baselines/predictions/linear_sc/pred_traj_linear_{adj,all}_alltime_<target>_unknown.npy
        work/baselines/predictions/linear_sc/pseudobulk_fits/{per_ct,pop}_linear_{all,adj}_alltime_<target>.pkl
"""
import os
import sys
import argparse
import pickle
from collections import defaultdict
import numpy as np
import anndata as ad
import zarr

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import bpaths  # noqa: E402
from stages import SEEN_PAIRS, HELDOUT_PAIRS, STAGE_MAP, get_pairs  # noqa: E402

SPECIES = os.environ.get('LINBASE_SPECIES', 'zebrafish')
ZARR = os.environ.get('LINBASE_ZARR', str(bpaths.alltime_zarr(SPECIES)))
TAG = os.environ.get('LINBASE_TAG', 'alltime')   # empty -> pred_<model>_<stage>
TAGSEG = (TAG + '_') if TAG else ''
H5AD_DIR = str(bpaths.ATLAS_DIR / f'{SPECIES}_data')
OUTDIR_PRED = str(bpaths.pred_dir('linear_sc'))          # traj_linear_*
OUTDIR_B0 = str(bpaths.pred_dir('resample'))             # copy_source_*
OUTDIR_PB = str(bpaths.pred_dir('linear_sc', 'pseudobulk_fits'))

# Training frames (split == "train") of the zarr and their developmental days.
def _label_to_day(lbl):
    if isinstance(lbl, (bytes, np.ndarray)) or hasattr(lbl, '__len__') and not isinstance(lbl, str):
        try: lbl = ''.join(chr(c) for c in lbl if c)
        except Exception: lbl = str(lbl)
    import re as _re
    m = _re.search(r'([0-9]+(?:\.[0-9]+)?)', str(lbl))
    return float(m.group(1)) if m else np.nan
def _read_training_days():
    import zarr as _z
    z = _z.open(ZARR, mode='r')
    stg = z['stage'][0]
    def _s(x): return x.decode() if isinstance(x, bytes) else str(x)
    spl = ([_s(v) for v in z['split'][0]] if 'split' in z else ['train'] * len(stg))
    tidx = [f for f in range(len(stg)) if spl[f] == 'train']       # train-split frames only (excl. held-out)
    days = np.array([_label_to_day(stg[f]) for f in tidx], dtype=np.float64)
    print(f'linear: {len(tidx)} train frames  days={days}', flush=True)
    return tidx, days
TRAIN_IDX, TRAINING_DAYS = _read_training_days()

N_B1 = 2500            # # trajectories for B1 predictions
N_BULK = 40000         # # trajectories sampled for B2/B3 precompute
MIN_CT_CELLS = 5       # CT must have ≥ this many cells at a day to enter PB
MIN_CT_DAYS = 2        # CT must appear at ≥ this many days to fit a line


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def stage_to_day(stage: str) -> float:
    """E8.25->8.25, E8.5a->8.5, hpf24->24, CS13-14->13 (first num, monotonic)."""
    s = stage
    for p in ('hpf', 'CS', 'E'):
        if s.startswith(p): s = s[len(p):]; break
    s = s.split('-')[0]
    while s and s[-1].isalpha(): s = s[:-1]
    return float(s)


def adj_days(target_day: float):
    """Return the 2 training days adjacent to `target_day` (one before, one
    after, excluding target itself). Boundary (no day after): 2-before."""
    before = [d for d in TRAINING_DAYS if d < target_day]
    after = [d for d in TRAINING_DAYS if d > target_day]
    if after and before:
        return (float(before[-1]), float(after[0]))
    if after:
        return (float(after[0]), float(after[1]))
    assert len(before) >= 2, f'no adjacency possible for day {target_day}'
    return (float(before[-2]), float(before[-1]))


def fit_pergene_linear_batch(x, Y):
    """x: (T,). Y: (B, T, G). Returns (m, b), each (B, G)."""
    xm = x.mean()
    xc = x - xm
    sxx = (xc ** 2).sum()
    Ym = Y.mean(axis=1)                                          # (B, G)
    sxy = (xc[None, :, None] * (Y - Ym[:, None, :])).sum(axis=1) # (B, G)
    m = sxy / sxx
    b = Ym - m * xm
    return m, b


def fit_pergene_linear_1d(x, Y):
    """x: (T,). Y: (T, G). Returns (m, b), each (G,)."""
    xm = x.mean()
    xc = x - xm
    sxx = (xc ** 2).sum()
    Ym = Y.mean(axis=0)
    sxy = (xc[:, None] * (Y - Ym[None, :])).sum(axis=0)
    m = sxy / sxx
    b = Ym - m * xm
    return m, b


def predict_linear(m, b, day):
    return m * day + b



_HUMAN_FULL = {}
def _load_species_adata(stage):
    """Per-stage h5ad for mouse/zebrafish; combined-subset for human."""
    if SPECIES == 'human':
        if 'a' not in _HUMAN_FULL:
            _HUMAN_FULL['a'] = ad.read_h5ad(f'{H5AD_DIR}/human_embryo_processed.h5ad','r').to_memory()
        full = _HUMAN_FULL['a']
        sub = full[full.obs['stage'].astype(str) == stage].copy()
        ctcol = 'final_annotation' if 'final_annotation' in sub.obs.columns else ('annotation' if 'annotation' in sub.obs.columns else 'cell_type')
        if ctcol != 'cell_type': sub.obs['cell_type'] = sub.obs[ctcol]
        return sub
    return ad.read_h5ad(f'{H5AD_DIR}/seurat_object_{stage}_processed.h5ad','r').to_memory()

def load_real_source_ct_dist(source: str):
    """Return {ct (lower): fraction} from the real source h5ad."""
    a = _load_species_adata(source)
    cts = a.obs['cell_type'].astype(str).str.lower().values
    total = len(cts)
    u, c = np.unique(cts, return_counts=True)
    return {str(k): float(v) / total for k, v in zip(u, c)}


def load_real_source_cells(source: str):
    """Return (X, ct_lower) for the real source h5ad."""
    a = _load_species_adata(source)
    X = a.X.toarray() if hasattr(a.X, 'toarray') else np.array(a.X)
    X = np.asarray(X, dtype=np.float32)
    ct = a.obs['cell_type'].astype(str).str.lower().values
    return X, ct


def decode_ct(arr_bytes):
    """Vectorized bytes→str→lower for a 2-D zarr CT slab."""
    out = np.empty(arr_bytes.shape, dtype=object)
    flat_in = arr_bytes.reshape(-1)
    flat_out = out.reshape(-1)
    for i, x in enumerate(flat_in):
        flat_out[i] = (x.decode('utf-8') if isinstance(x, bytes) else str(x)).lower()
    return out


def nearest_training_frame_idx(day: float) -> int:
    """Frame index in TRAINING_DAYS whose day is closest to `day`."""
    return int(np.argmin(np.abs(TRAINING_DAYS - day)))


# -----------------------------------------------------------------------------
# Bulk precompute
# -----------------------------------------------------------------------------

def load_bulk_sample(seed=0):
    """Load N_BULK trajectories from the OT zarr. Returns (bulk, bulk_ct)
    with shapes (N, 13, G) and (N, 13) of lowercase strings."""
    z = zarr.open(ZARR, mode='r')
    vid, rct = z['video'], z['real_cell_type']
    N_all = vid.shape[0]
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(N_all, size=min(N_BULK, N_all), replace=False))
    print(f'Loading {len(idx)} trajectories from zarr ...', flush=True)
    bulk = vid.oindex[idx, :, :][:, TRAIN_IDX, :]        # subset to train-split frames (aligned w/ TRAINING_DAYS)
    bulk_ct_raw = rct.oindex[idx, :][:, TRAIN_IDX]
    bulk_ct = decode_ct(bulk_ct_raw)
    print(f'  bulk shape: {bulk.shape} dtype={bulk.dtype}', flush=True)
    return bulk, bulk_ct


def precompute_pop_per_day(bulk):
    """(day → (G,)) whole-population pseudobulks at each training day."""
    return {float(TRAINING_DAYS[i]): bulk[:, i, :].mean(axis=0).astype(np.float32)
            for i in range(len(TRAINING_DAYS))}


def precompute_per_ct_per_day(bulk, bulk_ct):
    """(ct → day → (G,)) per-CT pseudobulks per day. Skips (ct, day) with
    fewer than MIN_CT_CELLS cells so noise-only rows don't enter the linreg."""
    out = defaultdict(dict)
    for i in range(len(TRAINING_DAYS)):
        day = float(TRAINING_DAYS[i])
        frame_ct = bulk_ct[:, i]
        frame_X = bulk[:, i, :]
        u_ct = np.unique(frame_ct)
        for c in u_ct:
            m = frame_ct == c
            n = int(m.sum())
            if n < MIN_CT_CELLS:
                continue
            out[str(c)][day] = frame_X[m].mean(axis=0).astype(np.float32)
    return dict(out)


# -----------------------------------------------------------------------------
# Baseline emitters
# -----------------------------------------------------------------------------

def emit_b0(source, target, n=N_B1, seed=0):
    """Copy-source: sample n cells (with replacement) from real source h5ad."""
    X, _ = load_real_source_cells(source)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(X), size=n)
    pred = X[idx]
    path = f'{OUTDIR_B0}/pred_copy_source_{TAGSEG}{target}_unknown.npy'
    np.save(path, pred.astype(np.float32))
    return path


def sample_trajectories_by_source_ct(bulk_ct, source, source_day, n=N_B1, seed=0):
    """Pick N trajectory indices so their source-day CT distribution matches
    the real source h5ad CT distribution. Falls back to uniform if no overlap."""
    real_dist = load_real_source_ct_dist(source)
    src_frame = nearest_training_frame_idx(source_day)
    ct_at_src = bulk_ct[:, src_frame]
    # Per-trajectory weight from the real-source proportion of its CT.
    w = np.array([real_dist.get(c, 0.0) for c in ct_at_src], dtype=np.float64)
    if w.sum() <= 0:
        # No overlap — use uniform.
        w = np.ones(len(bulk_ct), dtype=np.float64)
    w /= w.sum()
    rng = np.random.default_rng(seed)
    return rng.choice(len(bulk_ct), size=n, replace=True, p=w)


def emit_b1(target, target_day, bulk, bulk_ct, source, source_day, seed=0):
    """B1a (all days) and B1b (2 adjacent)."""
    idx = sample_trajectories_by_source_ct(bulk_ct, source, source_day,
                                           n=N_B1, seed=seed)
    traj = bulk[idx]    # (N_B1, 13, G)

    # B1a: all 13 days
    m, b = fit_pergene_linear_batch(TRAINING_DAYS, traj)
    pred_all = predict_linear(m, b, target_day).astype(np.float32)
    pa = f'{OUTDIR_PRED}/pred_traj_linear_all_{TAGSEG}{target}_unknown.npy'
    np.save(pa, pred_all)

    # B1b: 2 adjacent days
    d1, d2 = adj_days(target_day)
    i1 = int(np.argmin(np.abs(TRAINING_DAYS - d1)))
    i2 = int(np.argmin(np.abs(TRAINING_DAYS - d2)))
    Y2 = traj[:, [i1, i2], :]
    m, b = fit_pergene_linear_batch(np.array([d1, d2], dtype=np.float64), Y2)
    pred_adj = predict_linear(m, b, target_day).astype(np.float32)
    pb = f'{OUTDIR_PRED}/pred_traj_linear_adj_{TAGSEG}{target}_unknown.npy'
    np.save(pb, pred_adj)
    return pa, pb


def emit_b2(target, target_day, per_ct_per_day):
    """B2a/B2b: per-CT pseudobulk linreg. Saves {ct: (G,)} pkl per variant."""
    all_pb_a = {}
    all_pb_b = {}
    for ct, day_map in per_ct_per_day.items():
        days = sorted(day_map.keys())
        if len(days) < MIN_CT_DAYS:
            continue
        Y = np.stack([day_map[d] for d in days], axis=0)  # (T_c, G)
        x_all = np.array(days, dtype=np.float64)
        m_a, b_a = fit_pergene_linear_1d(x_all, Y)
        all_pb_a[ct] = (m_a * target_day + b_a).astype(np.float32)

        # B2b: pick 2 days flanking target_day from THIS CT's available days.
        before = [d for d in days if d < target_day]
        after = [d for d in days if d > target_day]
        if before and after:
            d1, d2 = before[-1], after[0]
        elif after:
            if len(after) < 2:
                continue
            d1, d2 = after[0], after[1]
        else:
            if len(before) < 2:
                continue
            d1, d2 = before[-2], before[-1]
        Y2 = np.stack([day_map[d1], day_map[d2]], axis=0)
        m_b, b_b = fit_pergene_linear_1d(np.array([d1, d2]), Y2)
        all_pb_b[ct] = (m_b * target_day + b_b).astype(np.float32)

    with open(f'{OUTDIR_PB}/per_ct_linear_all_{TAG}_{target}.pkl', 'wb') as f:
        pickle.dump(all_pb_a, f)
    with open(f'{OUTDIR_PB}/per_ct_linear_adj_{TAG}_{target}.pkl', 'wb') as f:
        pickle.dump(all_pb_b, f)


def emit_b3(target, target_day, pop_per_day):
    """B3a/B3b: whole-pop linreg. Saves {'__pop__': (G,)}."""
    days = sorted(pop_per_day.keys())
    Y = np.stack([pop_per_day[d] for d in days], axis=0)
    x_all = np.array(days, dtype=np.float64)
    m_a, b_a = fit_pergene_linear_1d(x_all, Y)
    pop_a = (m_a * target_day + b_a).astype(np.float32)

    d1, d2 = adj_days(target_day)
    Y2 = np.stack([pop_per_day[d1], pop_per_day[d2]], axis=0)
    m_b, b_b = fit_pergene_linear_1d(np.array([d1, d2]), Y2)
    pop_b = (m_b * target_day + b_b).astype(np.float32)

    with open(f'{OUTDIR_PB}/pop_linear_all_{TAG}_{target}.pkl', 'wb') as f:
        pickle.dump({'__pop__': pop_a}, f)
    with open(f'{OUTDIR_PB}/pop_linear_adj_{TAG}_{target}.pkl', 'wb') as f:
        pickle.dump({'__pop__': pop_b}, f)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip_cell', action='store_true',
                    help='Only emit pseudobulk baselines (B2, B3); skip B0, B1.')
    ap.add_argument('--skip_pb', action='store_true',
                    help='Only emit cell-level baselines (B0, B1); skip B2, B3.')
    ap.add_argument('--pairs_only', default='',
                    help='Comma-sep subset of target stages (e.g. E13.5,E8.5a).')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()


    all_pairs = sorted(set(get_pairs("heldout", SPECIES))) if SPECIES!="mouse" else sorted(set(SEEN_PAIRS)|set(HELDOUT_PAIRS))
    if args.pairs_only:
        keep = {s.strip() for s in args.pairs_only.split(',')}
        all_pairs = [(t, s) for (t, s) in all_pairs if t in keep]
    print(f'Pairs: {len(all_pairs)}')

    bulk = bulk_ct = pop_per_day = per_ct_per_day = None
    if not args.skip_cell or not args.skip_pb:
        bulk, bulk_ct = load_bulk_sample(seed=args.seed)
    if not args.skip_pb:
        print('Precomputing whole-pop + per-CT pseudobulks per day ...', flush=True)
        pop_per_day = precompute_pop_per_day(bulk)
        per_ct_per_day = precompute_per_ct_per_day(bulk, bulk_ct)
        print(f'  unique CTs in zarr (≥{MIN_CT_CELLS} cells on ≥1 day): '
              f'{len(per_ct_per_day)}')

    for target, source in all_pairs:
        target_day = stage_to_day(target)
        source_day = stage_to_day(source)
        print(f'=== {target} ({target_day}) <- {source} ({source_day}) ===', flush=True)
        if not args.skip_cell:
            emit_b0(source, target, seed=args.seed)
            emit_b1(target, target_day, bulk, bulk_ct, source, source_day,
                    seed=args.seed)
        if not args.skip_pb:
            emit_b2(target, target_day, per_ct_per_day)
            emit_b3(target, target_day, pop_per_day)

    print('\nDone.')


if __name__ == '__main__':
    main()
