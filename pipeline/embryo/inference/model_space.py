"""Conversion of an expression array to the space of the model (helper module of the inference steps; methods/2_00_data_and_software.md).

run_inference.py passes the source cells through to_model_space() before sampling. For the embryo evaluation zarr stores the
function returns its input unchanged; it is kept so that the inference script performs the same check as the original one.
Inputs: an array [..., genes]. Outputs: the array in log1p(counts per 10,000) space.
"""
import numpy as np

NORM_TARGET = 1e4


def to_model_space(X, target=None, where="to_model_space"):
    """Return X in the space the model was trained on, log1p of counts scaled to `target` per cell over the genes present.

    Three cases are distinguished by measurement on the first 512 rows:
      counts               largest value > 30 and non-zero entries mostly integer -> scale to `target`, then log1p
      log scale, other sum median of the row sums of expm1 differs from `target` by more than 2 % -> expm1, scale, log1p
      log scale, same sum  median of the row sums of expm1 within 2 % of `target`  -> X is returned unchanged
    The evaluation zarr stores of the embryo are of the third kind, so for the embryo this function returns its input
    (a conversion would print one line; the inference logs of the embryo models contain no such line).
    Shape [..., G]; numpy array or torch tensor (type and device are kept)."""
    target = NORM_TARGET if target is None else target
    # The type and the device of the input are kept (the inference passes a torch tensor on the GPU).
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
    # Two signals must agree. Magnitude: log1p(x / library * 1e4) is at most 9.2, so a value above 30 is not on the log
    # scale. Integer fraction, measured on the non-zero entries only. If they disagree, the input is neither case and
    # the function stops.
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
    print(f"[model_space] {where}: {note} -> log1p(TP{int(target)})"
          f"{' [torch]' if is_torch else ''}", flush=True)
    return out if is_torch else out.astype(np.float32)
