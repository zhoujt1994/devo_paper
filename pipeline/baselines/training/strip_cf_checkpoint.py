"""Remove the training matrix from a CellFlow checkpoint (step 2 of methods/2_09_baselines_cellflow.md; optional, saves disk).

Input   a checkpoint <prefix>_CellFlow.pkl written by the training scripts
Output  the same file without the training cells (--inplace) or <prefix>_CellFlow_stripped.pkl
The checkpoints that the predictions of the paper were made from had been stripped in place with this script.

`CellFlow.save` pickles the whole object graph, so >99% of a checkpoint is the TRAINING cell
matrix -- `_train_data.cell_data`, `_dataloader._data.cell_data`, and the `_adata` / `_dm._adata`
copies, all the same (n_cells x D) array. Measured: gene 2,216,471 x 1925 x 4B = 15.9GB of a
16.4GB file; pca 0.83GB of 1.21GB. The flow-matching network itself is a 2x1024 MLP, ~16MB.

Inference (`cellflow_mouse_zarr_infer.py`) calls `cf.predict(a, ...)` with its OWN AnnData, so
the stored training cells are dead weight at inference time. Everything else -- solver, vector
field, condition encoders and their fitted category maps -- is kept untouched.

Arrays are replaced by zero-ROW arrays of the same dtype and width, not by None, so any code that
inspects `.shape[1]` or `.dtype` still works.

USAGE:  python strip_cf_checkpoint.py <ckpt.pkl> [--inplace]
Compare the predictions of one stripped and one unstripped checkpoint of a space before stripping in place.
"""
import os, sys, pickle
import numpy as np
import cloudpickle   # CellFlow.save uses cloudpickle:
# the balanced sampler is a class defined INSIDE a function (cf_balanced_sampler.py), so stdlib
# pickle cannot resolve it by attribute lookup and dies with PicklingError. Re-save the same way
# it was written, or the stripped file is unloadable.

BIG = 5e7                       # only touch arrays >50MB; leaves weights and encoders alone


def strip(obj, seen=None, dropped=None, depth=0):
    if seen is None: seen, dropped = set(), []
    if depth > 6 or id(obj) in seen:
        return dropped
    seen.add(id(obj))
    items = obj.items() if isinstance(obj, dict) else (vars(obj).items() if hasattr(obj, "__dict__") else [])
    for k, v in list(items):
        if isinstance(v, np.ndarray) and v.nbytes > BIG and v.ndim == 2:
            empty = np.empty((0, v.shape[1]), dtype=v.dtype)
            if isinstance(obj, dict):
                obj[k] = empty
            else:
                try: setattr(obj, k, empty)
                except Exception: continue
            dropped.append((k, v.shape, v.nbytes))
        else:
            strip(v, seen, dropped, depth + 1)
    return dropped


if __name__ == "__main__":
    src = sys.argv[1]
    dst = src if "--inplace" in sys.argv else src.replace(".pkl", "_stripped.pkl")
    before = os.path.getsize(src)
    with open(src, "rb") as f:
        obj = pickle.load(f)
    dropped = strip(obj)
    tmp = dst + ".tmp"
    with open(tmp, "wb") as f:
        cloudpickle.dump(obj, f)
    os.replace(tmp, dst)
    after = os.path.getsize(dst)
    for k, shp, nb in dropped:
        # str(k): AnnData's _layers dict carries a None key, which crashes "{k:22s}"
        # AFTER the stripped file is already written -- a cosmetic crash that still
        # aborted the caller under `set -e`.
        print(f"  dropped {str(k):22s} {str(shp):22s} {nb/1073741824:6.3f} GB")
    print(f"  {before/1073741824:.3f} GB -> {after/1073741824:.3f} GB "
          f"({100*(1-after/before):.1f}% smaller)  {dst}")
