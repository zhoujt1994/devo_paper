"""Disk cache of the cell types assigned to generated cells (helper module of Tasks 1, 2, 5 and 6; step 3 of methods/2_06_expression_change_scores.md).

The scorer of Tasks 1 and 2 (analyze_comprehensive.py) assigns a cell type to every generated cell of a prediction file. The
transition maps of Tasks 5 and 6 (compute_ct_transition.py) need the same labels for the same cells, so the labels are stored
once and read by both.

Input:  a prediction file and the function that computes its labels.
Output: eval_paths.CT_LABEL_CACHE/<species>__<tag>__<prediction file name>__<size>_<mtime>.npy (labels, original case).

The file name of a cache entry contains the size and the modification time of the prediction file, so that a prediction that
was written again never receives the labels of the earlier file.
"""
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

DIR = str(P.CT_LABEL_CACHE)


def key_for(pred_path, species, tag):
    try:
        st = os.stat(pred_path)
    except OSError:
        return None
    base = os.path.basename(pred_path).replace(".npy", "")
    return os.path.join(DIR, f"{species}__{tag}__{base}__{st.st_size}_{int(st.st_mtime)}.npy")


def get_or_compute(pred_path, species, tag, fn):
    """Assigned labels of one prediction file; `fn` is called only when the cache has no entry.

    Labels are stored in their original case. compute_ct_transition.py converts them to lower case when it reads them.
    """
    k = key_for(pred_path, species, tag)
    got = load(k)
    if got is not None:
        return got
    out = fn()
    save(k, out)
    return out


def save(k, labels):
    if not k:
        return
    try:
        os.makedirs(DIR, exist_ok=True)
        np.save(k, np.asarray(labels, dtype=object), allow_pickle=True)
    except Exception as e:
        print(f"  [ct-label-cache] save failed ({type(e).__name__}), continuing", flush=True)


def load(k):
    # CTMAP_FORCE (any value) makes every read a miss, so that the labels are computed again.
    if k and not os.environ.get("CTMAP_FORCE") and os.path.exists(k):
        try:
            return np.asarray(np.load(k, allow_pickle=True), dtype=str)
        except Exception:
            return None
    return None


def get(pred_path, species, tag):
    """Read only: the assigned labels of this prediction, or None when the cache has no entry.

    Used by the rollout transition map for the labels of the generated source cells, which the scoring of Tasks 1 and 2 has
    already written. This function ignores CTMAP_FORCE, because the caller has no way to compute these labels itself.
    """
    k = key_for(pred_path, species, tag)
    if not k or not os.path.exists(k):
        return None
    try:
        return np.asarray(np.load(k, allow_pickle=True), dtype=str)
    except Exception:
        return None
