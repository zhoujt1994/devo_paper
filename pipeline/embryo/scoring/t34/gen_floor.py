"""Floor of generated expression at zero, shared by the pseudobulk builder of Tasks 3 and 4 (module of step 6 of methods/2_13_temporal_gene_programs.md and step 3 of methods/2_14_celltype_specificity_scores.md).

Generated expression has no lower bound out of the model. `floor_gen` clips the generated values at 0 in log-normalised space,
unless the environment variable DEVO_NO_CLIP_GEN is set, in which case the values are returned unchanged. Every score table
of this part is computed with DEVO_NO_CLIP_GEN=1 (no floor); the launchers export it.

Inputs: an array of generated expression (cells x genes). Outputs: the same array, floored or unchanged.
"""
import os
import numpy as np

_NO_CLIP = bool(os.environ.get('DEVO_NO_CLIP_GEN'))


def floor_gen(X):
    """Floor generated expression at zero expression. No operation when DEVO_NO_CLIP_GEN=1."""
    if _NO_CLIP:
        return X
    A = np.asarray(X, dtype=np.float32)
    return np.clip(A, 0, None)


def describe():
    if _NO_CLIP:
        return 'gen floor: disabled (DEVO_NO_CLIP_GEN=1)'
    return 'gen floor: lognorm space, clip at 0'
