#!/usr/bin/env python
"""Time conditioning shared by the CellFlow and STATE baselines (helper module; one implementation, imported by the
training, data preparation and inference scripts of both methods, methods/2_09_baselines_cellflow.md and methods/2_10_baselines_state.md).

Input   configs/stage_U_label_v2_alltime.tsv  (developmental coordinate U of every stage; override with DEVO_STAGE_U_PATH)
Env     BASE_SHARED_U=1   use the cross-species coordinate U (the benchmark models of the paper use this)
        BASE_SRC_COND=1   also return source_time and delta_time (not used by the benchmark models of the paper)

Two options, both introduced so that the baselines receive the same information as Devo:

1. SHARED developmental coordinate. The original builds normalised time per species,
   u = (t - t_min)/(t_max - t_min) over that species' own range, which maps every species' last
   stage to 1.0 and encodes only relative progress. The model is conditioned on the CROSS-SPECIES
   coordinate U from stage_U_label_v2_alltime.tsv, where the three species occupy different
   sub-ranges of one axis (mouse 0.05-0.70, zebrafish 0.05-0.50, human 0.00-1.80) so equal U means
   equivalent developmental state. Per-species normalisation also made three STATE conditions
   collide (to_E12.5 / to_zebrafish_9 / to_human_2 shared one feature vector).

2. SOURCE and DELTA conditioning. These arms train on ALL ordered pairs (i, j), j > i. Under that
   regime the target time ALONE does not determine the transition -- the same target is reachable
   from many sources -- so a target-only condition is under-determined. The model receives both the
   source stage and Delta-u; the baselines received neither. `cond_vec` supplies (u_target, u_source,
   du) so the comparison is of methods rather than of what each was told.

Both are opt-in (BASE_SHARED_U / BASE_SRC_COND); with both unset the module returns the per-species min-max time.
"""
import os
import numpy as np
import pandas as pd

from bpaths import STAGE_U

_U_PATH = str(STAGE_U)
SHARED_U = os.environ.get("BASE_SHARED_U", "0").strip() == "1"
SRC_COND = os.environ.get("BASE_SRC_COND", "0").strip() == "1"

# per-species min-max, used when BASE_SHARED_U is not set
SP_RANGE = {"mouse": (3.5, 12.5), "zebrafish": (3.3, 24.0), "human": (12.0, 15.5)}


def _load_u():
    d = pd.read_csv(_U_PATH, sep="\t", index_col=0)
    out = {}
    for key, row in d.iterrows():
        k = str(key)
        if "_" not in k:
            continue
        sp, stage = k.split("_", 1)
        # SKIP organoid rows. The alltime U table also carries human ORGANOID culture days, and
        # "organoid culture day 13" parses to the same number as "carnegie stage 13-14", so the
        # organoid row overwrote the embryo one and every human embryo lookup returned an organoid
        # U (CS13 -> 0.085 instead of 0.47). These baselines are trained on embryo data only.
        if "organoid" in stage.lower():
            continue
        # KEEP the hyphen while extracting, then split: human stages are RANGES
        # ("carnegie stage 13-14"). Dropping the hyphen first concatenates them into 1314, so no
        # human stage ever matches and every lookup silently falls through to the nearest-stage
        # branch -- a wrong value with no error.
        num = "".join(c for c in stage if c.isdigit() or c in ".-")
        num = num.split("-")[0].strip(". ")
        # SKIP letter-suffixed legacy aliases. The table carries mouse "8.5a"/"8.5b" alongside the
        # zarr's own "8.5"/"8.55"; stripping the letter makes 8.5b collide with 8.5 at a DIFFERENT
        # U (0.383 vs 0.380). The numeric names are the ones the zarrs use and are authoritative:
        # under them E8.5a and E8.5b both take U 0.380, which is correct -- they are the same
        # nominal age, and the difference between them is a batch effect, not developmental time.
        if stage.rstrip()[-1:].isalpha():
            continue
        try:
            kk = (sp, round(float(num), 4))
        except ValueError:
            continue
        v = float(row.iloc[0])
        if kk in out and abs(out[kk] - v) > 1e-9:
            raise ValueError(f"ambiguous stage key {kk}: {out[kk]} vs {v} (from {k!r}). "
                             f"Two stage names parse to the same number; disambiguate before use.")
        out[kk] = v
    return out


_U = _load_u()


def _load_u_by_name():
    """(species, EXACT stage string) -> U. Name-keyed, so nothing is parsed out of the stage text.
    Numeric parsing is what broke the human stages twice: "carnegie stage 13-14" has no single
    number, and any digit-extraction scheme either collides with "organoid culture day 13" or
    concatenates to 1314. Callers that HAVE the stage string should use u_of_stage and never
    reduce it to a float first."""
    d = pd.read_csv(_U_PATH, sep="\t", index_col=0)
    out = {}
    for key, row in d.iterrows():
        k = str(key)
        if "_" in k:
            sp, stage = k.split("_", 1)
            out[(sp, stage.strip())] = float(row.iloc[0])
    return out


_U_NAME = _load_u_by_name()


def u_of_stage(species, stage_name):
    """Developmental coordinate from the EXACT stage string (preferred over u_of)."""
    if not SHARED_U:
        raise RuntimeError("u_of_stage is only defined for the shared-U coordinate")
    nm = str(stage_name).strip()
    for cand in (nm, _renum(nm)):
        k = (species, cand)
        if k in _U_NAME:
            return float(_U_NAME[k])
    raise KeyError(f"no shared-U entry for {(species, nm)!r}")


def _renum(nm):
    """'embryonic day 7.0' -> 'embryonic day 7'. The zarr and the U table disagree on trailing
    zeros ('7.0' vs '7'), which is a formatting difference, not a different stage."""
    parts = nm.rsplit(" ", 1)
    if len(parts) != 2:
        return nm
    try:
        return f"{parts[0]} {float(parts[1]):g}"
    except ValueError:
        return nm


def u_of(species, t):
    """Developmental coordinate for (species, numeric stage time)."""
    if not SHARED_U:
        lo, hi = SP_RANGE[species]
        return float((t - lo) / (hi - lo))
    key = (species, round(float(t), 4))
    if key in _U:
        return float(_U[key])
    # nearest stage of the SAME species; the table is per-stage, not continuous
    cand = [(abs(k[1] - float(t)), v) for k, v in _U.items() if k[0] == species]
    if not cand:
        raise KeyError(f"no shared-U entry for species {species!r}")
    return float(min(cand)[1])


def cond_vec(species, t_target, t_source=None):
    """Conditioning covariates as a dict. Target-only unless BASE_SRC_COND=1."""
    ut = u_of(species, t_target)
    if not SRC_COND or t_source is None:
        return {"target_time": np.float32(ut)}
    us = u_of(species, t_source)
    return {"target_time": np.float32(ut),
            "source_time": np.float32(us),
            "delta_time": np.float32(ut - us)}


def describe():
    return (f"shared_u={SHARED_U} src_cond={SRC_COND} "
            f"(u table {os.path.basename(_U_PATH)}, {len(_U)} stages)")
