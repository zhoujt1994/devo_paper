"""Combine the training seeds of one model into one bar.

In the score cache every training seed is its own model (`<name>`, `<name> s1`, `<name> s2`). `collapse` renames
them to the common name and averages the seeds WITHIN each data point, so the number of data points of a bar,
and with it the meaning of the error bar (spread over data points), does not depend on the number of seeds.

Exception: for Tasks 3 and 4 the scores are computed on pseudobulks and the training seed is the only replicate.
There the seeds are kept as the data points (`seed0`, `seed1`, `seed2`).
"""
import re

import pandas as pd

# `<name> s<seed>` or `<name>_s<seed>` -> `<name>`; a name without suffix is the first seed of its group
_SEED_RE = re.compile(r"^(?P<base>.+?)[ _]s(?P<seed>\d+)$")


def group_of(model):
    m = _SEED_RE.match(str(model))
    return m.group("base") if m else str(model)


def seed_of(model):
    m = _SEED_RE.match(str(model))
    return int(m.group("seed")) if m else None


def is_seed_part_column(col):
    """True for the metrics whose data point is the training seed (Tasks 3 and 4)."""
    return str(col).startswith(("Task3", "Task4"))


def collapse(df, seed_parts=is_seed_part_column):
    """Average seeds within each (model group, column, data point).

    Where `seed_parts(column)` is true and the group has a member with a seed suffix, the seeds are kept as
    separate data points instead. A group without any seed suffix is left as it is.
    """
    d = df.copy()
    d["_grp"] = d["model"].map(group_of)
    d["_seed"] = d["model"].map(seed_of)
    keys = [c for c in ("model", "category", "mode", "task", "metric", "column", "key", "point",
                        "resolution") if c in d.columns]

    seeded_groups = set(d.loc[d["_seed"].notna(), "_grp"])
    mask = (d["column"].map(seed_parts) & d["_grp"].isin(seeded_groups)) if "column" in d else \
        pd.Series(False, index=d.index)

    part = d[mask].copy()
    if len(part):
        part["point"] = part["_seed"].fillna(0).astype(int).map(lambda n: f"seed{n}")
        part["resolution"] = "point"
    rest = d[~mask].copy()
    out = []
    for chunk in (part, rest):
        if not len(chunk):
            continue
        chunk = chunk.copy()
        chunk["model"] = chunk["_grp"]
        out.append(chunk.groupby(keys, dropna=False, as_index=False)["value"].mean())
    return pd.concat(out, ignore_index=True) if out else d.iloc[0:0]
