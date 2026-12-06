#!/usr/bin/env python
"""Link every benchmark prediction into one flat folder (step 2 of methods/2_05_embryo_benchmark_inference.md).

The inference steps write one folder per training run (eval_paths.PRED/<run_name>/) and the comparison methods one folder
per method (eval_paths.BASE_PRED/<method>/). The scorers of Tasks 1, 2, 5 and 6 find the files of a model by name,
pred_<tag>_<stage>_unknown.npy (bulk baselines: .npz), in ONE folder. This script makes that folder, eval_paths.PRED_ALL,
as symbolic links. Files in sub-folders (t34/, steer/) belong to other tasks and are not linked.

Inputs:  eval_paths.PRED/*/pred_*.npy|npz, eval_paths.BASE_PRED/*/pred_*.npy|npz
Outputs: eval_paths.PRED_ALL/pred_*.npy|npz (symbolic links). Two different files with the same name are an error.

    python link_predictions.py
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_paths as P  # noqa: E402


def main():
    out = P.mkdir(P.PRED_ALL)
    n = new = 0
    for root in (P.PRED, P.BASE_PRED):
        if not root.is_dir():
            print(f"  (no folder {root})")
            continue
        for f in sorted(root.glob("*/pred_*.np[yz]")):
            n += 1
            dst = out / f.name
            src = f.resolve()
            if dst.is_symlink() or dst.exists():
                if dst.resolve() == src:
                    continue
                raise SystemExit(f"two prediction files are named {f.name}: {dst.resolve()} and {src}")
            os.symlink(src, dst)
            new += 1
    print(f"{n} prediction files, {new} new links in {out}")


if __name__ == "__main__":
    main()
