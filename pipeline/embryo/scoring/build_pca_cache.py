#!/usr/bin/env python
"""Entry of the cell-type reference builder under the name of the original script (module; step 2 of methods/2_06_expression_change_scores.md).

The original builder `build_pca_cache.py <species> <stage>` is t12/build_ct_pca_cache.py in this repository (step 2 of methods/2_06_expression_change_scores.md). The
organoid benchmark (pipeline/organoid_disease/scoring/build_org_pca.sh; step 1 of
methods/3_04_organoid_benchmark_scores_and_composition.md) calls the builder by this path:

    python build_pca_cache.py organoid <study>_d<day>

Inputs and outputs: see t12/build_ct_pca_cache.py. Nothing is computed in this file.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "t12"))
from build_ct_pca_cache import main  # noqa: E402

if __name__ == "__main__":
    main()
