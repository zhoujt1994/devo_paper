"""Cell-type panel and file names of Tasks 3 and 4 (helper module; used by the Task 3 and 4 baseline generators).

Tasks 3 and 4 are one run on one interval, mouse E12.5 -> E13.5 (E13.5 is held out), scored on 12 cell types.
The list is the `late` panel of the configuration module of the Task 3 and 4 scorer (same names, same order;
the `e125` window reuses it). The files below are written by the scoring group into bpaths.T34_DIR:
    seed_t34_e125_exact.npz    the 12,000 seed cells (1,000 real E12.5 cells per cell type, all distinct):
                               seed_expr (12000 x 1925), seed_cell_type (lower case), start_stage
    pseudobulk_real_late.npz   real pseudobulk grid: mean (12 cell types x 5 stages E9.5..E13.5 x 1925 genes),
                               rep, frac, cell_types, stages, genes
"""
from bpaths import T34_DIR

SEED_NPZ = T34_DIR / "seed_t34_e125_exact.npz"
REAL_PB_NPZ = T34_DIR / "pseudobulk_real_late.npz"

CELL_TYPES_LATE = [
    # CNS / neural tube
    'Di/telencephalon',
    'Hindbrain',
    'Spinal cord (dorsal)',
    # neural crest derivatives
    'Neural crest (PNS glia)',
    'Neural crest (PNS neurons)',
    # surface ectoderm / placodal epithelium
    'Pre-epidermal keratinocytes',
    'Branchial arch epithelium',
    # mesoderm: limb / skeletal
    'Limb mesenchyme progenitors',
    'Osteoblast progenitors B',
    # mesoderm: splanchnic / vascular
    'Splanchnic mesoderm',
    'Endothelium',
    # extraembryonic
    'Amniochorionic mesoderm A',
]
