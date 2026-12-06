"""Shared settings of the temporal-dynamics scripts: stage windows, cell type panel, locations (module of steps 1 to 6 of methods/2_13_temporal_gene_programs.md and steps 1 to 3 of methods/2_14_celltype_specificity_scores.md).

Used by Tasks 3 and 4 of the benchmark (cell-type specificity and non-linear dynamics at E12.5 -> E13.5) and by the pseudobulk
tables of Figure 2D and 2E. Every window stays inside one 10x technology block and one annotation vocabulary of the mouse atlas
(both change between E8.5a and E9.5), so that a change from column to column is developmental time.

Inputs: none. Outputs: none (constants and two path helpers).
"""
import glob as _glob
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import eval_paths as P  # noqa: E402

MOUSE_DIR = str(P.ATLAS / 'mouse_data')
H5AD = MOUSE_DIR + '/seurat_object_{stage}_processed.h5ad'
OUT = str(P.T34)                         # pseudobulk files, gene layouts and the score table of Tasks 3 and 4
FIG2DE = str(P.T34 / 'fig2de')           # per-seed and 3-seed pseudobulk files of Figure 2D and 2E
SEED_E125 = f'{OUT}/seed_t34_e125_exact.npz'   # the 12,000 real E12.5 seed cells of Tasks 3 and 4 (step 1 of methods/2_14_celltype_specificity_scores.md)


def pred_dir_of(model, stage, cond='unknown'):
    """Folder that holds pred_<model>_<stage>_<cond>.npy: <run_name>/t34/ of a Devo model, or <method>/ or <method>/t34/ of a
    comparison method (pipeline/baselines/ writes its Tasks 3 and 4 files into <method>/t34/)."""
    name = f'pred_{model}_{stage}_{cond}.npy'
    hits = (sorted(_glob.glob(f'{P.PRED}/*/t34/{name}')) + sorted(_glob.glob(f'{P.BASE_PRED}/*/{name}'))
            + sorted(_glob.glob(f'{P.BASE_PRED}/*/t34/{name}')))
    if not hits:
        raise SystemExit(f'{name} not found under {P.PRED}/*/t34/, {P.BASE_PRED}/*/ or {P.BASE_PRED}/*/t34/')
    if len(hits) > 1:
        raise SystemExit(f'{name} found more than once: {hits}')
    return str(_Path(hits[0]).parent)


def baseline_table(name):
    """Path of a pseudobulk table of a comparison method (written by pipeline/baselines/), or None when it is absent."""
    hits = sorted(_glob.glob(f'{P.BASE_PRED}/*/{name}')) + sorted(_glob.glob(f'{P.BASE_PRED}/*/t34/{name}'))
    return hits[0] if hits else None

# stage label -> developmental day (for ordering / regression)
DAY = {
    'E7.5': 7.5, 'E7.75': 7.75, 'E8.0': 8.0, 'E8.25': 8.25, 'E8.5a': 8.5,
    'E9.5': 9.5, 'E10.5': 10.5, 'E11.5': 11.5, 'E12.5': 12.5, 'E13.5': 13.5,
}
# stages held out of training (never seen as a target frame)
HELDOUT = {'E5.25', 'E6.75', 'E7.75', 'E8.25', 'E8.5a', 'E13.5'}

WINDOWS = {
    # MAIN: organogenesis, tech B, late TOME vocabulary. E13.5 = held out.
    'late': ['E9.5', 'E10.5', 'E11.5', 'E12.5', 'E13.5'],
    # COMPANION: gastrulation->early somite, tech A, early TOME vocabulary.
    # Starts at E7.75 because Allantois / Gut / Intermediate mesoderm do not exist
    # yet at E7.5. 3 of the 4 columns (E7.75, E8.25, E8.5a) are held out.
    'early': ['E7.75', 'E8.0', 'E8.25', 'E8.5a'],
    # TEST-ONLY: every column is a held-out timepoint. This is the 'early' window with
    # the one training stage (E8.0) removed, so the two are directly comparable.
    # A test-only LATE window is impossible: E13.5 is the only held-out timepoint after
    # E8.5a, i.e. it would be a single column.
    'test': ['E7.75', 'E8.25', 'E8.5a'],
    # LAST STEP ONLY: the single held-out transition at the end of the chain (Tasks 3 and 4).
    # No non-monotone panel is possible here (two timepoints have no interior stage).
    'e125': ['E12.5', 'E13.5'],
}

# Curated cell types, grouped by lineage, in plotting order.
# Requirement: >= MIN_CELLS at EVERY stage of the window (tested in
# build_pseudobulk.py, which prints anything that fails).
CELL_TYPES = {
    'late': [
        # --- CNS / neural tube (anterior -> posterior).
        # NOTE: Mesencephalon/MHB was dropped from the panel on purpose -- it is a
        # near-duplicate of Di/telencephalon at these stages (0 uniquely-dynamic
        # genes when both are present), which destroys the cell-type-specific tier
        # for both. One forebrain-type CNS column is enough.
        'Di/telencephalon',
        'Hindbrain',
        'Spinal cord (dorsal)',
        # --- neural crest derivatives
        'Neural crest (PNS glia)',
        'Neural crest (PNS neurons)',
        # --- surface ectoderm / placodal epithelium
        'Pre-epidermal keratinocytes',
        'Branchial arch epithelium',
        # --- mesoderm: limb / skeletal
        'Limb mesenchyme progenitors',
        'Osteoblast progenitors B',
        # --- mesoderm: splanchnic / vascular
        'Splanchnic mesoderm',
        'Endothelium',
        # --- extraembryonic
        'Amniochorionic mesoderm A',
    ],
    # NOTE the early window CANNOT carry a lineage-diverse panel: TOME renames the
    # ectoderm derivatives *inside* it (Rostral neuroectoderm / Caudal lateral
    # epiblast / Surface ectoderm all go to 0 cells by E8.5a, becoming
    # Forebrain/midbrain, Hindbrain, Spinal cord, Neural crest). What survives all
    # 5 stages is mesoderm / blood / endoderm / extraembryonic only -- so this
    # companion panel has no CNS column.
    'early': [
        'Paraxial mesoderm A',
        'Paraxial mesoderm B',
        'Splanchnic mesoderm',
        'Extraembryonic mesoderm',
        'Allantois',
        'Hematoendothelial progenitors',
        'Blood progenitors',
        'Primitive erythroid cells',
        'Gut',
        'Extraembryonic visceral endoderm',
    ],
}
# test-only reuses the early panel (same span, same cell types) so the two windows
# differ ONLY by whether the intermediate training timepoint E8.0 is present;
# e125 reuses the late panel.
CELL_TYPES['test'] = CELL_TYPES['early']
CELL_TYPES['e125'] = CELL_TYPES['late']

# lineage bracket labels (for column-block annotation), (label, n_cts)
LINEAGE_BRACKETS = {
    'late': [('CNS', 3), ('Neural crest', 2), ('Surf. ectoderm', 2),
             ('Skeletal mesoderm', 2), ('Splanch./vasc.', 2), ('ExE', 1)],
    'early': [('Paraxial mes.', 2), ('Lateral mes.', 2), ('ExE mes.', 2),
              ('Blood', 3), ('Endoderm', 2)],
}
LINEAGE_BRACKETS['test'] = LINEAGE_BRACKETS['early']
LINEAGE_BRACKETS['e125'] = LINEAGE_BRACKETS['late']

# short labels for axis / row-bracket annotation
SHORT = {
    'Di/telencephalon': 'Di/telenceph.',
    'Mesencephalon/MHB': 'Mesenceph./MHB',
    'Hindbrain': 'Hindbrain',
    'Spinal cord (dorsal)': 'Spinal cord (d)',
    'Neural crest (PNS glia)': 'NC PNS glia',
    'Neural crest (PNS neurons)': 'NC PNS neurons',
    'Pre-epidermal keratinocytes': 'Pre-epid. kerat.',
    'Branchial arch epithelium': 'Branch. arch epi.',
    'Limb mesenchyme progenitors': 'Limb mesench.',
    'Osteoblast progenitors B': 'Osteoblast prog. B',
    'Splanchnic mesoderm': 'Splanchnic mes.',
    'Endothelium': 'Endothelium',
    'Amniochorionic mesoderm A': 'Amniochor. mes. A',
    'Rostral neuroectoderm': 'Rostral neuroect.',
    'Caudal lateral epiblast': 'Caudal lat. epi.',
    'Surface ectoderm': 'Surface ect.',
    'Paraxial mesoderm A': 'Paraxial mes. A',
    'Paraxial mesoderm B': 'Paraxial mes. B',
    'Extraembryonic mesoderm': 'ExE mesoderm',
    'Gut': 'Gut',
    'Intermediate mesoderm': 'Intermed. mes.',
    'Allantois': 'Allantois',
    'Primitive erythroid cells': 'Prim. erythroid',
    'Blood progenitors': 'Blood prog.',
    'Hematoendothelial progenitors': 'Hematoendo. prog.',
    'Extraembryonic visceral endoderm': 'ExE visc. endo.',
}

# Cell-type colours: one hue family per LINEAGE_BRACKETS group, shades within a group,
# so the annotation bar itself carries the lineage grouping.
CT_COLORS = {
    # --- late panel -------------------------------------------------------
    'Di/telencephalon': '#08519c',            # CNS (blues)
    'Hindbrain': '#3182bd',
    'Spinal cord (dorsal)': '#6baed6',
    'Neural crest (PNS glia)': '#6a51a3',     # neural crest (purples)
    'Neural crest (PNS neurons)': '#9e9ac8',
    'Pre-epidermal keratinocytes': '#d94801',  # surface ectoderm (oranges)
    'Branchial arch epithelium': '#fd8d3c',
    'Limb mesenchyme progenitors': '#238b45',  # skeletal mesoderm (greens)
    'Osteoblast progenitors B': '#74c476',
    'Splanchnic mesoderm': '#cb181d',          # splanchnic / vascular (reds)
    'Endothelium': '#fb6a4a',
    'Amniochorionic mesoderm A': '#8c6d31',    # extraembryonic (brown)
    # --- early / test panel ----------------------------------------------
    'Paraxial mesoderm A': '#238b45',
    'Paraxial mesoderm B': '#74c476',
    'Extraembryonic mesoderm': '#8c6d31',
    'Allantois': '#bcbddc',
    'Hematoendothelial progenitors': '#fb6a4a',
    'Blood progenitors': '#cb181d',
    'Primitive erythroid cells': '#fc9272',
    'Gut': '#3182bd',
    'Extraembryonic visceral endoderm': '#c7e9c0',
}


def ct_color(name):
    return CT_COLORS.get(name, '0.6')


MIN_CELLS_BY_WINDOW = {'late': 200, 'early': 90, 'test': 90, 'e125': 200}
MIN_CELLS = 200      # default; build_pseudobulk uses MIN_CELLS_BY_WINDOW
N_REPS = 3           # pseudo-replicates per (cell type, stage)
SEED = 0
