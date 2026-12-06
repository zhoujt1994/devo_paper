"""Developmental stages, the split into training and held-out stages, and the evaluation pairs
(helper module; used by the generators of methods/2_07 and methods/2_08 that loop over stage pairs).

Pairs are (target, source): a method is given the source stage and predicts the target stage. Seen pairs use
stages that were in training. Held-out pairs have a target stage that was never a training target.
The module-level names (STAGE_MAP, get_pairs(stage_set)) refer to mouse; pass species='zebrafish' or 'human'
to the species-aware helpers. Copy of the module of the same name that the scorers of the embryo benchmark use.
"""

# Full zarr-name mapping (matches the OT-phase STAGE_MAP).
# NOTE: this is the MOUSE map and is the module-level default (unchanged).
STAGE_MAP = {
    'E3.5':  'embryonic day 3.5',
    'E4.5':  'embryonic day 4.5',
    'E5.25': 'embryonic day 5.25',
    'E5.5':  'embryonic day 5.5',
    'E6.25': 'embryonic day 6.25',
    'E6.5':  'embryonic day 6.5',
    'E6.75': 'embryonic day 6.75',
    'E7.0':  'embryonic day 7',
    'E7.25': 'embryonic day 7.25',
    'E7.5':  'embryonic day 7.5',
    'E7.75': 'embryonic day 7.75',
    'E8.0':  'embryonic day 8',
    'E8.25': 'embryonic day 8.25',
    'E8.5a': 'embryonic day 8.5a',
    'E9.5':  'embryonic day 9.5',
    'E10.5': 'embryonic day 10.5',
    'E11.5': 'embryonic day 11.5',
    'E12.5': 'embryonic day 12.5',
    'E13.5': 'embryonic day 13.5',
}

HELDOUT_STAGES = {'E5.25', 'E6.75', 'E7.75', 'E8.25', 'E8.5a', 'E13.5'}
TRAINING_STAGES = [s for s in STAGE_MAP if s not in HELDOUT_STAGES]

# Held-out eval pairs used by the OT phase.
HELDOUT_PAIRS = [
    ('E5.25', 'E4.5'),
    ('E6.75', 'E6.5'),
    ('E7.75', 'E7.5'),
    ('E8.0',  'E7.5'),
    ('E8.25', 'E8.0'),
    ('E8.5a', 'E8.25'),
    ('E13.5', 'E12.5'),
]

# Seen (train-stage to train-stage) pairs.
# Both source and target are in training. Skips anything that crosses a
# held-out stage in either position.
SEEN_PAIRS = [
    ('E4.5',  'E3.5'),
    ('E5.5',  'E4.5'),
    ('E6.25', 'E5.5'),
    ('E6.5',  'E6.25'),
    ('E7.0',  'E6.5'),
    ('E7.25', 'E7.0'),
    ('E7.5',  'E7.25'),
    ('E8.0',  'E7.5'),
    ('E9.5',  'E8.0'),
    ('E10.5', 'E9.5'),
    ('E11.5', 'E10.5'),
    ('E12.5', 'E11.5'),
]


def get_pairs(stage_set, species='mouse'):
    """Adjacent (target, source) pairs for the requested species/stage_set.

    species='mouse' preserves the historical behavior exactly (seen/heldout/all
    splits). For zebrafish/human there is no train/heldout split here, so every
    stage_set returns the full adjacent chain pairs (ADJ_PAIRS).
    """
    species = species.lower()
    if species == 'mouse':
        stage_set = stage_set.lower()
        seen_set = set(SEEN_PAIRS)
        if stage_set == 'seen':
            return SEEN_PAIRS
        if stage_set == 'heldout':
            # Filter out pairs that are also in SEEN_PAIRS — only return TRUE
            # heldout pairs (target stage NOT in TRAINING_STAGES). (E8.0, E7.5)
            # appears in both lists historically; treat as seen.
            return [p for p in HELDOUT_PAIRS if p not in seen_set]
        if stage_set == 'all':
            return SEEN_PAIRS + [p for p in HELDOUT_PAIRS if p not in seen_set]
        raise ValueError(f"unknown stage_set: {stage_set}")
    # Non-mouse: single adjacent chain; stage_set is ignored (no heldout split).
    if species not in SPECIES_STAGE_MAP:
        raise ValueError(f"unknown species: {species}")
    return list(SPECIES_ADJ_PAIRS[species])


# ===================================================================
# Per-species config (additive). Mouse entries mirror the names above so the
# species-aware paths and the legacy module-level paths stay consistent.
# ===================================================================

# --- Zebrafish ------------------------------------------------------
# stage_label = "hours postfertilization " + <number after 'hpf'>.
_ZEB_STAGES = ['hpf3.3', 'hpf3.8', 'hpf4.3', 'hpf4.8', 'hpf5.3', 'hpf6', 'hpf7',
               'hpf8', 'hpf9', 'hpf10', 'hpf11', 'hpf12', 'hpf14', 'hpf18', 'hpf24']
ZEBRAFISH_STAGE_MAP = {
    s: 'hours postfertilization ' + s[len('hpf'):] for s in _ZEB_STAGES
}

# --- Human ----------------------------------------------------------
# Subset of a single combined h5ad by its obs['stage'] column.
HUMAN_STAGE_MAP = {
    'CS12':    'carnegie stage 12',
    'CS13-14': 'carnegie stage 13-14',
    'CS15-16': 'carnegie stage 15-16',
}

# Ordered stage chains per species (mouse chain = the standard 19-stage chain;
# E8.5b excluded, E8.5a used). Adjacent (target, source) pairs derive from these.
MOUSE_STAGE_CHAIN = [
    'E3.5', 'E4.5', 'E5.25', 'E5.5', 'E6.25', 'E6.5', 'E6.75',
    'E7.0', 'E7.25', 'E7.5', 'E7.75', 'E8.0', 'E8.25', 'E8.5a',
    'E9.5', 'E10.5', 'E11.5', 'E12.5', 'E13.5',
]
ZEBRAFISH_STAGE_CHAIN = list(_ZEB_STAGES)
HUMAN_STAGE_CHAIN = ['CS12', 'CS13-14', 'CS15-16']

SPECIES_STAGE_MAP = {
    'mouse': STAGE_MAP,
    'zebrafish': ZEBRAFISH_STAGE_MAP,
    'human': HUMAN_STAGE_MAP,
}
SPECIES_STAGE_CHAIN = {
    'mouse': MOUSE_STAGE_CHAIN,
    'zebrafish': ZEBRAFISH_STAGE_CHAIN,
    'human': HUMAN_STAGE_CHAIN,
}


def _adjacent_pairs(chain):
    """(target, source) for each consecutive (source, target) along the chain."""
    return [(chain[i + 1], chain[i]) for i in range(len(chain) - 1)]


SPECIES_ADJ_PAIRS = {
    sp: _adjacent_pairs(chain) for sp, chain in SPECIES_STAGE_CHAIN.items()
}


def stage_map_for(species='mouse'):
    """Return the STAGE_MAP dict for the requested species."""
    species = species.lower()
    if species not in SPECIES_STAGE_MAP:
        raise ValueError(f"unknown species: {species}")
    return SPECIES_STAGE_MAP[species]
