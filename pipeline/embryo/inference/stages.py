"""Developmental stages, the split into training and held-out stages, and the stage pairs of the evaluation.

Helper module, see methods/2_00_data_and_software.md (imported by the inference scripts and by the scorers of Tasks 1 and 2).
A pair is (target, source): the model is conditioned on cells of the source stage and generates the target stage.
Inputs: none. Outputs: none (constants and three functions).

The module-level names (STAGE_MAP, HELDOUT_PAIRS, SEEN_PAIRS) are those of the mouse. Zebrafish and human are in the
per-species dictionaries at the end; for these two species get_pairs() returns every adjacent pair of the stage chain
whatever stage_set is given.
"""

# Stage name -> stage label written into the zarr stores (mouse).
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

# Held-out evaluation pairs.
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

    For the mouse, stage_set selects the seen pairs, the held-out pairs or both. For zebrafish and
    human there is no split here, so every stage_set returns all adjacent pairs of the chain.
    """
    species = species.lower()
    if species == 'mouse':
        stage_set = stage_set.lower()
        seen_set = set(SEEN_PAIRS)
        if stage_set == 'seen':
            return SEEN_PAIRS
        if stage_set == 'heldout':
            # (E8.0, E7.5) is in both lists and counts as seen: only pairs whose target stage
            # was not used in training are returned.
            return [p for p in HELDOUT_PAIRS if p not in seen_set]
        if stage_set == 'all':
            return SEEN_PAIRS + [p for p in HELDOUT_PAIRS if p not in seen_set]
        raise ValueError(f"unknown stage_set: {stage_set}")
    # Non-mouse: single adjacent chain; stage_set is ignored (no heldout split).
    if species not in SPECIES_STAGE_MAP:
        raise ValueError(f"unknown species: {species}")
    return list(SPECIES_ADJ_PAIRS[species])


# ===================================================================
# Per-species configuration. The mouse entries are the names above.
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
