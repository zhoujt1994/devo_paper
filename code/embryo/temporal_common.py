"""Constants and helpers shared by the temporal-dynamics heatmaps (Figure 2D and 2E)."""
import numpy as np

# Held-out mouse stages (never a target during training).
HELDOUT = {'E5.25', 'E6.75', 'E7.75', 'E8.25', 'E8.5a', 'E13.5'}

# Short cell-type labels for the axes.
SHORT = {
    'Di/telencephalon': 'Di/telenceph.',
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
}

# Cell-type colours: one hue per lineage, shades within a lineage.
CT_COLORS = {
    'Di/telencephalon': '#08519c',            # central nervous system (blues)
    'Hindbrain': '#3182bd',
    'Spinal cord (dorsal)': '#6baed6',
    'Neural crest (PNS glia)': '#6a51a3',     # neural crest (purples)
    'Neural crest (PNS neurons)': '#9e9ac8',
    'Pre-epidermal keratinocytes': '#d94801',  # surface ectoderm (oranges)
    'Branchial arch epithelium': '#fd8d3c',
    'Limb mesenchyme progenitors': '#238b45',  # skeletal mesoderm (greens)
    'Osteoblast progenitors B': '#74c476',
    'Splanchnic mesoderm': '#cb181d',          # splanchnic and vascular (reds)
    'Endothelium': '#fb6a4a',
    'Amniochorionic mesoderm A': '#8c6d31',    # extraembryonic (brown)
}

FRAME_LW, FRAME_C = 0.6, '0.25'   # thin frame around every heatmap


def ct_color(name):
    return CT_COLORS.get(name, '0.6')


# ---- Figure 2D ------------------------------------------------------------------------------------------

def block_label(b):
    """Display name of a row block of the layout file."""
    if b.startswith('specific:'):
        ct = b.split(':', 1)[1]
        return SHORT.get(ct, ct)
    return {'shared_up': 'Shared up', 'shared_down': 'Shared down',
            'shared_transient': 'Shared transient', 'restricted': ''}[b]


def build_matrix(mean, gene_index, cts, stages):
    """mean [cell type, stage, gene] -> [gene, column], with one NaN column between cell-type blocks.

    Returns the matrix and, per column, (cell-type index, stage index), or (-1, -1) for a separator."""
    K, T, _ = mean.shape
    cols, cinfo = [], []
    for k in range(K):
        for t in range(T):
            cols.append(mean[k, t, gene_index])
            cinfo.append((k, t))
        if k < K - 1:
            cols.append(np.full(len(gene_index), np.nan))
            cinfo.append((-1, -1))
    return np.stack(cols, 1), cinfo


def normalize_owner(M, cinfo, owner):
    """Scale one panel for display, from its own values only.

    Centre: a gene shared by cell types (owner = -1) is centred within each cell type, on its mean over the
    stages of that cell type. A gene specific to one cell type is centred, in every column, on its mean over
    the stages of that owner cell type, so that the other cell types show their offset from the owner.
    Scale: the s.d., over all columns, of the values centred within each cell type (one number per gene).
    """
    ks = sorted({kk for kk, _ in cinfo if kk >= 0})

    def cols_of(k):
        return [i for i, (kk, _) in enumerate(cinfo) if kk == k]

    mu_ct = np.full_like(M, np.nan)
    for k in ks:
        c = cols_of(k)
        mu_ct[:, c] = np.nanmean(M[:, c], 1, keepdims=True)
    mu = mu_ct.copy()
    for r, k in enumerate(owner):
        if k >= 0:
            mu[r, :] = np.nanmean(M[r, cols_of(int(k))])
    sd = np.nanstd(M - mu_ct, 1, keepdims=True)
    return np.divide(M - mu, sd, out=np.zeros_like(M), where=sd > 1e-9)


# ---- Figure 2E ------------------------------------------------------------------------------------------

def profiles(mean, gene_index, ct_index):
    """mean [cell type, stage, gene] -> [gene-cell type pair, stage]."""
    return np.array([mean[k, :, g] for g, k in zip(gene_index, ct_index)])


def detrend(P):
    """Subtract the straight line through the first and the last stage of each profile.

    A profile that is linear in time becomes zero, so the remainder is the non-monotone component."""
    T = P.shape[1]
    t = np.arange(T) / (T - 1)
    a, b = P[:, [0]], P[:, [T - 1]]
    return P - (a + (b - a) * t[None, :])


def interior_extremum(P, sign):
    """Stage index of the interior extremum of the given sign (1 = peak, -1 = dip), or -1 if no interior
    point exceeds both end points."""
    T = P.shape[1]
    S = sign * P
    inner = S[:, 1:T - 1]
    istar = inner.argmax(1) + 1
    row = np.arange(P.shape[0])
    ok = (S[row, istar] > S[:, 0]) & (S[row, istar] > S[:, T - 1])
    return np.where(ok, istar, -1)
