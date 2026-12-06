"""Style shared by the panels of Figures 5, 6 and S13 to S17: Arial (Liberation Sans or DejaVu Sans where Arial is not
installed), editable SVG text, every font at least 5.5 pt, one colour per method and per cell type."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
FS = dict(tick=6, label=6.5, legend=6, letter=8, annot=5.5)          # pt; nothing below 5.5

# pastel family, with one deeper tone per method for edges
PASTEL = dict(baseline_dark='#484878', baseline_mid='#7884B4', baseline_soft='#B4C0E4', ours_tiny='#E4E4F0',
              ours_base='#E4CCD8', ours_large='#F0C0CC', neutral_light='#D8D8D8', neutral_mid='#A8A8A8',
              neutral_dark='#606060', delta_up='#2E9E44', delta_down='#E53935')
# method -> (fill, edge); baselines in the blue-grey family, DEVO in the rose family, spatial darker than no-spatial
METHOD = {'Copy source': ('#E2E2E2', '#8C8C8C'),
          'LR': (PASTEL['baseline_soft'], PASTEL['baseline_dark']),
          'DEVO no-spatial': (PASTEL['ours_base'], '#9C6F84'),
          'DEVO spatial': ('#D99AAE', '#8A4A60'),
          'Linear sc': ('#A9B8C9', '#4E6378')}
LABEL = {'Copy source': 'Copy source', 'LR': 'Linear regression', 'Linear sc': 'Linear sc', 'DEVO no-spatial': 'Devo no spatial',
         'DEVO spatial': 'Devo spatial'}
# low-chroma categorical set for cell types (grey-tinged, alternating lightness so neighbours separate)
CELLTYPE = {'AT2': '#8FA3BF', 'AT1': '#C9B37E', 'Endothelial': '#9DB89A', 'Fibroblast': '#D9A6A0', 'Myeloid': '#B48FA8',
            'Plasma': '#6F9A9A', 'SmoothMuscle': '#D4B5C8', 'Basal': '#B7A48F', 'Bcell': '#7E8FA6', 'CD4T': '#C98E8E',
            'CD8T': '#A8C4A2', 'Tcell': '#8C9C7A', 'Ciliated': '#E0C49A', 'Secretory': '#9EB6D3', 'Epithelial': '#A99BC4',
            'Mast': '#9A8070', 'NK': '#C2B26A', 'DC': '#D8B48C', 'Neutrophil': '#8DB3A5', 'Other': '#D8D8D8'}
CT_NAME = {'SmoothMuscle': 'Smooth muscle', 'Bcell': 'B cell', 'CD4T': 'CD4 T', 'CD8T': 'CD8 T', 'Tcell': 'T cell',
           'DC': 'Dendritic', 'NK': 'NK'}
ctname = lambda c: CT_NAME.get(c, c)
EXPR = LinearSegmentedColormap.from_list('expr', ['#F3F3F6', '#C9CDE3', '#7884B4', '#484878', '#2A2A4A'])


def setup():
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'font.size': FS['label'],
        'axes.labelsize': FS['label'], 'axes.titlesize': FS['label'], 'xtick.labelsize': FS['tick'], 'ytick.labelsize': FS['tick'],
        'legend.fontsize': FS['legend'], 'legend.frameon': False, 'axes.spines.right': False, 'axes.spines.top': False,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'lines.linewidth': 0.8, 'savefig.dpi': 600, 'image.composite_image': False})


def violins(ax, models, vals, labels, width=0.72, colors=None, positions=None):
    """One violin per method (cut at the data range), with the interquartile range as a bar and the median as a white dot;
    used instead of bars + paired points when a group has more than 10 values."""
    import numpy as np
    colors = colors or METHOD; positions = list(range(len(models))) if positions is None else positions
    for i, k in zip(positions, models):
        v = np.asarray(vals[k], float); v = v[np.isfinite(v)]
        body = ax.violinplot([v], positions=[i], widths=width, showextrema=False)['bodies'][0]
        body.set_facecolor(colors[k][0]); body.set_edgecolor(colors[k][1]); body.set_linewidth(0.6); body.set_alpha(1); body.set_zorder(1)
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        ax.vlines(i, q1, q3, color=colors[k][1], lw=2.0, zorder=2)
        ax.scatter([i], [med], s=7, color='white', edgecolor=colors[k][1], lw=0.5, zorder=3)
    ax.set_xticks(positions); ax.set_xticklabels([labels[k] for k in models]); ax.tick_params(axis='x', length=0)
    ax.set_xlim(min(positions) - 0.6, max(positions) + 0.6)


def save(fig, path):
    """Editable SVG (text as text, scatter layers rasterised at 600 dpi where set) + PDF + PNG preview."""
    for ext in ('svg', 'pdf', 'png'):
        fig.savefig(f'{path}.{ext}', bbox_inches='tight', pad_inches=0.02, dpi=600 if ext != 'png' else 300)
    plt.close(fig)


def check_fonts(svg_path, min_pt=5.5):
    """Every font-size in the SVG (in pt) must be >= min_pt; returns the sizes found."""
    import re
    sizes = [float(s) for s in re.findall(r'font-size[:=]\s*"?([0-9.]+)px', open(svg_path).read())]
    sizes += [float(s) for s in re.findall(r'font:\s*(?:[a-z]+\s+)*([0-9.]+)px', open(svg_path).read())]
    pt = sizes                                                            # matplotlib's SVG is at 72 dpi: 1 px = 1 pt
    bad = [s for s in pt if s < min_pt]
    assert not bad, f'{svg_path}: fonts below {min_pt} pt: {sorted(set(bad))}'
    return sorted(set(pt))
