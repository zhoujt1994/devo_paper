"""Conventions of the assembled Figures 5 and 6: significance stars on the comparison brackets (two-sided Wilcoxon signed-rank P
from the source data; * P < 0.05, ** P < 0.01, *** P < 0.001, n.s. otherwise) and a left-aligned title above each panel."""
import paperstyle as ps
import os
import matplotlib as mpl

# reproducible files: fixed SVG element ids and a fixed save date in the SVG / PDF metadata, so that repeated runs give the same bytes
mpl.rcParams['svg.hashsalt'] = 'devo-fig5-pages'
os.environ.setdefault('SOURCE_DATE_EPOCH', '1794528000')


def stars(p):
    return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'


def page_title(fig, txt, gap_mm=1.5):
    """Title at the top-left corner of everything drawn so far (call it last, just before saving)."""
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer())                  # inches
    fig.text(bb.x0 / fig.get_figwidth(), (bb.y1 + gap_mm / 25.4) / fig.get_figheight(), txt, ha='left', va='bottom', fontsize=ps.FS['label'])
