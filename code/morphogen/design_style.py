"""Style of the design panel (Figure S10A): 6 pt Helvetica, 600 dpi, and the colours of the matrix cells."""
import matplotlib as mpl
from matplotlib import font_manager as fm

SIZE = 6.0
DPI = 600

PAL = {"train": "#2865FF", "held out": "#C5CED6", "mixed": "#9FA89A"}
INK = "#1a1a1a"          # text
MUTED = "#6b6b6b"        # secondary labels


def apply():
    """Call after `from common import style`. Helvetica must be installed; the panel is not drawn in another font."""
    if "Helvetica" not in {f.name for f in fm.fontManager.ttflist}:
        raise SystemExit("Helvetica is not installed for matplotlib; the design panel needs it for its layout.")
    mpl.rcParams["font.sans-serif"] = ["Helvetica"]
    mpl.rcParams["mathtext.fontset"] = "custom"
    mpl.rcParams["mathtext.rm"] = "Helvetica"
    mpl.rcParams["mathtext.it"] = "Helvetica:italic"
    mpl.rcParams["mathtext.bf"] = "Helvetica:bold"
    mpl.rcParams["svg.fonttype"] = "none"
    for k in ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize",
              "legend.fontsize", "legend.title_fontsize", "figure.titlesize"):
        mpl.rcParams[k] = SIZE
    for k, v in (("axes.linewidth", 0.8),
                 ("xtick.major.width", 0.8), ("ytick.major.width", 0.8),
                 ("xtick.minor.width", 0.6), ("ytick.minor.width", 0.6),
                 ("xtick.major.size", 3.5), ("ytick.major.size", 3.5),
                 ("xtick.minor.size", 2.0), ("ytick.minor.size", 2.0),
                 ("xtick.major.pad", 3.5), ("ytick.major.pad", 3.5),
                 ("lines.linewidth", 1.5), ("lines.markersize", 6.0),
                 ("patch.linewidth", 1.0), ("grid.linewidth", 0.8)):
        mpl.rcParams[k] = v
    mpl.rcParams["hatch.linewidth"] = 0.4
    mpl.rcParams["figure.dpi"] = DPI
    mpl.rcParams["savefig.dpi"] = DPI
    mpl.rcParams["axes.spines.top"] = False
    mpl.rcParams["axes.spines.right"] = False
