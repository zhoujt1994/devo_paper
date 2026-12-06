"""Matplotlib settings shared by all panels: editable text in the PDF and Helvetica."""
import matplotlib as mpl
import matplotlib.style  # noqa: F401

mpl.use("Agg")
mpl.style.use("default")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Helvetica", "Arial", "DejaVu Sans"]
