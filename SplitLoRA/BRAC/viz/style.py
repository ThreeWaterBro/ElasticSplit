# viz/style.py
import matplotlib as mpl

PAPER_STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "mathtext.fontset": "cm",
    "axes.spines.top": False,
    "axes.spines.right": False,
}

COLORS = {
    "brac":         "#1D9E75",
    "brac_edge":    "#0F6E56",
    "max_Ig":       "#BA7517",
    "max_Ig_text":  "#854F0B",
    "min_T":        "#185FA5",
    "min_T_text":   "#0C447C",
    "knee":         "#EF9F27",
    "envelope":     "#95a5a6",
    "r4":   "#1f77b4", "r8":   "#2ca02c", "r16":  "#17becf",
    "r32":  "#ff7f0e", "r64":  "#d62728", "r128": "#9467bd",
}


def apply_style():
    mpl.rcParams.update(PAPER_STYLE)
