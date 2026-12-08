import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, SUB, RULE = "#1c2430", "#5b6573", "#d9dee5"
C1, C2, C3, C4 = "#1f5c99", "#c8553d", "#2a9d8f", "#8a6fb0"

plt.rcParams.update({
    "font.family": "Noto Sans CJK KR",
    "axes.unicode_minus": False,
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#eef1f4",
    "xtick.color": SUB,
    "ytick.color": SUB,
    "legend.frameon": False,
    "font.size": 10,
})
