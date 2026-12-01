import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, ".."))
RESULTS = os.path.join(PROJ, "RESULTS")
FIGDIR = os.path.join(PROJ, "paper_output", "figures")
PNGDIR = os.path.join(PROJ, "paper_output", "figure_png")
FONTDIR = os.path.join(HERE, "fonts")

BLUE, ORANGE, GREEN, RED, PURPLE, BROWN, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#7f7f7f"
BLACK = "#000000"
WIDTH = 430.0 / 72.27

MODEL_NAMES = {"e5s": "mE5-small", "minilm": "MiniLM-L12", "bgem3": "BGE-M3", "bgem3_allseeds": "BGE-M3",
               "qwen3e_ep": "Qwen3-Emb-0.6B", "qwen3e_ep_allseeds": "Qwen3-Emb-0.6B", "qwen3e4b_ep": "Qwen3-Emb-4B", "arcticl2": "Arctic-L-2.0",
               "egemma": "EmbeddingGemma", "jinav5": "jina-v5-small"}


def setup():
    for f in sorted(os.listdir(FONTDIR)):
        if f.endswith(".otf"):
            font_manager.fontManager.addfont(os.path.join(FONTDIR, f))
    plt.rcParams.update({
        "font.family": "Linux Biolinum O", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "text.color": BLACK,
        "axes.edgecolor": BLACK, "axes.labelcolor": BLACK, "xtick.color": BLACK, "ytick.color": BLACK,
        "axes.titlecolor": BLACK, "axes.linewidth": 0.8, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.spines.top": True, "axes.spines.right": True, "lines.linewidth": 1.5, "lines.markersize": 4.5,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.minor.size": 0, "ytick.minor.size": 0,
        "legend.frameon": True, "legend.fancybox": True, "legend.framealpha": 0.9, "legend.edgecolor": "0.8",
        "legend.handlelength": 2.0, "pdf.fonttype": 42, "savefig.dpi": 300,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03})


def figure(height, **kw):
    return plt.subplots(figsize=(WIDTH, height), **kw)


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True); os.makedirs(PNGDIR, exist_ok=True)
    w, h = fig.get_size_inches()
    if abs(w - WIDTH) > 1e-6:
        raise ValueError(f"{name}: width {w:.3f} in, expected the text width {WIDTH:.3f} in")
    fig.savefig(os.path.join(FIGDIR, name + ".pdf"))
    fig.savefig(os.path.join(PNGDIR, name + ".png"), dpi=200)
    plt.close(fig)
    print(f"wrote {name} ({w:.2f} x {h:.2f} in)")
