import os
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from style import BLUE, ORANGE, RED, GRAY, BLACK, MODEL_NAMES, RESULTS, figure, save, setup

TAGS = ["e5s", "minilm", "bgem3_allseeds", "qwen3e_ep_allseeds", "qwen3e4b_ep", "arcticl2", "egemma", "jinav5"]
FAMILY, BUDGET = "pq", 16


def per_language(tag):
    d = pd.read_csv(os.path.join(RESULTS, "belebele", tag, "per_lang.csv"))
    s = d[(d.family == FAMILY) & (d.budget_bytes == BUDGET) & (d.R1_exact >= 0.3)]
    r = (s.R1 / s.R1_exact).groupby(s.lang).mean()
    ci = pd.read_csv(os.path.join(RESULTS, "stats", f"belebele_{tag}_retention_ci.csv"))
    c = ci[(ci.family == FAMILY) & (ci.budget_bytes == BUDGET)].iloc[0]
    if abs(r.mean() - c.mean_ret) > 1e-9 or abs(r.min() - c.worst_ret) > 1e-9 or r.idxmin() != c.worst_lang:
        raise ValueError(f"{tag}: per_lang.csv does not reproduce the stored summary")
    return r, c


def romanized(langs):
    scripts = {}
    for l in langs:
        code, script = l.split("_")
        scripts.setdefault(code, set()).add(script)
    return {l for l in langs if l.endswith("_Latn") and len(scripts[l.split("_")[0]]) > 1}


def main():
    setup()
    fig, ax = figure(3.05)
    rng = np.random.default_rng(0)
    for i, tag in enumerate(TAGS):
        r, c = per_language(tag)
        y = len(TAGS) - 1 - i
        rom = romanized(r.index)
        rest = r.drop(c.worst_lang)
        jit = rng.uniform(-0.22, 0.22, len(rest))
        nat = ~rest.index.isin(rom)
        ax.scatter(rest[nat], y + jit[nat], s=8, color=GRAY, alpha=0.55, lw=0, zorder=2)
        ax.scatter(rest[~nat], y + jit[~nat], s=16, facecolor="white", edgecolor=ORANGE, lw=1.0, zorder=3)
        ax.fill_betweenx([y - 0.34, y + 0.34], c.mean_lo, c.mean_hi, color=BLUE, alpha=0.2, lw=0, zorder=1)
        ax.plot([c.mean_ret, c.mean_ret], [y - 0.34, y + 0.34], color=BLUE, lw=1.8, zorder=4)
        ax.scatter([c.worst_ret], [y], s=28, marker="D", color=RED, edgecolor=BLACK, lw=0.5, zorder=5)
        ax.annotate(c.worst_lang, (c.worst_ret, y), xytext=(0, 7), textcoords="offset points", ha="center",
                    fontsize=7.0, color=BLACK, zorder=5)
    ax.set_yticks(range(len(TAGS))); ax.set_yticklabels([MODEL_NAMES[t] for t in TAGS][::-1])
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(TAGS) - 0.25)
    ax.set_xlim(0, 1.06); ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xlabel("per-language R@1 retention under PQ with 16 bytes per vector (Belebele)")
    handles = [Line2D([], [], color=GRAY, marker="o", ls="", ms=3.5, alpha=0.7, label="one language"),
               Line2D([], [], color=ORANGE, marker="o", mfc="white", mew=1.0, ls="", ms=4.5, label="romanized variant"),
               Line2D([], [], color=BLUE, lw=1.8, label="mean (95% CI shaded)"),
               Line2D([], [], color=RED, marker="D", mec=BLACK, mew=0.5, ls="", ms=4.5, label="worst-served language (labeled)")]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, columnspacing=1.4)
    save(fig, "fig_e1_dist")


if __name__ == "__main__":
    main()
