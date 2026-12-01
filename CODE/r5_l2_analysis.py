import os, sys, glob, json, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import RESULTS
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import assurance_c1_c2 as A

TAGS = ("e5s", "minilm", "egemma", "jinav5", "arcticl2", "bgem3", "qwen3e_ep", "qwen3e4b_ep")
L2 = os.path.join(RESULTS, "r5", "l2")
ROMANIZED = {"arb_Latn", "ben_Latn", "hin_Latn", "npi_Latn", "sin_Latn", "urd_Latn"}
FAMNAME = {"pq": "PQ", "opq": "OPQ", "tq": "TQ", "int8_deq": "int8 (dequantized)", "bin_gc": "binary (centered)"}


def own_language_cells():
    a = pd.read_csv(os.path.join(RESULTS, "assurance", "c1_c2", "cells.csv"))
    q = pd.read_csv(os.path.join(RESULTS, "assurance", "c1_c2_qwen3e_ep_qwen3e_ep_allseeds", "cells.csv"))
    a = a[~((a.dataset == "belebele") & (a.model == "qwen3e_ep"))]
    c = pd.concat([a, q[q.dataset == "belebele"]], ignore_index=True)
    c = c[c.dataset == "belebele"]
    return {(r.model, r.family, int(r.budget_bytes)): r.gap for r in c.itertuples()}


def model_cells(tag):
    d = os.path.join(L2, tag)
    ex = pd.read_parquet(os.path.join(d, "exact.parquet")).sort_values(["lang", "qid"])
    exact = {L: g.R1.to_numpy(float) for L, g in ex.groupby("lang")}
    clusters = {L: g.cluster.to_numpy() for L, g in ex.groupby("lang")}
    gapmed = {L: float(np.median(g.gap)) for L, g in ex.groupby("lang")}
    hits = {L: g.R1.to_numpy(float) == 1.0 for L, g in ex.groupby("lang")}
    parts = {}
    for f in sorted(glob.glob(os.path.join(d, "units", "*.parquet"))):
        fam, bud, seed = os.path.basename(f)[:-8].rsplit("_", 2)
        parts.setdefault((fam, int(bud)), []).append(pd.read_parquet(f, columns=["lang", "qid", "R1"]))
    cells, lplus, seeds = {}, {}, {}
    for (fam, bud), ps in parts.items():
        R = pd.concat(ps).groupby(["lang", "qid"]).R1.mean()
        X = {L: R.loc[L].sort_index().to_numpy(float) for L in exact}
        cells[("L2", fam, bud)] = X
        lplus[(fam, bud)] = {L: float(1.0 - X[L][hits[L]].mean()) if hits[L].any() else np.nan for L in exact}
        seeds[(fam, bud)] = len(ps)
    D, _ = A.run("belebele", tag, exact, cells, clusters)
    elig = sorted(L for L in exact if exact[L].mean() >= 0.3)
    own = own_language_cells()
    extra = []
    for r in D.itertuples():
        fam, bud = r.family, int(r.budget_bytes)
        lp = lplus[(fam, bud)]
        x = [gapmed[L] for L in elig if not np.isnan(lp[L])]
        y = [lp[L] for L in elig if not np.isnan(lp[L])]
        rho = spearmanr(x, y).statistic if len(set(y)) > 1 else np.nan
        ownkey = {"int8_deq": ("int8_deq", bud), "bin_gc": ("bin_gc", bud), "pq": ("pq", bud), "opq": ("opq", bud)}.get(fam)
        extra.append({"seeds": seeds[(fam, bud)], "n_query_languages": len(exact), "worst_is_romanized": r.worst_lang in ROMANIZED,
                      "spearman_gap_lplus": rho, "own_language_gap": own.get((tag,) + ownkey) if ownkey else np.nan})
    D = pd.concat([D.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    D["lossy"] = D.mean_ret < 0.99
    return D


def decide(C):
    L = C[C.lossy]
    n_pass = int((L.C1p & L.C1_beyond_noise).sum())
    return {"rule": "R5-L2-D: >= 12 lossy cells (mean retention < 0.99) and the worst query language below the mean's 95% interval and beyond noise in >= 2/3 of them",
            "cells": int(len(C)), "lossy_cells": int(len(L)), "lossy_cells_primary_and_beyond_noise": n_pass,
            "lossy_cells_primary_rule": int(L.C1p.sum()), "lossy_cells_holm_beyond": int((L.C1p & L.C1_holm_beyond).sum()),
            "lossy_cells_cluster_primary": int(L.C1p_cluster.sum()) if "C1p_cluster" in L else None,
            "worst_romanized_in_lossy": int(L.worst_is_romanized.sum()),
            "median_spearman_gap_lplus_lossy": float(np.nanmedian(L.spearman_gap_lplus)) if len(L) else None,
            "supported": bool(len(L) >= 12 and n_pass >= 2 * len(L) / 3),
            "written": datetime.datetime.now().isoformat(timespec="seconds")}


def write(C, dec, outdir):
    os.makedirs(outdir, exist_ok=True)
    C.to_csv(os.path.join(outdir, "cells.csv"), index=False)
    with open(os.path.join(outdir, "decision.json") + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=1)
    os.replace(os.path.join(outdir, "decision.json") + ".tmp", os.path.join(outdir, "decision.json"))
    lines = ["# R5-L2: one English index for the questions of all 122 Belebele variants", "",
             f"Decision R5-L2-D: {dec['lossy_cells_primary_and_beyond_noise']} of {dec['lossy_cells']} lossy cells meet the primary rule beyond noise; supported: {dec['supported']}.", "",
             "Retention = compressed R@1 / exact cross-lingual R@1 per query language (eligible: exact >= 0.3); seeds averaged per question.", "",
             "| model | layer | budget (B) | eligible languages | mean | worst (language) | below mean CI | beyond noise | Holm | worst romanized | Spearman gap vs l+ | own-language gap |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in C.itertuples():
        lines.append(f"| {r.model} | {FAMNAME.get(r.family, r.family)} | {r.budget_bytes} | {r.n_lang} | {r.mean_ret:.3f} | {r.worst_ret:.3f} ({r.worst_lang}) | "
                     f"{'yes' if r.C1p else 'no'} | {'yes' if r.C1_beyond_noise else 'no'} | {'yes' if r.C1_holm_beyond else 'no'} | "
                     f"{'yes' if r.worst_is_romanized else 'no'} | {r.spearman_gap_lplus:.2f} | {r.own_language_gap:.3f} |")
    with open(os.path.join(outdir, "summary.md") + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(os.path.join(outdir, "summary.md") + ".tmp", os.path.join(outdir, "summary.md"))


def main():
    if "--smoke" in sys.argv:
        i = sys.argv.index("--smoke")
        outdir, tag = sys.argv[i + 1], sys.argv[i + 2]
        C = model_cells(tag)
        write(C, decide(C), outdir)
        print(open(os.path.join(outdir, "summary.md"), encoding="utf-8").read())
        return
    if os.path.exists(os.path.join(L2, "decision.json")):
        print("decision.json exists; not overwritten")
        return
    missing = [t for t in TAGS if not os.path.exists(os.path.join(L2, t, "l2_done.json"))]
    if missing:
        sys.exit(f"units missing for {missing}")
    C = pd.concat([model_cells(t) for t in TAGS], ignore_index=True)
    write(C, decide(C), L2)
    print(open(os.path.join(L2, "summary.md"), encoding="utf-8").read())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
