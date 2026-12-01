import os
import pandas as pd
from style import MODEL_NAMES, RESULTS
from tables import write

R5 = os.path.join(RESULTS, "r5")
ORDER = ["e5s", "minilm", "bgem3", "qwen3e_ep", "qwen3e4b_ep", "arcticl2", "egemma", "jinav5"]


def tab_r5_l1():
    S = pd.read_csv(os.path.join(R5, "l1", "summary.csv"))
    assert len(S) == 16 and int(S.raw_violating_median.sum()) == 226 and int(S.cal_violating_median.sum()) == 29
    assert int(S.cal_serves_every_language.sum()) == 2
    rows = []
    for k, tau in enumerate((0.90, 0.95)):
        rows.append(("\\addlinespace\n" if k else "") + f"\\multicolumn{{11}}{{@{{}}l}}{{\\emph{{Target {tau:.2f}}}}} \\\\")
        for m in ORDER:
            r = S[(S.model == m) & (abs(S.tau - tau) < 1e-9)]
            assert len(r) == 1
            r = r.iloc[0]
            cells = [f"{r.alloc_over_mean_tuned:.2f}",
                     f"{r.raw_worst_fid_median:.3f}", f"{r.unit_worst_fid_median:.3f}", f"{r.cal_worst_fid_median:.3f}",
                     f"{int(r.raw_violating_median)}", f"{int(r.unit_violating_median)}", f"{int(r.cal_violating_median)}",
                     f"{100 * r.raw_lost_to_higher_rate_share:.0f}", f"{100 * r.cal_lost_to_higher_rate_share:.0f}",
                     "yes" if r.cal_serves_every_language else "no"]
            rows.append(f"{MODEL_NAMES[m]} & " + " & ".join(cells) + " \\\\")
    body = ("\\begin{tabular}{@{}lrrrrrrrrrc@{}}\n\\toprule\n"
            " & & \\multicolumn{3}{c}{Worst fidelity} & \\multicolumn{3}{c}{Violating} & \\multicolumn{2}{c}{More bits (\\%)} & \\\\\n"
            "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\\cmidrule(lr){9-10}\n"
            "Model & Memory & Raw & Unit & Cal. & Raw & Unit & Cal. & Raw & Cal. & Served \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_r5_l1.tex", body)


LAYERS = [("bin_gc", None, "Binary"), ("int8_deq", None, "int8"), ("opq", 16, "OPQ16"), ("pq", 16, "PQ16"), ("pq", 32, "PQ32"),
          ("tq", 1, "TQ1"), ("tq", 2, "TQ2"), ("tq", 3, "TQ3"), ("tq", 4, "TQ4")]


def tab_r5_l2():
    C = pd.read_csv(os.path.join(R5, "l2", "cells.csv"))
    L = C[C.lossy]
    assert len(C) == 72 and len(L) == 48 and int((L.C1p & L.C1_beyond_noise).sum()) == 33 and int((L.C1p & L.C1_holm_beyond).sum()) == 26
    rows = []
    for k, m in enumerate(ORDER):
        D = C[C.model == m]
        d8 = int(D[D.family == "bin_gc"].budget_bytes.iloc[0])
        means, worsts = [], []
        for fam, b, _ in LAYERS:
            if fam == "tq":
                r = D[(D.family == "tq") & (D.budget_bytes == b * d8)]
            elif b is None:
                r = D[D.family == fam]
            else:
                r = D[(D.family == fam) & (D.budget_bytes == b)]
            assert len(r) == 1, (m, fam, b)
            r = r.iloc[0]
            means.append(f"{r.mean_ret:.4f}" if r.lossy and round(r.mean_ret, 3) >= 0.99 else f"{r.mean_ret:.3f}")
            w = f"{r.worst_ret:.3f}"
            if not r.lossy:
                w = "(" + w + ")"
            else:
                assert r.C1p
                marks = (["*"] if r.C1_holm_beyond else []) + (["\\mathrm{r}"] if r.worst_is_romanized else [])
                if r.C1_beyond_noise:
                    w = "\\textbf{" + w + "}"
                if marks:
                    w += "$^{" + ",".join(marks) + "}$"
            worsts.append(w)
        n = int(D.n_lang.iloc[0])
        rows.append(("\\addlinespace\n" if k else "") + f"{MODEL_NAMES[m]} & {n} & mean & " + " & ".join(means) + " \\\\")
        rows.append(" & & worst & " + " & ".join(worsts) + " \\\\")
    head = " & ".join(x[2] for x in LAYERS)
    body = ("\\begin{tabular}{@{}lrlrrrrrrrrr@{}}\n\\toprule\n"
            f"Model & Lang. & & {head} \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write("tab_r5_l2.tex", body)


if __name__ == "__main__":
    tab_r5_l1(); tab_r5_l2()
