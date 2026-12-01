import os, sys, time, json, datetime
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EMB, RESULTS
import numpy as np
import pandas as pd
import r4_common as R4
import r5_common as R5
from r3_analysis import splits_rv4

R5.below_normal()
BITS = (1, 2, 3, 4, 5, 6, 8)
TAUS = (0.90, 0.95)
ARMS = ("raw", "cal", "unit")
P4 = os.path.join(RESULTS, "r4", "p4")
OUT = os.path.join(RESULTS, "r5", "l1")
TAGS = ("minilm", "e5s", "egemma", "bgem3", "qwen3e_ep", "arcticl2", "jinav5", "qwen3e4b_ep")
CAP = 32


def divisor(opt, arm):
    if arm == "raw" or opt == "float":
        return 1.0
    D = R4.levels(opt)[2]
    return 1.0 - D if arm == "cal" else float(np.sqrt(1.0 - D))


def block_stats(S, starts, top1):
    m = np.maximum.reduceat(S, starts, axis=1)
    owner = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, S.shape[1])))
    c = np.add.reduceat((S == m[:, owner]).astype(np.int32), starts, axis=1)
    rows = np.arange(len(S))
    flag = S[rows, top1] == m[rows, owner[top1]]
    return m, c.astype(np.int32), flag


def agree_from(m, c, flag, lstar):
    M = m.max(1)
    at = m == M[:, None]
    size = (c * at).sum(1)
    intop = flag & at[np.arange(len(m)), lstar]
    return np.where(intop, 1.0 / size, 0.0)


def write_atomic_parquet(df, path):
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def run(tag):
    out = os.path.join(OUT, tag)
    os.makedirs(out, exist_ok=True)
    done = os.path.join(out, "l1_done.json")
    if os.path.exists(done):
        print(f"{done} exists; nothing to do")
        return
    if os.environ.get("AUDIT_THREADS") != "4":
        sys.exit("set AUDIT_THREADS=4 (the value of the stored P4 run)")
    R5.gate(f"r5_l1 {tag}")
    if tag == "qwen3e4b_ep":
        R4.big_memory_slot(f"r5_l1 {tag}")
    t0 = time.time()
    src = os.path.join(P4, tag)
    with np.load(os.path.join(EMB, tag, "belebele.npz")) as z:
        p_lang, q_lang = z["p_lang"], z["q_lang"]
        d = z["P"].shape[1]
    langs = sorted(set(p_lang.tolist()))
    starts = np.array([np.flatnonzero(p_lang == L)[0] for L in langs])
    lang_of_p = np.searchsorted(starts, np.arange(len(p_lang)), side="right") - 1
    nq = len(q_lang)
    ex = np.load(os.path.join(src, "stats_exact.npz"))
    top1 = ex["top1"]
    lstar = lang_of_p[top1]
    opts = list(BITS) + ["float"]
    st = {b: np.load(os.path.join(src, f"stats_b{b}.npz")) for b in BITS}
    st["float"] = ex
    Mst = np.stack([st[o]["m"] for o in opts]).astype(np.float64)
    Cst = np.stack([st[o]["c"] for o in opts])
    Fst = np.stack([st[o]["flag"] for o in opts])
    del st
    bytes_of = {b: d * b // 8 for b in BITS}; bytes_of["float"] = 4 * d
    uni = {o: agree_from(Mst[i], Cst[i], Fst[i], lstar) for i, o in enumerate(opts)}
    qpos = {L: np.flatnonzero(q_lang == L) for L in langs}
    rank = {o: (o if o != "float" else 32) for o in opts}

    def compose(plan, arm):
        idx = np.array([opts.index(plan[L]) for L in langs])
        div = np.array([divisor(plan[L], arm) for L in langs])
        m = Mst[idx, :, np.arange(len(langs))].T / div[None, :]
        c = Cst[idx, :, np.arange(len(langs))].T
        flv = Fst[idx[lstar], np.arange(nq)]
        return agree_from(m, c, flv, lstar), m

    def evaluate(plan, arm):
        if len(set(plan.values())) == 1 and arm == "raw":
            return uni[next(iter(plan.values()))], None
        return compose(plan, arm)

    ref = pd.read_parquet(os.path.join(src, "lang_results.parquet"))
    rows, mech, vmax = [], [], 0.0
    first_alloc = None
    for s in range(5):
        cal, test = splits_rv4(langs, qpos, s)
        for tau in TAUS:
            fid = {L: {b: float(uni[b][cal[L]].mean()) for b in BITS} for L in langs}
            alloc = {L: next((b for b in BITS if fid[L][b] >= tau), "float") for L in langs}
            mt = next((b for b in BITS if np.mean([fid[L][b] for L in langs]) >= tau), "float")
            ufa = next((b for b in BITS if all(fid[L][b] >= tau for L in langs)), "float")
            plans = {"allocated": alloc, "mean_tuned": {L: mt for L in langs}, "uniform_for_all": {L: ufa for L in langs}}
            if s == 0 and tau == 0.90:
                first_alloc = alloc
            for name, plan in plans.items():
                for arm in ARMS:
                    ag, m = evaluate(plan, arm)
                    for L in langs:
                        rows.append({"model": tag, "split": s, "tau": tau, "plan": name, "arm": arm, "lang": L,
                                     "budget": str(plan[L]), "bytes": bytes_of[plan[L]], "n_test": len(test[L]),
                                     "test_fidelity": float(ag[test[L]].mean())})
                    if name == "allocated" and m is not None:
                        tq = np.concatenate([test[L] for L in langs])
                        win = m[tq].argmax(1)
                        lost = ag[tq] < 1.0
                        b_win = np.array([rank[plan[langs[w]]] for w in win])
                        b_star = np.array([rank[plan[langs[l]]] for l in lstar[tq]])
                        mech.append({"model": tag, "split": s, "tau": tau, "arm": arm, "n_test": int(len(tq)),
                                     "n_lost": int(lost.sum()),
                                     "lost_to_other_language": int((lost & (win != lstar[tq])).sum()),
                                     "lost_to_higher_rate": int((lost & (b_win > b_star)).sum()),
                                     "lost_to_lower_rate": int((lost & (b_win < b_star)).sum())})
    D = pd.DataFrame(rows)
    rr = D[D.arm == "raw"].merge(ref, on=["model", "split", "tau", "plan", "lang"], suffixes=("", "_p4"))
    if len(rr) != len(ref):
        sys.exit(f"raw rows {len(rr)} do not match P4 rows {len(ref)}; stop")
    vmax = float(np.max(np.abs(rr.test_fidelity - rr.test_fidelity_p4)))
    if vmax > 1e-12 or (rr.budget != rr.budget_p4).any():
        sys.exit(f"raw arm differs from P4 (max |diff| {vmax}); stop")
    print(f"{tag}: raw arm reproduces P4 (max |diff| {vmax}) ({time.time() - t0:.0f}s)", flush=True)

    R5.gate(f"r5_l1 {tag} direct check")
    with np.load(os.path.join(EMB, tag, "belebele.npz")) as z:
        P, Q = z["P"], z["Q"]
    pick = np.sort(np.random.default_rng(0).choice(nq, 300, replace=False))
    Rm, scale = R4.rotation(d, 0), np.sqrt(d)
    Q300 = Q[pick].copy()
    del Q
    Qr = (Q300 @ Rm.T).astype(np.float32)
    ends = np.append(starts[1:], len(P))
    ms, cs, fs = [], [], []
    Sm = np.empty((len(pick), len(P)), np.float64)
    for o in opts:
        if o == "float":
            Sb = Q300 @ P.T
        else:
            lev, thr, _ = R4.levels(o)
            dec = np.empty(P.shape, np.float32)
            for a in range(0, len(P), 8192):
                dec[a:a + 8192] = (lev[np.searchsorted(thr, (P[a:a + 8192] @ Rm.T) * scale).astype(np.uint8)] / scale).astype(np.float32)
            Sb = Qr @ dec.T
            del dec
        m_, c_, f_ = block_stats(Sb, starts, top1[pick])
        ms.append(m_.astype(np.float64)); cs.append(c_); fs.append(f_)
        for j, (L, a0, a1) in enumerate(zip(langs, starts, ends)):
            if first_alloc[L] == o:
                Sm[:, a0:a1] = Sb[:, a0:a1].astype(np.float64) / divisor(o, "cal")
    del P
    tc = Sm == Sm.max(1, keepdims=True)
    direct = tc[np.arange(len(pick)), top1[pick]] / tc.sum(1)
    idx = np.array([opts.index(first_alloc[L]) for L in langs])
    div = np.array([divisor(first_alloc[L], "cal") for L in langs])
    Ms, Cs, Fs = np.stack(ms), np.stack(cs), np.stack(fs)
    composed = agree_from(Ms[idx, :, np.arange(len(langs))].T / div[None, :], Cs[idx, :, np.arange(len(langs))].T,
                          Fs[idx[lstar[pick]], np.arange(len(pick))], lstar[pick])
    comp = float(np.max(np.abs(direct - composed)))
    if comp != 0.0:
        sys.exit(f"cal composition differs from the direct computation by {comp}; stop")
    print(f"{tag}: cal composition equals the direct computation on 300 queries", flush=True)

    write_atomic_parquet(D, os.path.join(out, "lang_results.parquet"))
    write_atomic_parquet(pd.DataFrame(mech), os.path.join(out, "mechanism.parquet"))
    info = {"tag": tag, "d": d, "languages": len(langs), "queries": int(nq), "raw_vs_p4_max_abs_diff": vmax,
            "cal_direct_check_max_abs_diff": comp, "divisors": {str(b): {a: divisor(b, a) for a in ARMS} for b in BITS},
            "seconds": round(time.time() - t0), "written": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(done + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    os.replace(done + ".tmp", done)
    print(f"{tag}: L1 done ({time.time() - t0:.0f}s)")


def clopper_upper(k, n):
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))


def summary():
    md = os.path.join(OUT, "summary.md")
    if os.path.exists(md):
        print(f"{md} exists; not overwritten")
        return
    from scipy.stats import spearmanr
    D = pd.concat([pd.read_parquet(os.path.join(OUT, t, "lang_results.parquet")) for t in TAGS], ignore_index=True)
    M = pd.concat([pd.read_parquet(os.path.join(OUT, t, "mechanism.parquet")) for t in TAGS], ignore_index=True)
    D["k"] = np.round(D.test_fidelity * D.n_test).astype(int)
    D["violates"] = [clopper_upper(k, n) < tau for k, n, tau in zip(D.k, D.n_test, D.tau)]
    rows = []
    for (tag, tau), g in D.groupby(["model", "tau"]):
        al = g[g.plan == "allocated"]
        mem = g[g.arm == "raw"].groupby(["split", "plan"]).bytes.mean().unstack("plan")
        r = {"model": tag, "tau": tau, "alloc_over_mean_tuned": float((mem.allocated / mem.mean_tuned).median())}
        for arm in ARMS:
            a = al[al.arm == arm]
            per = a.groupby("split").agg(viol=("violates", "sum"), worst=("test_fidelity", "min"),
                                         below=("test_fidelity", lambda x, t=tau: int((x < t - 0.02).sum())))
            r[f"{arm}_violating_median"] = float(per.viol.median())
            r[f"{arm}_worst_fid_median"] = float(per.worst.median())
            r[f"{arm}_below_tau_minus_002_median"] = float(per.below.median())
        raw = al[al.arm == "raw"].copy()
        raw["bits"] = raw.budget.map(lambda b: 32 if b == "float" else int(b))
        rhos = [spearmanr(x.bits, x.test_fidelity).statistic for _, x in raw.groupby("split") if x.bits.nunique() > 1]
        r["raw_spearman_budget_fidelity_median"] = float(np.median(rhos)) if rhos else None
        mm = M[(M.model == tag) & (M.tau == tau)]
        for arm in ARMS:
            x = mm[mm.arm == arm]
            r[f"{arm}_lost_share"] = float(x.n_lost.sum() / x.n_test.sum())
            r[f"{arm}_lost_to_higher_rate_share"] = float(x.lost_to_higher_rate.sum() / max(x.n_lost.sum(), 1))
        r["cal_serves_every_language"] = bool(r["cal_violating_median"] == 0 and r["alloc_over_mean_tuned"] <= 1.25)
        r["raw_serves_every_language"] = bool(r["raw_violating_median"] == 0 and r["alloc_over_mean_tuned"] <= 1.25)
        r["unit_serves_every_language"] = bool(r["unit_violating_median"] == 0 and r["alloc_over_mean_tuned"] <= 1.25)
        rows.append(r)
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    n = int(S.cal_serves_every_language.sum())
    dec = {"rule": "R5-L1-D: cal arm, median over splits of violating languages = 0 and allocated memory <= 1.25 x mean-tuned, in >= 11 of 16 cells",
           "cells": int(len(S)), "cells_serving_cal": n, "cells_serving_raw": int(S.raw_serves_every_language.sum()),
           "cells_serving_unit": int(S.unit_serves_every_language.sum()), "supported": bool(n >= 11 and len(S) == 16),
           "written": datetime.datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(OUT, "decision.json") + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(dec, fh, indent=1)
    os.replace(os.path.join(OUT, "decision.json") + ".tmp", os.path.join(OUT, "decision.json"))
    lines = ["# R5-L1: one pooled index, rate-calibrated scores (Belebele)", "",
             f"Decision R5-L1-D: {n} of {len(S)} cells serve every language under rate calibration; supported: {dec['supported']}.", "",
             "Medians over splits 0-4; allocated plan; violating = Clopper-Pearson 95% interval of test fidelity entirely below tau (all 122 languages).", "",
             "| model | tau | memory / mean-tuned | violating: raw, unit, cal | worst fidelity: raw, unit, cal | below tau-0.02: raw, unit, cal | raw lost to a higher-rate block | Spearman budget vs raw fidelity |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in S.iterrows():
        lines.append(f"| {r.model} | {r.tau:.2f} | {r.alloc_over_mean_tuned:.2f} | {r.raw_violating_median:.0f}, {r.unit_violating_median:.0f}, {r.cal_violating_median:.0f} | "
                     f"{r.raw_worst_fid_median:.3f}, {r.unit_worst_fid_median:.3f}, {r.cal_worst_fid_median:.3f} | "
                     f"{r.raw_below_tau_minus_002_median:.0f}, {r.unit_below_tau_minus_002_median:.0f}, {r.cal_below_tau_minus_002_median:.0f} | "
                     f"{r.raw_lost_to_higher_rate_share:.2f} | {r.raw_spearman_budget_fidelity_median if r.raw_spearman_budget_fidelity_median is not None else float('nan'):.2f} |")
    with open(md + ".tmp", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(md + ".tmp", md)
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    summary() if "--summary" in sys.argv else run(sys.argv[1])
