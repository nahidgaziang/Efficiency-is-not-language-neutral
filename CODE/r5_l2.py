import os, sys, time, json, datetime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import EMB, RESULTS, tie_aware_recall
import numpy as np
import pandas as pd
import faiss
import psutil
import compressors as Cmp
import r4_common as R4
import r5_common as R5

R5.below_normal()
faiss.omp_set_num_threads(int(os.environ.get("AUDIT_THREADS", "10")))
TOL = 1e-9
EN = "eng_Latn"


def arg(k, default):
    return sys.argv[sys.argv.index(k) + 1] if k in sys.argv else default


def peak_gb():
    m = psutil.Process().memory_info()
    return round(getattr(m, "peak_wset", m.rss) / 2 ** 30, 3)


def write_parquet(df, path):
    df.to_parquet(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)


def main():
    tag = sys.argv[1]
    max_units = int(arg("--max-units", "0"))
    if os.environ.get("AUDIT_THREADS") != "4":
        sys.exit("set AUDIT_THREADS=4 (the value of the stored results)")
    out = os.path.join(RESULTS, "r5", "l2", tag)
    udir = os.path.join(out, "units")
    os.makedirs(udir, exist_ok=True)
    done_file = os.path.join(out, "l2_done.json")
    if os.path.exists(done_file):
        print(f"{done_file} exists; nothing to do")
        return
    R5.gate(f"r5_l2 {tag} start")
    if tag == "qwen3e4b_ep":
        R4.big_memory_slot(f"r5_l2 {tag}")
    t0 = time.time()
    with np.load(os.path.join(EMB, tag, "belebele.npz")) as z:
        P, Q, p_lang, p_id, q_lang, q_pid = (z[k] for k in ("P", "Q", "p_lang", "p_id", "q_lang", "q_pid"))
    dim = P.shape[1]
    langs = sorted(set(q_lang.tolist()))
    pe = np.flatnonzero(p_lang == EN)
    PE = P[pe]
    pos = {p: i for i, p in enumerate(p_id[pe].tolist())}
    qidx = {L: np.flatnonzero(q_lang == L) for L in langs}
    gold = {L: np.array([pos[p] for p in q_pid[qidx[L]]]) for L in langs}
    clusters = {L: q_pid[qidx[L]].astype(str) for L in langs}

    small = tag == "qwen3e4b_ep"
    seeds3 = [0, 1] if small else [0, 1, 2]
    plan = [("int8_deq", dim, 0), ("bin_gc", dim // 8, 0)]
    plan += [("tq", dim * b // 8, s) for s in seeds3 for b in (1, 2, 3, 4)]
    plan += [("pq", B, s) for s in seeds3 for B in (16, 32)]
    plan += [("opq", 16, s) for s in ([0] if small else [0, 1])]

    def upath(fam, budget, seed):
        return os.path.join(udir, f"{fam}_{int(budget)}_{int(seed)}.parquet")

    stored_dirs = [os.path.join(RESULTS, "belebele", t, "per_query") for t in (tag, f"{tag}_d5", f"{tag}_allseeds")] + \
                  [os.path.join(RESULTS, "modernq", t, "belebele", "per_query") for t in (tag, f"{tag}_d5", f"{tag}_allseeds")]

    def stored_en(fam, budget, seed):
        names = [f"{fam}_{int(budget)}_{int(seed)}"]
        if fam == "tq":
            b = int(budget) * 8 // dim
            names = [f"tq{b}_{int(budget)}_{int(seed)}"]
            g = os.path.join(RESULTS, "r4", "p1", tag, "units", f"tq_{int(budget)}_{int(seed)}.parquet")
            if os.path.exists(g):
                st = pd.read_parquet(g, columns=["lang", "qid", "R1"])
                return st[st.lang == EN].sort_values("qid").R1.to_numpy(), g
        for dd in stored_dirs:
            for n in names:
                f = os.path.join(dd, f"{n}.parquet")
                if os.path.exists(f):
                    st = pd.read_parquet(f, columns=["lang", "q", "R1"])
                    return st[st.lang == EN].sort_values("q").R1.to_numpy(), f
        return None, None

    def log_check(rec):
        rec.update(time=datetime.datetime.now().isoformat(timespec="seconds"), peak_gb=peak_gb())
        with open(os.path.join(out, "checks.jsonl"), "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

    def finish(fam, budget, seed, frames, r1_en, t1):
        ref, ref_file = stored_en(fam, budget, seed) if fam != "exact" else stored_en("exact", 0, 0)
        md = float(np.max(np.abs(r1_en - ref))) if ref is not None else None
        name = f"{fam}_{int(budget)}_{int(seed)}"
        if md is not None and md > TOL:
            sys.exit(f"{name}: English R@1 differs from {ref_file} by {md}; stop")
        path = os.path.join(out, "exact.parquet") if fam == "exact" else upath(fam, budget, seed)
        write_parquet(pd.concat(frames, ignore_index=True), path)
        log_check({"unit": name, "stored": ref_file, "max_abs_diff_english": md, "seconds": round(time.time() - t1, 1)})
        print(f"  {name} written, English check {md if md is not None else 'no stored file'} "
              f"({time.time() - t0:.0f}s, peak {peak_gb()} GB)", flush=True)

    top1 = {}
    t1 = time.time()
    frames, r1_en = [], None
    for L in langs:
        S = Q[qidx[L]] @ PE.T
        top1[L] = S.argmax(1)
        r1 = tie_aware_recall(S, gold[L], 1)
        srt = np.sort(S, 1)
        frames.append(pd.DataFrame({"lang": L, "qid": np.arange(len(r1)), "cluster": clusters[L], "R1": r1,
                                    "gap": srt[:, -1] - srt[:, -2]}))
        if L == EN:
            r1_en = r1
    if not os.path.exists(os.path.join(out, "exact.parquet")):
        finish("exact", 0, 0, frames, r1_en, t1)
    del frames
    print(f"{tag}: d={dim}, {len(langs)} query languages, {len(pe)} English passages; {len(plan)} units planned "
          f"({sum(os.path.exists(upath(*u)) for u in plan)} present)", flush=True)

    written = 0
    samples = {}

    def sample(seed):
        if seed not in samples:
            samples.clear()
            rng = np.random.default_rng(seed)
            tr = rng.choice(len(P), size=min(40000, len(P)), replace=False)
            samples[seed] = P[tr]
        return samples[seed]

    for fam, budget, seed in plan:
        if os.path.exists(upath(fam, budget, seed)):
            continue
        if max_units and written >= max_units:
            break
        R5.gate(f"r5_l2 {tag} {fam}_{budget}_{seed}")
        t1 = time.time()
        frames, r1_en = [], None
        if fam == "tq":
            b = budget * 8 // dim
            Rm, scale = R4.rotation(dim, seed), np.sqrt(dim)
            lev, thr, _ = R4.levels(b)
            Y = (PE @ Rm.T) * scale
            dec = (lev[np.searchsorted(thr, Y).astype(np.uint8)] / scale).astype(np.float32)
            score = lambda L: (Q[qidx[L]] @ Rm.T).astype(np.float32) @ dec.T
        elif fam in ("pq", "opq"):
            T = sample(seed)
            if fam == "opq":
                ck = os.path.join(out, "opq_ckpt", f"opq_{budget}_{seed}.npz")
                os.makedirs(os.path.dirname(ck), exist_ok=True)
                f = Cmp.fit_pq(T, budget, opq=True, seed=seed, opq_ckpt=ck)
            else:
                f = Cmp.fit_pq(T, budget, seed=seed)
            dec = f(PE)
            score = lambda L: Q[qidx[L]] @ dec.T
        elif fam == "int8_deq":
            i8s, i8d = Cmp.fit_int8(sample(0))
            dec = i8d(PE)
            score = lambda L: Q[qidx[L]] @ dec.T
        elif fam == "bin_gc":
            mu_g = sample(0).mean(0)
            pa = Cmp.sign(PE, mu_g)
            score = lambda L: Cmp.sign(Q[qidx[L]], mu_g) @ pa.T
        for L in langs:
            S = score(L)
            r1 = tie_aware_recall(S, gold[L], 1)
            frames.append(pd.DataFrame({"lang": L, "qid": np.arange(len(r1)), "cluster": clusters[L], "R1": r1,
                                        "loss": 1.0 - tie_aware_recall(S, top1[L], 1)}))
            if L == EN:
                r1_en = r1
        finish(fam, budget, seed, frames, r1_en, t1)
        if fam == "opq":
            ck = os.path.join(out, "opq_ckpt", f"opq_{budget}_{seed}.npz")
            if os.path.exists(ck):
                os.remove(ck)
        written += 1
    if all(os.path.exists(upath(*u)) for u in plan):
        info = {"tag": tag, "d": dim, "units": len(plan), "query_languages": len(langs), "english_passages": int(len(pe)),
                "seconds_this_run": round(time.time() - t0), "written": datetime.datetime.now().isoformat(timespec="seconds")}
        with open(done_file + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(info, fh, indent=1)
        os.replace(done_file + ".tmp", done_file)
        print(f"{tag}: L2 done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
