"""Run paper ablations on saved traces.jsonl + probes.jsonl (stdlib only):
1. Volatility penalty ablation: alpha = 0 (plain cumulative log-odds) vs alpha > 0
2. Difficulty-stratified savings & flip rescue (Levels 1-5)
3. Probe-interval sensitivity: stride 1 (256 tok), stride 2 (512 tok), stride 4 (1024 tok)
"""
import json, math, random, re, sys
from collections import defaultdict
from pathlib import Path


def norm(s):
    s = re.sub(r"\s+", "", s or "")
    for a, b in (("\\left", ""), ("\\right", ""), ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", "")):
        s = s.replace(a, b)
    return s.rstrip(".")


def load_run(run_dir):
    run_dir = Path(run_dir)
    with open(run_dir / "traces.jsonl") as f:
        traces = {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}
    with open(run_dir / "probes.jsonl") as f:
        probes = {r["id"]: r["probes"] for r in (json.loads(l) for l in f if l.strip())}
    ids = sorted(i for i in traces if i in probes)
    return traces, probes, ids


def subsample_probes(ps, stride):
    if stride == 1 or len(ps) <= 1:
        return ps
    sub = ps[stride - 1 :: stride]
    if not sub or sub[-1]["pos"] != ps[-1]["pos"]:
        sub = list(sub) + [ps[-1]]
    return sub


def make_vol_logodds_fn(tau, alpha, min_streak=2):
    def fn(ps):
        streak, score, prev, flips = 0, 0.0, None, 0
        for p in ps:
            na = norm(p["ans"]) if p["ans"] is not None else None
            c = min(max(p["conf"], 0.01), 0.999)
            lo = max(math.log(c / (1.0 - c)), 0.0)
            if na is not None and na == prev:
                streak += 1; score += lo
            elif na is not None:
                if prev is not None:
                    flips += 1
                streak, score, prev = 1, lo, na
            else:
                streak, score, prev = 0, 0.0, None
            if streak >= min_streak and score >= tau * (1.0 + alpha * flips):
                return p
        return None
    return fn


def eval_policy(traces, probes, id_list, fn, stride=1):
    accs, toks, n_probes_used = [], [], []
    for i in id_list:
        ps = subsample_probes(probes[i], stride)
        stop = fn(ps)
        if stop is None:
            accs.append(traces[i]["correct"])
            toks.append(traces[i]["n_think"])
            n_probes_used.append(len(ps))
        else:
            accs.append(stop["correct"])
            toks.append(stop["pos"])
            idx = next(k for k, p in enumerate(ps) if p["pos"] == stop["pos"]) + 1
            n_probes_used.append(idx)
    full_acc = sum(traces[i]["correct"] for i in id_list) / len(id_list)
    full_tok = sum(traces[i]["n_think"] for i in id_list) / len(id_list)
    acc = sum(accs) / len(accs)
    tok = sum(toks) / len(toks)
    return {
        "accuracy": acc,
        "acc_change": acc - full_acc,
        "avg_tokens": tok,
        "tokens_saved": 1.0 - tok / full_tok,
        "avg_probes": sum(n_probes_used) / len(n_probes_used),
    }


def cv_eval(traces, probes, ids, alphas, stride=1):
    rng = random.Random(42)
    shuf = ids[:]
    rng.shuffle(shuf)
    folds = [shuf[k::5] for k in range(5)]
    pols = [(t, a, make_vol_logodds_fn(t, a)) for t in range(2, 16) for a in alphas]
    ta, td, ts, tp = [], [], [], []
    for k in range(5):
        test_ids = folds[k]
        train_ids = [i for j in range(5) if j != k for i in folds[j]]
        tr = [(eval_policy(traces, probes, train_ids, fn, stride), fn) for _, _, fn in pols]
        ok = [r for r in tr if r[0]["acc_change"] >= 0.0] or [max(tr, key=lambda r: (r[0]["acc_change"], r[0]["tokens_saved"]))]
        best_fn = max(ok, key=lambda r: r[0]["tokens_saved"])[1]
        m = eval_policy(traces, probes, test_ids, best_fn, stride)
        ta.append(m["accuracy"]); td.append(m["acc_change"]); ts.append(m["tokens_saved"]); tp.append(m["avg_probes"])
    return {
        "cv_accuracy": sum(ta) / 5,
        "cv_acc_change": sum(td) / 5,
        "cv_tokens_saved": sum(ts) / 5,
        "cv_avg_probes": sum(tp) / 5,
    }


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "results/math500_r1_1.5b_n500"
    out_json = sys.argv[2] if len(sys.argv) > 2 else "assets/math500_r1_1.5b_n500_ablations.json"
    traces, probes, ids = load_run(run_dir)
    full_acc = sum(traces[i]["correct"] for i in ids) / len(ids)
    full_tok = sum(traces[i]["n_think"] for i in ids) / len(ids)

    # 1. Volatility ablation: alpha=0 vs alpha>0
    print("=== 1. Volatility Penalty Ablation (alpha=0 vs alpha>0) ===")
    no_vol_cv = cv_eval(traces, probes, ids, alphas=[0.0], stride=1)
    with_vol_cv = cv_eval(traces, probes, ids, alphas=[0.25, 0.5, 0.75, 1.0, 1.5], stride=1)
    no_vol_best = max(
        [eval_policy(traces, probes, ids, make_vol_logodds_fn(t, 0.0)) for t in range(2, 20)],
        key=lambda m: m["tokens_saved"] if m["acc_change"] >= -1e-9 else -1,
    )
    with_vol_best = eval_policy(traces, probes, ids, make_vol_logodds_fn(4, 0.25))
    print(f"  Without volatility (alpha=0):  best >=full={no_vol_best['tokens_saved']:.1%} (acc={no_vol_best['accuracy']:.1%}) | "
          f"5-fold CV: acc={no_vol_cv['cv_accuracy']:.1%} ({no_vol_cv['cv_acc_change']:+.1%}), saved={no_vol_cv['cv_tokens_saved']:.1%}")
    print(f"  With volatility (alpha>0):     best >=full={with_vol_best['tokens_saved']:.1%} (acc={with_vol_best['accuracy']:.1%}) | "
          f"5-fold CV: acc={with_vol_cv['cv_accuracy']:.1%} ({with_vol_cv['cv_acc_change']:+.1%}), saved={with_vol_cv['cv_tokens_saved']:.1%}")

    # 2. Difficulty-stratified breakdown at operating point (tau=4, alpha=0.25)
    print("\n=== 2. Difficulty-Stratified Performance (tau=4, alpha=0.25) ===")
    fn_op = make_vol_logodds_fn(4, 0.25)
    by_lvl = defaultdict(list)
    for i in ids:
        by_lvl[traces[i]["level"]].append(i)
    lvl_stats = {}
    for lvl in sorted(by_lvl):
        g = by_lvl[lvl]
        m = eval_policy(traces, probes, g, fn_op)
        fa = sum(traces[i]["correct"] for i in g) / len(g)
        ft = sum(traces[i]["n_think"] for i in g) / len(g)
        # count rescued flips vs newly hurt
        rescued, hurt = 0, 0
        for i in g:
            stop = fn_op(probes[i])
            if stop is not None:
                if not traces[i]["correct"] and stop["correct"]:
                    rescued += 1
                elif traces[i]["correct"] and not stop["correct"]:
                    hurt += 1
        lvl_stats[int(lvl)] = {
            "n": len(g), "full_acc": fa, "stop_acc": m["accuracy"], "acc_change": m["acc_change"],
            "full_tokens": ft, "stop_tokens": m["avg_tokens"], "tokens_saved": m["tokens_saved"],
            "rescued": rescued, "hurt": hurt,
        }
        print(f"  L{lvl} (n={len(g):3d}): acc {fa:5.1%} -> {m['accuracy']:5.1%} ({m['acc_change']:+5.1%}) | "
              f"tok {ft:5.0f} -> {m['avg_tokens']:5.0f} (saved {m['tokens_saved']:5.1%}) | rescued={rescued}, hurt={hurt}")

    # 3. Probe-interval sensitivity (256 vs 512 vs 1024 tokens)
    print("\n=== 3. Probe-Interval Sensitivity (5-Fold CV) ===")
    interval_stats = {}
    for stride in (1, 2, 4):
        tok_interval = 256 * stride
        cv = cv_eval(traces, probes, ids, alphas=[0.25, 0.5, 0.75, 1.0, 1.5], stride=stride)
        interval_stats[tok_interval] = cv
        print(f"  Every {tok_interval:4d} tokens: CV acc={cv['cv_accuracy']:.1%} ({cv['cv_acc_change']:+.1%}) | "
              f"CV saved={cv['cv_tokens_saved']:.1%} | avg probes/problem={cv['cv_avg_probes']:.1f}")

    summary = {
        "n": len(ids), "full_acc": full_acc, "full_tokens": full_tok,
        "volatility_ablation": {"no_vol_cv": no_vol_cv, "with_vol_cv": with_vol_cv,
                                "no_vol_best": no_vol_best, "with_vol_best": with_vol_best},
        "by_level": lvl_stats,
        "by_probe_interval": interval_stats,
    }
    Path(out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved ablation summary to {out_json}")


if __name__ == "__main__":
    main()
