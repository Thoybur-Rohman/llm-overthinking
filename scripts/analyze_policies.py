"""Compare early-stopping policies (DEER, Dynasor, and Volatility-Adaptive)
on saved traces.jsonl + probes.jsonl, with 5-fold cross-validation."""
import json, math, random, re, sys
from pathlib import Path


def norm(s):
    s = re.sub(r"\s+", "", s or "")
    for a, b in [("\\left", ""), ("\\right", ""), ("dfrac", "frac"), ("tfrac", "frac"), ("^\\circ", ""), ("^{\\circ}", "")]:
        s = s.replace(a, b)
    return s.rstrip(".")


def load_run(run_dir):
    run_dir = Path(run_dir)
    traces = {r["id"]: r for r in (json.loads(l) for l in open(run_dir / "traces.jsonl") if l.strip())}
    probes = {r["id"]: r["probes"] for r in (json.loads(l) for l in open(run_dir / "probes.jsonl") if l.strip())}
    ids = sorted(i for i in traces if i in probes)
    return traces, probes, ids


def eval_on(traces, probes, id_list, fn):
    accs, toks = [], []
    for i in id_list:
        stop = fn(probes[i])
        if stop is None:
            accs.append(traces[i]["correct"]); toks.append(traces[i]["n_think"])
        else:
            accs.append(stop["correct"]); toks.append(stop["pos"])
    full_tok = sum(traces[i]["n_think"] for i in id_list) / len(id_list)
    full_acc = sum(traces[i]["correct"] for i in id_list) / len(id_list)
    acc = sum(accs) / len(accs)
    tok = sum(toks) / len(toks)
    return acc, acc - full_acc, 1.0 - tok / full_tok


def make_deer():
    return [(f"lam={l/100:.2f}", (lambda l: lambda ps: next((p for p in ps if p["ans"] is not None and p["conf"] >= l/100), None))(l)) for l in range(60, 100)]


def make_dynasor():
    def run(k):
        def fn(ps):
            streak, prev = 0, None
            for p in ps:
                na = norm(p["ans"]) if p["ans"] is not None else None
                if na is not None and na == prev:
                    streak += 1
                else:
                    streak, prev = (1, na) if na is not None else (0, None)
                if streak >= k:
                    return p
            return None
        return fn
    return [(f"K={k}", run(k)) for k in range(2, 16)]


def make_vol_blackbox():
    """Black-box volatility-adaptive stopping (no logprobs): streak >= k0 + alpha * flips."""
    def run(k0, alpha):
        def fn(ps):
            streak, prev, flips = 0, None, 0
            for p in ps:
                na = norm(p["ans"]) if p["ans"] is not None else None
                if na is not None and na == prev:
                    streak += 1
                elif na is not None:
                    if prev is not None:
                        flips += 1
                    streak, prev = 1, na
                else:
                    streak, prev = 0, None
                if streak >= k0 + alpha * flips:
                    return p
            return None
        return fn
    return [(f"k0={k0},a={a}", run(k0, a)) for k0 in range(2, 9) for a in [0.5, 1.0, 1.5, 2.0, 3.0]]


def make_vol_logodds():
    """White-box volatility-penalized cumulative log-odds."""
    def run(tau, alpha):
        def fn(ps):
            streak, score, prev, flips = 0, 0.0, None, 0
            for p in ps:
                na = norm(p["ans"]) if p["ans"] is not None else None
                c = min(max(p["conf"], 0.01), 0.999)
                lo = max(math.log(c / (1 - c)), 0.0)
                if na is not None and na == prev:
                    streak += 1; score += lo
                elif na is not None:
                    if prev is not None:
                        flips += 1
                    streak, score, prev = 1, lo, na
                else:
                    streak, score, prev = 0, 0.0, None
                if streak >= 2 and score >= tau * (1.0 + alpha * flips):
                    return p
            return None
        return fn
    return [(f"tau={t},a={a}", run(t, a)) for t in range(3, 15) for a in [0.25, 0.5, 0.75, 1.0, 1.5]]


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else "results/run1"
    traces, probes, ids = load_run(run_dir)
    full_acc = sum(traces[i]["correct"] for i in ids) / len(ids)
    full_tok = sum(traces[i]["n_think"] for i in ids) / len(ids)
    print(f"Run: {run_dir} | N={len(ids)} | Full acc={full_acc:.1%} | Avg think tokens={full_tok:.0f}\n")

    families = [
        ("DEER (conf only)", make_deer()),
        ("Dynasor (K agree)", make_dynasor()),
        ("Black-Box Volatility (ours)", make_vol_blackbox()),
        ("Volatility Log-Odds (ours)", make_vol_logodds()),
    ]

    print("=== Best tokens saved at >= full accuracy (and >= full + 1%) ===")
    for name, pols in families:
        res = [(eval_on(traces, probes, ids, fn), lbl) for lbl, fn in pols]
        b0 = max([r for r in res if r[0][1] >= -1e-9], key=lambda r: r[0][2], default=None)
        b1 = max([r for r in res if r[0][1] >= 0.01 - 1e-9], key=lambda r: r[0][2], default=None)
        s0 = f"{b0[0][2]:5.1%} ({b0[1]})" if b0 else "   none"
        s1 = f"{b1[0][2]:5.1%} ({b1[1]})" if b1 else "   none"
        print(f"  {name:30s} | >=full: {s0:22s} | >=full+1%: {s1}")

    print("\n=== 5-Fold Cross-Validation (tune on 80%, test on held-out 20%) ===")
    rng = random.Random(42)
    shuf = ids[:]
    rng.shuffle(shuf)
    folds = [shuf[k::5] for k in range(5)]
    for name, pols in families:
        test_accs, test_drops, test_saved = [], [], []
        for k in range(5):
            test_ids = folds[k]
            train_ids = [i for j in range(5) if j != k for i in folds[j]]
            train_res = [(eval_on(traces, probes, train_ids, fn), fn) for _, fn in pols]
            ok = [r for r in train_res if r[0][1] >= 0.0] or [max(train_res, key=lambda r: (r[0][1], r[0][2]))]
            best_fn = max(ok, key=lambda r: r[0][2])[1]
            a, d, s = eval_on(traces, probes, test_ids, best_fn)
            test_accs.append(a); test_drops.append(d); test_saved.append(s)
        print(f"  {name:30s} | CV acc: {sum(test_accs)/5:5.1%} ({sum(test_drops)/5:+5.1%}) | CV saved: {sum(test_saved)/5:5.1%}")


if __name__ == "__main__":
    main()
