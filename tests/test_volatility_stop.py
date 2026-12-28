"""Unit tests for VolatilityStopper (including exact match against MATH-500 saved probes)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.volatility_stop import VolatilityStopper, extract_last_boxed, normalize_answer


class TestVolatilityStopper(unittest.TestCase):
    def test_calm_problem_stops_early_logodds(self):
        stopper = VolatilityStopper(mode="logodds", tau=4.0, alpha=0.25, min_streak=2)
        # 0 flips -> threshold = 4.0; two high-confidence probes (~0.92 -> lo~2.44 each -> 4.88 >= 4.0)
        self.assertFalse(stopper.update("42", 0.92))
        self.assertTrue(stopper.update("42", 0.92))
        self.assertEqual(stopper.flips, 0)
        self.assertTrue(stopper.stopped)

    def test_oscillating_problem_raises_threshold(self):
        stopper = VolatilityStopper(mode="logodds", tau=4.0, alpha=0.5, min_streak=2)
        # 3 flips -> threshold = 4.0 * (1 + 0.5 * 3) = 10.0
        for ans in ("1", "2", "3", "4"):
            self.assertFalse(stopper.update(ans, 0.90))
        self.assertEqual(stopper.flips, 3)
        self.assertAlmostEqual(stopper.current_threshold, 10.0)
        # Two probes at 0.90 give ~4.39 < 10.0 -> should NOT stop prematurely
        self.assertFalse(stopper.update("4", 0.90))

    def test_blackbox_mode_needs_no_confidence(self):
        stopper = VolatilityStopper(mode="blackbox", k0=3, alpha=1.0)
        self.assertFalse(stopper.update("10"))
        self.assertFalse(stopper.update("20"))  # 1 flip -> threshold = 4
        self.assertEqual(stopper.flips, 1)
        self.assertFalse(stopper.update("20"))
        self.assertFalse(stopper.update("20"))
        self.assertTrue(stopper.update("20"))  # streak=4 >= 4

    def test_normalization_and_boxed(self):
        self.assertEqual(normalize_answer("\\dfrac{1}{2}"), normalize_answer("\\frac{1}{2}"))
        self.assertEqual(extract_last_boxed("So $\\boxed{\\frac{1}{2}}$."), "\\frac{1}{2}")

    def test_matches_math500_n500_saved_result(self):
        run_dir = ROOT / "results" / "math500_r1_1.5b_n500"
        if not (run_dir / "traces.jsonl").exists():
            self.skipTest("Local n=500 traces not present")
        with open(run_dir / "traces.jsonl") as f:
            traces = {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}
        with open(run_dir / "probes.jsonl") as f:
            probes = {r["id"]: r["probes"] for r in (json.loads(l) for l in f if l.strip())}
        ids = sorted(i for i in traces if i in probes)

        accs, toks = [], []
        for i in ids:
            stopper = VolatilityStopper(mode="logodds", tau=4.0, alpha=0.25, min_streak=2)
            stop_p = None
            for p in probes[i]:
                if stopper.update(p["ans"], p["conf"]):
                    stop_p = p
                    break
            if stop_p is None:
                accs.append(traces[i]["correct"])
                toks.append(traces[i]["n_think"])
            else:
                accs.append(stop_p["correct"])
                toks.append(stop_p["pos"])

        full_tok = sum(traces[i]["n_think"] for i in ids) / len(ids)
        acc = sum(accs) / len(accs)
        saved = 1.0 - (sum(toks) / len(toks)) / full_tok
        self.assertAlmostEqual(acc, 0.824, places=3)
        self.assertAlmostEqual(saved, 0.450, places=2)


if __name__ == "__main__":
    unittest.main()
