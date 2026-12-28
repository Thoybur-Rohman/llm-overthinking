# llm-overthinking

**Volatility-Penalized Early Stopping for Reasoning LLMs: cut 43.9% of thinking tokens on MATH-500 with zero accuracy loss.**

Reasoning models (DeepSeek-R1, Qwen3, o-series) often find the right answer early, then keep "thinking" for thousands of extra tokens—wasting compute and occasionally talking themselves *out* of a correct answer ("overthinking flips").

This repository measures that waste across full benchmarks and introduces **Volatility-Penalized Log-Odds Stopping**, a training-free early-stopping rule that accumulates log-odds confidence across agreeing intermediate answers while raising the stopping threshold whenever the model oscillates (`flips`).

---

## Main Results — Full MATH-500 (`n = 500`, `DeepSeek-R1-Distill-Qwen-1.5B`)

![Full MATH-500 Pareto Frontier](assets/math500_r1_1.5b_n500_pareto.png)

### Key findings
- **56.9% of thinking tokens are unnecessary** on solved problems (avg full trace: `4,052` tokens; oracle upper bound: `50.4%` savings at `88.0%` accuracy).
- **6.8% overthinking flips (34 / 500 problems):** the model already had the right answer mid-thought, then either timed out at the 12k token cap (27 problems) or changed to a wrong answer (7 problems).
- **Our method (`Volatility Log-Odds`)** reaches **87% of the Oracle's maximum possible token savings (`43.9%` vs `50.4%`)** with **0.0% accuracy loss** on 5-fold cross-validation—beating **Dynasor by +8.5 percentage points** and **DEER by +23.3 percentage points**.

### 5-Fold Cross-Validation & Full-Set Comparison (`N = 500`)

| Method | Needs logprobs? | Saved at ≥ full acc (`82.2%`) | Saved at ≥ full + 1% (`83.2%`) | 5-Fold CV Accuracy | 5-Fold CV Tokens Saved |
|---|---:|---:|---:|---:|---:|
| Full thinking (baseline) | — | 0.0% | — | 82.2% | 0.0% |
| DEER (confidence only) | Yes | 20.8% | 17.5% | 82.2% (+0.0%) | 20.6% |
| Dynasor (fixed `K` streak) | No | 37.1% | 25.6% | 82.2% (+0.0%) | 35.4% |
| Black-Box Volatility (ours) | No | 35.3% | 20.7% | **82.6% (+0.4%)** | 30.2% |
| **Volatility Log-Odds (ours)** | Yes | **45.0%** | **34.1%** | **82.2% (+0.0%)** | **43.9%** |
| *Oracle (stop at first right)* | *—* | *50.4% (88.0% acc)* | *—* | *—* | *—* |

### Method: Volatility-Penalized Log-Odds
At each periodic probe (every 256 thinking tokens), extract the forced answer $a_t$ and its token confidence $c_t$:
1. Track the current streak of identical answers $a_t$ and accumulate positive log-odds evidence: $S = \sum \max\!\big(\log\frac{c_t}{1-c_t},\, 0\big)$.
2. Track **volatility** (`flips`): how many times the intermediate answer changed prior to the current streak.
3. Stop early once `streak >= 2` and:
   $$S \ge \tau \cdot (1 + \alpha \cdot \text{flips})$$

Calm, easy problems (`0–1` flips) exit quickly; hard, oscillating problems (`3–5+` flips) automatically demand stronger evidence before stopping.

---

## Quick Start

### 1. Use `VolatilityStopper` in your own Python code
```python
from src.volatility_stop import VolatilityStopper, VLLMVolatilityGenerator

# Standalone state machine (works with any inference backend or API)
stopper = VolatilityStopper(mode="logodds", tau=4.0, alpha=0.25)
for answer, conf in probe_stream:
    if stopper.update(answer, conf):
        break

# Or live early stopping on vLLM (with automatic prefix caching)
gen = VLLMVolatilityGenerator(llm, probe_every=256, stopper_kwargs={"tau": 4.0, "alpha": 0.25})
result = gen.generate("Find the sum of all integers x such that x^2 < 50.")
print(result["answer"], result["think_tokens"], result["elapsed_s"])
```

### 2. Reproduce on Google Colab (Free T4 GPU)
Open directly in Colab:
[Open 01_measure_overthinking.ipynb in Colab](https://colab.research.google.com/github/Thoybur-Rohman/llm-overthinking/blob/main/notebooks/01_measure_overthinking.ipynb)

1. **Runtime → Change runtime type → T4 GPU**
2. **Runtime → Run all** (saves progress to Google Drive every 50 problems)

To reproduce the 5-fold CV comparison locally on saved traces:
```bash
python3 scripts/analyze_policies.py results/math500_r1_1.5b_n500
```

## Roadmap
- [x] **Week 1:** Measurement pipeline + initial 100-problem pilot on MATH-500
- [x] **Week 2:** Full MATH-500 (`n = 500`) run on `DeepSeek-R1-Distill-Qwen-1.5B` + Volatility-Penalized Log-Odds vs DEER & Dynasor
- [x] **Live library:** `src/volatility_stop.py` (`VolatilityStopper` + `VLLMVolatilityGenerator`) with unit tests
- [ ] **Week 3:** Generalization runs — `Qwen/Qwen3-1.7B` on MATH-500 (in progress) + `GSM8K` (500 problems)
- [ ] **Week 4:** Wall-clock latency benchmark + arXiv paper & release

## Structure
```
src/volatility_stop.py                    # Live early-stopping library (state machine + vLLM wrapper)
tests/test_volatility_stop.py             # Unit tests (verified against full MATH-500 probes)
notebooks/01_measure_overthinking.ipynb   # Colab/Kaggle notebook: traces + probes + Pareto & 5-fold CV
scripts/analyze_policies.py               # Local benchmark script
assets/math500_r1_1.5b_n500_pareto.png    # Full MATH-500 Pareto frontier (n=500)
assets/math500_r1_1.5b_n500_cv_summary.csv
assets/math500_r1_1.5b_n500_policy_sweep.csv
```
