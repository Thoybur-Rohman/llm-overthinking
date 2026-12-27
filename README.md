# llm-overthinking

**Volatility-Adaptive Early Stopping for Reasoning LLMs: cut ~40% of thinking tokens with zero accuracy loss and no logprobs.**

Reasoning models (DeepSeek-R1, Qwen3, o-series) often find the right answer early, then keep "thinking" for thousands of extra tokens—wasting compute and occasionally talking themselves *out* of a correct answer ("overthinking flips").

This repository measures that waste and introduces **Volatility-Adaptive Early Stopping**, a training-free, black-box stopping rule that adapts to how often the model changes its mind during reasoning.

---

## Key Results (Preliminary — MATH-500, n=100, DeepSeek-R1-Distill-Qwen-1.5B)

![Week 1 Overthinking Results](assets/week1_results.png)

- **62.4% of thinking tokens are unnecessary** on solved problems (80% wasted on Level 1 problems).
- **4% overthinking flips:** the model had the right answer mid-thought, then either timed out at the 12k token cap or changed to a wrong answer.
- **Core idea (Volatility-Adaptive Stopping):** Track how many times the model changed its intermediate answer (`flips`) before the current agreeing streak. Calm problems (`0–1` flips) stop early; oscillating problems (`3–5+` flips) automatically require a longer agreeing streak: `streak >= k₀ + α · flips`.

| Method | Needs logprobs? | Saved at ≥88% acc (+1% above full) | 5-Fold CV Accuracy | 5-Fold CV Tokens Saved |
|---|---:|---:|---:|---:|
| Full thinking (baseline) | — | 0.0% (87.0% acc) | 87.0% | 0.0% |
| DEER (confidence only) | Yes | — | 84.0% (-3.0%) | 9.7% |
| Dynasor (fixed `K` streak) | No | 20.1% | 86.0% (-1.0%) | 38.8% |
| **Volatility Log-Odds (ours)** | Yes | **39.3%** | 85.0% (-2.0%) | **43.5%** |
| **Black-Box Volatility (ours)** | **No** | **34.9%** | **87.0% (+0.0%)** | **39.3%** |

---

## Quick Start (Free on Google Colab)
1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → `notebooks/01_measure_overthinking.ipynb`
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all** (saves progress to Google Drive so it resumes if disconnected)

To reproduce the policy comparison locally on saved traces:
```bash
python3 scripts/analyze_policies.py results/run1
```

## Roadmap
- [x] **Week 1:** Measurement pipeline + initial 100-problem run on MATH-500 (`DeepSeek-R1-Distill-Qwen-1.5B`)
- [x] **Week 2 (in progress):** Baseline comparisons (DEER, Dynasor) + Volatility-Adaptive Early Stopping
- [ ] **Week 3:** Scale to full MATH-500 (500 problems) + GSM8K + second model (`Qwen3-1.7B` / `R1-Distill-7B`)
- [ ] **Week 4:** Final plots, write-up, and paper release

## Structure
```
notebooks/01_measure_overthinking.ipynb   # Colab/Kaggle notebook: traces + probes + analysis
scripts/analyze_policies.py               # Local benchmark: DEER vs Dynasor vs Volatility-Adaptive (5-fold CV)
assets/week1_results.png                  # Preliminary plots (n=100)
assets/early_stop_sweep.csv               # Baseline sweep results
```
