# llm-overthinking

**Sequential Log-Odds Accumulation (SLOA) for Reasoning LLMs: cut 48.6% of thinking tokens on MATH-500 while *improving* accuracy (+0.4%).**

Reasoning models (DeepSeek-R1, Qwen3, o-series) often find the right answer early, then keep "thinking" for thousands of extra tokens—wasting compute and occasionally talking themselves *out* of a correct answer ("overthinking flips").

This repository measures that waste across full benchmarks, introduces **Sequential Log-Odds Accumulation (SLOA)** (with optional volatility damping), includes a **live vLLM early-stopping library**, and contains our **4-page LaTeX paper draft** (`paper/main.tex`).

---

## Main Results — Full MATH-500 (`n = 500`, `DeepSeek-R1-Distill-Qwen-1.5B`)

![Full MATH-500 Pareto Frontier](assets/math500_r1_1.5b_n500_pareto.png)

### Key findings
- **56.9% of thinking tokens are unnecessary** on solved problems (avg full trace: `4,052` tokens; oracle upper bound: `50.4%` savings at `88.0%` accuracy).
- **6.8% overthinking flips (34 / 500 problems):** the model already had the right answer mid-thought, then either timed out at the 12k token cap (27 problems) or changed to a wrong answer (7 problems).
- **SLOA (`α = 0`, single hyperparameter `τ`)** reaches **96% of the Oracle's maximum possible token savings (`48.6%` vs `50.4%`)** while **improving accuracy to `82.6%` (+0.4%)** on 5-fold cross-validation—beating **Dynasor by +13.2 pts** and **DEER by +28.0 pts**.
- **Low probe overhead:** Probing only once every **512 tokens** (~5 probes/problem) still saves **39.6%** of thinking tokens at **83.0% accuracy (+0.8% above full thinking)**.

### 5-Fold Cross-Validation Comparison Across 2 Models & 2 Benchmarks (`1,500` Full Traces)

| Benchmark & Model (`N = 500` each) | Method | 5-Fold CV Accuracy | 5-Fold CV Tokens Saved | Best Saved at ≥ Full Acc |
|---|---|---:|---:|---:|
| **MATH-500** (`DeepSeek-R1-1.5B`) | Full thinking | 82.2% (+0.0%) | 0.0% | 0.0% |
| *(avg 4,052 tok, 6.8% flips)* | DEER (conf only) | 82.2% (+0.0%) | 20.6% | 20.8% |
| | Dynasor (fixed `K`) | 82.2% (+0.0%) | 35.4% | 37.1% |
| | **SLOA (`α = 0`, ours)** | **82.6% (+0.4%)** | **48.6%** | **48.6%** |
| **GSM8K** (`DeepSeek-R1-1.5B`) | Full thinking | 85.0% (+0.0%) | 0.0% | 0.0% |
| *(avg 1,995 tok, 4.2% flips)* | DEER (conf only) | 85.2% (+0.2%) | 8.4% | 8.1% |
| | Dynasor (fixed `K`) | 85.0% (+0.0%) | 32.6% | 37.1% |
| | **SLOA (`α = 0`, ours)** | **85.0% (+0.0%)** | **38.1%** | **40.1%** |
| **MATH-500** (`Qwen3-1.7B`) | Full thinking | 85.2% (+0.0%) | 0.0% | 0.0% |
| *(avg 4,446 tok)* | DEER (conf only) | 83.0% (-2.2%) | 10.4% | — |
| | Dynasor (fixed `K`) | 84.8% (-0.4%) | 24.9% | 24.0% |
| | **SLOA (`α = 0`, ours)** | **84.8% (-0.4%)** | **27.2%** | **29.0%** |
| | **SLOA capped@0.95 (ours)** | **85.0% (-0.2%)** | **25.8%** | **26.3%** |

#### Cross-Model Calibration Finding
Why does DeepSeek-R1 yield 48.6% savings while Qwen3-1.7B yields 27–29%? Measuring intermediate probe calibration across all ~17,000 MATH-500 probes reveals that **Qwen3-1.7B is nearly 3× more overconfident on wrong intermediate probes** (`14.4%` of wrong probes have confidence `> 0.95` vs. only `5.1%` for DeepSeek-R1; mean wrong-probe confidence `0.787` vs. `0.655`). Overconfidence collapses single-probe DEER (-2.2% accuracy), while SLOA adapts via a higher cumulative evidence threshold (`τ = 20` vs. `τ = 5–8`) and beats both DEER and Dynasor on all 3 model/dataset combinations.

### Live End-to-End Wall-Clock Latency Benchmark (`N = 50` MATH-500, vLLM + Prefix Caching)
Measured sequentially at batch size 1 (`probe_every = 512`, `τ = 4.0`, `α = 0.0`, `DeepSeek-R1-Distill-Qwen-1.5B`):

| Mode | Accuracy | Avg Total Tokens (incl. probes) | Avg Latency | Median Latency | P90 Tail Latency |
|---|---:|---:|---:|---:|---:|
| Full Thinking | 80.0% | 4,028 | 56.15s | 33.44s | 170.5s |
| **Live SLOA (ours)** | 78.0% | **2,185 (-45.8%)** | **32.20s (1.74× faster)** | **23.62s** | **51.4s (3.32× faster)** |

- **42.7% real wall-clock time saved (`1.74×` speedup)** including all probe overhead (`3.82` probes/problem, only `4.33%` probe token overhead).
- **3.32× faster P90 tail latency** (`170.5s → 51.4s`).
- Standout rescue: `intermediate_algebra/1994` (L5) timed out at `170.6s` (`12,000` tok, wrong) under full thinking; Live SLOA solved it correctly in **`21.2s` (`8.0×` faster)**.

![GSM8K Pareto Frontier](assets/gsm8k_r1_1.5b_n500_pareto.png)
![Qwen3-1.7B MATH-500 Pareto Frontier](assets/math500_qwen3_1.7b_n500_pareto.png)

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
- [x] **Week 2:** Full MATH-500 (`n = 500`) run on `DeepSeek-R1-Distill-Qwen-1.5B` + SLOA vs DEER & Dynasor + ablations
- [x] **Live library:** `src/volatility_stop.py` (`VolatilityStopper` + `VLLMVolatilityGenerator`) with unit tests
- [x] **Week 3:** Generalization runs — `Qwen/Qwen3-1.7B` on MATH-500 (`n = 500`) + `GSM8K` (`n = 500`) + probe calibration audit
- [x] **Week 4:** Live end-to-end wall-clock latency benchmark (`1.74×` speedup, `3.32×` P90) + complete 4-page LaTeX paper (`paper/main.tex`)

## Structure
```
paper/main.tex                            # Complete 4-page LaTeX paper (ready for Overleaf / arXiv / workshops)
paper/references.bib                      # BibTeX references
src/volatility_stop.py                    # Live early-stopping library (state machine + vLLM wrapper)
tests/test_volatility_stop.py             # Unit tests (verified against full MATH-500 probes)
notebooks/01_measure_overthinking.ipynb   # Colab/Kaggle notebook: traces + probes + Pareto & 5-fold CV
notebooks/02_live_latency_benchmark.ipynb # Live wall-clock speedup benchmark on vLLM
scripts/analyze_policies.py               # Local benchmark script
scripts/run_ablations.py                  # Local ablation script (alpha, difficulty L1-L5, probe interval)
assets/                                   # Pareto plots, ablation JSONs, CV CSVs, and live_latency_results.csv
```
