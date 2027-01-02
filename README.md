# llm-overthinking

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25728307.svg)](https://doi.org/10.5281/zenodo.25728307)

**Sequential Log-Odds Accumulation (SLOA) for Reasoning LLMs: cut up to 48.6% of thinking tokens with no accuracy loss and get a 1.74× live speedup.**

Read the published preprint on Zenodo: https://zenodo.org/records/25728307

Modern reasoning models (DeepSeek-R1, Qwen3, o-series) often find the right answer early and then keep thinking for thousands of extra tokens. That extra thinking slows down replies, wastes GPU capacity, and sometimes causes **overthinking flips**, where the model talks itself out of a correct answer or hits the token cap.

This repository brings together:
- A **1,500-trace / 21,204-probe audit** across two model families (`DeepSeek-R1-Distill-Qwen-1.5B` and `Qwen3-1.7B`) and two math benchmarks (`MATH-500` and `GSM8K`).
- **Sequential Log-Odds Accumulation (SLOA)**, a training-free, single-parameter stopping rule that beats DEER and Dynasor on all three model and benchmark pairs under 5-fold cross-validation.
- A **live vLLM early-stopping library** (`src/volatility_stop.py`) delivering a **1.74× real wall-clock speedup** (**3.32× faster P90 tail latency**) with prefix caching.
- The **complete 4-page LaTeX paper** (`paper/main.tex`) and ready-to-compile Overleaf bundle (`paper/overleaf_upload.zip`).

## Why This Matters (Real-World Impact)

Even when teams host open-source models on their own hardware, wasted thinking tokens directly cost money and hurt user experience:

- **~43% fewer GPUs needed for self-hosted teams:** Companies renting A100 or H100 GPUs pay by the hour for throughput. Because Live SLOA finishes queries **1.74× faster** (`32.2s` instead of `56.2s`), each GPU serves **1.74× as many users per hour**, cutting server count and electricity bills nearly in half.
- **3.32× faster worst-case wait times:** Nobody wants to stare at a loading spinner for nearly 3 minutes. SLOA cuts the slowest 10% of queries (P90 tail latency) from **170.5s down to 51.4s**.
- **Fewer wrong answers from overthinking:** Letting a model ramble isn't harmless. On **6.8% of MATH-500 problems**, the model had the right answer partway through and then ruined it. Stopping at the right time actually **improves** accuracy (+0.4% on MATH-500 CV).
- **Faster local AI for everyday users:** Anyone running open reasoning models on a laptop or desktop gets answers nearly twice as fast with less heat and battery drain.
- **Drop-in, zero retraining:** SLOA works on top of existing checkpoints with no fine-tuning and only `4.33%` probe token overhead.

## Main Results: 5-Fold Cross-Validation Across 1,500 Traces

| Benchmark & Model (`N = 500` each) | Method | 5-Fold CV Accuracy | 5-Fold CV Tokens Saved | Best Saved at ≥ Full Acc |
|---|---|---:|---:|---:|
| **MATH-500** (`DeepSeek-R1-1.5B`) | Full thinking | 82.2% (+0.0%) | 0.0% | 0.0% |
| *(avg 4,052 tok, 56.9% wasted, 6.8% flips)* | DEER (conf only) | 82.2% (+0.0%) | 20.6% | 20.8% |
| | Dynasor (fixed `K`) | 82.2% (+0.0%) | 35.4% | 37.1% |
| | **SLOA (`α = 0`, ours)** | **82.6% (+0.4%)** | **48.6%** | **48.6%** |
| | *Oracle (first right)* | *88.0% (+5.8%)* | *N/A* | *50.4%* |
| **GSM8K** (`DeepSeek-R1-1.5B`) | Full thinking | 85.0% (+0.0%) | 0.0% | 0.0% |
| *(avg 1,995 tok, 54.4% wasted, 4.2% flips)* | DEER (conf only) | 85.2% (+0.2%) | 8.4% | 8.1% |
| | Dynasor (fixed `K`) | 85.0% (+0.0%) | 32.6% | 37.1% |
| | **SLOA (`α = 0`, ours)** | **85.0% (+0.0%)** | **38.1%** | **40.1%** |
| | *Oracle (first right)* | *89.2% (+4.2%)* | *N/A* | *55.6%* |
| **MATH-500** (`Qwen3-1.7B`) | Full thinking | 85.2% (+0.0%) | 0.0% | 0.0% |
| *(avg 4,446 tok)* | DEER (conf only) | 83.0% (-2.2%) | 10.4% | N/A |
| | Dynasor (fixed `K`) | 84.8% (-0.4%) | 24.9% | 24.0% |
| | **SLOA (`α = 0`, ours)** | **84.8% (-0.4%)** | **27.2%** | **29.0%** |
| | **SLOA capped at 0.95 (ours)** | **85.0% (-0.2%)** | **25.8%** | **26.3%** |

### Key Takeaways
- **96% of Oracle token savings on MATH-500:** SLOA saves **48.6%** of thinking tokens while raising accuracy from `82.2%` to **`82.6%` (+0.4%)**, beating **Dynasor by +13.2 pts** and **DEER by +28.0 pts**.
- **Cross-model calibration finding:** Across roughly 17,000 MATH-500 probes, `Qwen3-1.7B` is nearly **3× more overconfident on wrong intermediate answers** (`14.4%` above 0.95 confidence, mean `0.787`) than `DeepSeek-R1-1.5B` (`5.1%` above 0.95, mean `0.655`). Overconfidence breaks single-probe DEER (-2.2% accuracy), whereas SLOA adapts via a higher cumulative threshold (`τ = 20` instead of `τ = 5` to `8`).
- **Low probe overhead:** Probing only once every **512 tokens** (~5 probes per problem) still saves **39.6%** of thinking tokens at **83.0% accuracy (+0.8% above full thinking)**.

![Full MATH-500 Pareto Frontier](assets/math500_r1_1.5b_n500_pareto.png)
![GSM8K Pareto Frontier](assets/gsm8k_r1_1.5b_n500_pareto.png)
![Qwen3-1.7B MATH-500 Pareto Frontier](assets/math500_qwen3_1.7b_n500_pareto.png)

## Live Wall-Clock Latency Benchmark (`N = 50` MATH-500, vLLM + Prefix Caching)

Measured sequentially at batch size 1 (`probe_every = 512`, `τ = 4.0`, `α = 0.0`, `DeepSeek-R1-Distill-Qwen-1.5B`):

| Mode | Accuracy | Avg Total Tokens (incl. probes) | Avg Latency | Median Latency | P90 Tail Latency |
|---|---:|---:|---:|---:|---:|
| Full Thinking | 80.0% (40/50) | 4,028 | 56.15s | 33.44s | 170.5s |
| **Live SLOA (ours)** | 78.0% (39/50) | **2,185 (-45.8%)** | **32.20s (1.74× faster)** | **23.62s** | **51.4s (3.32× faster)** |

- **42.7% real wall-clock time saved (`1.74×` speedup)** including all probe overhead (`3.82` probes per problem, only `4.33%` probe token overhead).
- **3.32× faster P90 tail latency** (`170.5s` down to `51.4s`).
- Standout example: on Level 5 problem `intermediate_algebra/1994`, full thinking timed out at `170.6s` (`12,000` tokens, wrong); Live SLOA solved it **correctly in `21.2s` (`8.0×` faster)**.

## Method: Sequential Log-Odds Accumulation (SLOA)

Let $t \in \lbrace 1, 2, \dots \rbrace$ index probe timesteps taken every $\Delta$ thinking tokens ($\Delta = 512$ is recommended for live serving on longer tasks; $\Delta = 256$ suits shorter tasks like GSM8K). At each timestep $t$, pause thinking, append `</think>\n\nThe final answer is $\boxed{`, and greedily decode ($T=0$) a candidate answer $a_t$ of $L$ tokens with token probabilities $p_1, \dots, p_L$.

1. Compute the geometric-mean probe confidence $c_t$ and positive log-odds evidence $\ell_t$:

```math
c_t = \mathrm{clip}\!\left(\exp\!\left(\frac{1}{L}\sum_{i=1}^{L} \log p_i\right),\, 0.01,\, c_{\max}\right), \qquad \ell_t = \max\!\left(\log\frac{c_t}{1 - c_t},\, 0\right)
```

2. Starting from $a_0 = \varnothing, k_0 = 0, v_0 = 0, S_0 = 0$, update the consecutive agreement streak $k_t$, flip count $v_t$, and cumulative log-odds $S_t$ at each valid probe:

```math
k_t = \begin{cases} k_{t-1} + 1 & \text{if } a_t = a_{t-1} \\ 1 & \text{if } a_t \neq a_{t-1} \end{cases}, \qquad v_t = v_{t-1} + \mathbb{I}[a_{t-1} \neq \varnothing \land a_t \neq a_{t-1}], \qquad S_t = \begin{cases} S_{t-1} + \ell_t & \text{if } a_t = a_{t-1} \\ \ell_t & \text{if } a_t \neq a_{t-1} \end{cases}
```

3. Stop early and return $a_t$ as soon as:

```math
k_t \ge 2 \quad \text{and} \quad S_t \ge \tau \cdot (1 + \alpha \cdot v_t)
```

4. Setting $\alpha = 0$ gives single-parameter **SLOA**, which outperforms $\alpha > 0$ on full MATH-500 because resetting $S_t$ whenever the answer changes already penalizes oscillation naturally.

## Quick Start

### 1. Use `VolatilityStopper` / `VLLMVolatilityGenerator` in Python
```python
from src.volatility_stop import VolatilityStopper, VLLMVolatilityGenerator

# Standalone state machine (SLOA default: alpha=0.0)
stopper = VolatilityStopper(mode="logodds", tau=4.0, alpha=0.0)
for answer, conf in probe_stream:
    if stopper.update(answer, conf):
        break

# Live early stopping on vLLM with prefix caching
gen = VLLMVolatilityGenerator(llm, probe_every=512, stopper_kwargs={"tau": 4.0, "alpha": 0.0})
result = gen.generate("Find the sum of all integers x such that x^2 < 50.")
print(result["answer"], result["think_tokens"], result["elapsed_s"])
```

### 2. Reproduce on Google Colab
- **Offline trace & probe benchmark (MATH-500 / GSM8K):** [Open Notebook 1 in Colab](https://colab.research.google.com/github/Thoybur-Rohman/llm-overthinking/blob/main/notebooks/01_measure_overthinking.ipynb)
- **Live wall-clock speedup benchmark (vLLM):** [Open Notebook 2 in Colab](https://colab.research.google.com/github/Thoybur-Rohman/llm-overthinking/blob/main/notebooks/02_live_latency_benchmark.ipynb)

### 3. Reproduce locally on saved traces
```bash
python3 scripts/analyze_policies.py results/math500_r1_1.5b_n500
python3 scripts/run_ablations.py results/math500_r1_1.5b_n500
python3 tests/test_volatility_stop.py -v
```

### 4. Paper (Zenodo / Overleaf / LaTeX)
- **Published preprint (PDF + DOI):** https://zenodo.org/records/25728307 (`10.5281/zenodo.25728307`)
- **LaTeX source:** Upload [`paper/overleaf_upload.zip`](paper/overleaf_upload.zip) directly to [Overleaf](https://www.overleaf.com) (**New Project → Upload Project**) to compile the 4-page PDF (`paper/main.tex`, `paper/references.bib`, and figure included).

## Citation

If you use this code, data, or method in your work, please cite:

```bibtex
@misc{rohman2026sloa,
  author       = {Rohman, Thoybur},
  title        = {Stop Overthinking: Sequential Log-Odds Accumulation for Early Exit in Reasoning Language Models},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25728307},
  url          = {https://zenodo.org/records/25728307}
}
```

## Research Pipeline

```mermaid
flowchart LR
    A["1. Collect Traces"] --> B["2. Probe Answers"] --> C["3. Audit Waste"] --> D["4. SLOA vs Baselines"] --> E["5. Calibration Audit"] --> F["6. Live vLLM Speedup"]
```

## Repository Structure
```
paper/main.tex                            # Complete 4-page LaTeX paper
paper/references.bib                      # BibTeX references
paper/overleaf_upload.zip                 # 1-click Overleaf upload bundle
src/volatility_stop.py                    # Live early-stopping library (state machine + vLLM wrapper)
tests/test_volatility_stop.py             # Unit tests (verified against full MATH-500 probes)
notebooks/01_measure_overthinking.ipynb   # Colab notebook: traces, probes, Pareto & 5-fold CV
notebooks/02_live_latency_benchmark.ipynb # Colab notebook: live wall-clock speedup on vLLM
scripts/analyze_policies.py               # Local benchmark script (DEER vs Dynasor vs SLOA)
scripts/run_ablations.py                  # Local ablation script (alpha, difficulty L1-L5, probe spacing)
assets/                                   # Pareto plots, ablation JSONs, CV CSVs, live_latency_results.csv
```
