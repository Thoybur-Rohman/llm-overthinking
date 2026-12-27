# llm-overthinking

**Stopping reasoning LLMs from overthinking: same accuracy, fewer tokens.**

Reasoning models (DeepSeek-R1, Qwen3, o-series) often reach the right answer early, then keep "thinking" for thousands more tokens, which wastes compute and sometimes talks them *out* of a correct answer. This project measures that waste and builds a training-free early-stopping method that works on free hardware.

## Quick start (free, Google Colab)
1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → `notebooks/01_measure_overthinking.ipynb`
2. **Runtime → Change runtime type → T4 GPU**
3. **Runtime → Run all**

Results (traces, probes, sweep CSV, plots) are saved to `MyDrive/llm-overthinking/`. Re-running resumes where it stopped.
It also runs on Kaggle Notebooks (30 free GPU hrs/week) and saves to `./results` there.

## Method (week 1 baseline)
1. Generate full reasoning traces on MATH-500 with `DeepSeek-R1-Distill-Qwen-1.5B`.
2. Every 256 thinking tokens, cut the thinking off (`</think>`) and force an answer → record answer + confidence.
3. Measure: wasted thinking, "overthinking flips", the oracle upper bound, and a simple *K-agreeing-confident-answers* stopping rule.

## Plan
| Week | Goal |
|---|---|
| 1 | Measurement: run the notebook on 100, then 500 problems |
| 2 | Read closest work (DEER, Dynasor/Certaindex, ThinkPrune, "Answer Convergence"), choose the novel angle |
| 3 | Build & tune the new stopping method; test on a second model (Qwen3-1.7B / R1-Distill-7B) + GSM8K |
| 4 | Paper (arXiv + workshop), clean repo, release results |

Candidate novel angles: API-only (black-box) stopping, difficulty-aware stopping, detecting and preventing overthinking flips.

## Structure
```
notebooks/01_measure_overthinking.ipynb   # week 1: traces + probes + analysis
results/                                  # local/Kaggle outputs (git-ignored)
```
