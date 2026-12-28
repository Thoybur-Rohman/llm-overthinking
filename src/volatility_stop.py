"""Volatility-Adaptive Early Stopping for Reasoning LLMs.

Provides:
- `VolatilityStopper`: zero-dependency state machine supporting both
  Volatility-Penalized Log-Odds (white-box) and Black-Box Volatility (no logprobs).
- `VLLMVolatilityGenerator`: live chunked generation wrapper for vLLM that
  leverages automatic prefix caching to stop reasoning early in real time
  and measures actual wall-clock latency.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal


def normalize_answer(s: str | None) -> str | None:
    """Normalize a boxed LaTeX/math answer string for equality checks."""
    if s is None:
        return None
    s = re.sub(r"\s+", "", s)
    for old, new in (
        ("\\left", ""),
        ("\\right", ""),
        ("dfrac", "frac"),
        ("tfrac", "frac"),
        ("^\\circ", ""),
        ("^{\\circ}", ""),
    ):
        s = s.replace(old, new)
    return s.rstrip(".")


def extract_last_boxed(text: str | None) -> str | None:
    """Extract the brace-matched content of the last \\boxed{...} in text."""
    if not text:
        return None
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    return None


@dataclass
class ProbeRecord:
    step: int
    raw_answer: str | None
    norm_answer: str | None
    confidence: float | None
    streak: int
    flips: int
    score: float
    threshold: float
    should_stop: bool


@dataclass
class VolatilityStopper:
    """Training-free early-stopping policy that adapts to answer volatility.

    Modes:
      - "logodds": stops when `streak >= min_streak` and cumulative positive
        log-odds `sum(max(log(c / (1 - c)), 0)) >= tau * (1 + alpha * flips)`.
      - "blackbox": no logprobs required; stops when `streak >= k0 + alpha * flips`.
    """

    mode: Literal["logodds", "blackbox"] = "logodds"
    tau: float = 4.0
    alpha: float = 0.25
    min_streak: int = 2
    k0: int = 7

    streak: int = field(default=0, init=False)
    flips: int = field(default=0, init=False)
    score: float = field(default=0.0, init=False)
    prev_answer: str | None = field(default=None, init=False)
    stopped: bool = field(default=False, init=False)
    history: list[ProbeRecord] = field(default_factory=list, init=False)

    def reset(self) -> None:
        self.streak = 0
        self.flips = 0
        self.score = 0.0
        self.prev_answer = None
        self.stopped = False
        self.history.clear()

    @property
    def current_threshold(self) -> float:
        if self.mode == "logodds":
            return self.tau * (1.0 + self.alpha * self.flips)
        return self.k0 + self.alpha * self.flips

    def update(self, answer: str | None, confidence: float | None = None) -> bool:
        """Record a new probe answer (and optional confidence) and return True to stop."""
        na = normalize_answer(answer)

        lo = 0.0
        if self.mode == "logodds":
            if confidence is None:
                raise ValueError("confidence is required when mode='logodds'")
            c = min(max(float(confidence), 0.01), 0.999)
            lo = max(math.log(c / (1.0 - c)), 0.0)

        if na is not None and na == self.prev_answer:
            self.streak += 1
            self.score += lo
        elif na is not None:
            if self.prev_answer is not None:
                self.flips += 1
            self.streak = 1
            self.score = lo
            self.prev_answer = na
        else:
            self.streak = 0
            self.score = 0.0
            self.prev_answer = None

        threshold = self.current_threshold
        if self.mode == "logodds":
            should_stop = self.streak >= self.min_streak and self.score >= threshold
        else:
            should_stop = self.streak >= threshold

        if should_stop:
            self.stopped = True

        self.history.append(
            ProbeRecord(
                step=len(self.history) + 1,
                raw_answer=answer,
                norm_answer=na,
                confidence=confidence,
                streak=self.streak,
                flips=self.flips,
                score=self.score,
                threshold=threshold,
                should_stop=should_stop,
            )
        )
        return should_stop

    def summary(self) -> dict[str, Any]:
        last = self.history[-1] if self.history else None
        return {
            "mode": self.mode,
            "stopped_early": self.stopped,
            "probes_used": len(self.history),
            "flips": self.flips,
            "final_streak": self.streak,
            "final_score": round(self.score, 4),
            "final_threshold": round(self.current_threshold, 4),
            "answer": last.raw_answer if last else None,
        }


class VLLMVolatilityGenerator:
    """Live early-stopping generator built on vLLM with automatic prefix caching.

    Generates thinking tokens in chunks of `probe_every` tokens. After each chunk,
    injects `</think>\\n\\nThe final answer is $\\boxed{` to probe the model's current
    answer and confidence. Stops immediately once `VolatilityStopper` triggers or
    the model emits `</think>` naturally.
    """

    THINK_END = "</think>"
    PROBE_SUFFIX = "\n\n</think>\n\nThe final answer is $\\boxed{"

    def __init__(
        self,
        llm: Any,
        probe_every: int = 256,
        max_think_tokens: int = 12000,
        temperature: float = 0.6,
        top_p: float = 0.95,
        seed: int = 0,
        stopper_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self.llm = llm
        self.tok = llm.get_tokenizer()
        self.probe_every = probe_every
        self.max_think_tokens = max_think_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.stopper_kwargs = stopper_kwargs or {}

    def _make_prompt(self, problem: str) -> str:
        msgs = [
            {
                "role": "user",
                "content": problem + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
            }
        ]
        try:
            p = self.tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
        except TypeError:
            p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if not p.rstrip().endswith("<think>"):
            p += "<think>\n"
        return p

    def _parse_probe(self, output: Any) -> tuple[str | None, float, int]:
        out = output.outputs[0]
        ids = list(out.token_ids)
        lps = out.logprobs or []
        text, used, depth, closed = "", [], 1, False
        for i, tid in enumerate(ids):
            lp = lps[i][tid].logprob if i < len(lps) and tid in lps[i] else 0.0
            used.append(lp)
            for ch in self.tok.decode([tid]):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        closed = True
                        break
                text += ch
            if closed:
                break
        conf = math.exp(sum(used) / len(used)) if used else 0.0
        return (text.strip() if closed else None), conf, len(ids)

    def generate(self, problem: str) -> dict[str, Any]:
        """Run live volatility-adaptive generation on a single problem."""
        from vllm import SamplingParams

        t0 = time.perf_counter()
        base_prompt = self._make_prompt(problem)
        stopper = VolatilityStopper(**self.stopper_kwargs)

        chunk_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.probe_every,
            stop=[self.THINK_END],
            include_stop_str_in_output=True,
            seed=self.seed,
        )
        probe_params = SamplingParams(temperature=0.0, max_tokens=40, logprobs=1)
        final_params = SamplingParams(
            temperature=self.temperature, top_p=self.top_p, max_tokens=512, seed=self.seed
        )

        think_text = ""
        think_tokens = 0
        probe_tokens = 0
        answer: str | None = None
        stopped_early = False
        finished_naturally = False

        while think_tokens < self.max_think_tokens:
            out = self.llm.generate([base_prompt + think_text], chunk_params, use_tqdm=False)[0]
            piece = out.outputs[0].text
            piece_toks = len(out.outputs[0].token_ids)
            think_text += piece
            think_tokens += piece_toks

            if self.THINK_END in piece or out.outputs[0].finish_reason == "stop":
                finished_naturally = True
                if self.THINK_END not in think_text:
                    think_text += self.THINK_END
                fin = self.llm.generate([base_prompt + think_text], final_params, use_tqdm=False)[0]
                answer = extract_last_boxed(fin.outputs[0].text)
                break

            # Run a lightweight probe (benefits from vLLM prefix caching)
            p_out = self.llm.generate(
                [base_prompt + think_text + self.PROBE_SUFFIX], probe_params, use_tqdm=False
            )[0]
            p_ans, p_conf, p_toks = self._parse_probe(p_out)
            probe_tokens += p_toks

            if stopper.update(p_ans, p_conf if stopper.mode == "logodds" else None):
                answer = p_ans
                stopped_early = True
                break

        if not stopped_early and not finished_naturally:
            # Hit max_think_tokens cap: force a final boxed answer instead of timing out
            p_out = self.llm.generate(
                [base_prompt + think_text + self.PROBE_SUFFIX], probe_params, use_tqdm=False
            )[0]
            answer, _, p_toks = self._parse_probe(p_out)
            probe_tokens += p_toks

        elapsed = time.perf_counter() - t0
        return {
            "answer": answer,
            "think_tokens": think_tokens,
            "probe_tokens": probe_tokens,
            "total_tokens": think_tokens + probe_tokens,
            "elapsed_s": round(elapsed, 3),
            "stopped_early": stopped_early,
            "finished_naturally": finished_naturally,
            **stopper.summary(),
        }
