"""Grading and pass@k.

is_correct (main score): only a finished response counts, i.e. the answer after </think>. Ouro-Thinking opens
<think> itself, so a response without </think> was cut off mid-reasoning and is wrong. (Until 2026-12-04 the whole
unfinished text was graded when </think> was missing; math-verify then often picked a matching number out of the
reasoning: 3-41% of cut-off samples were credited, more in the guided arms.)
is_correct_last_boxed (sensitivity): last \\boxed{} anywhere in the response, as many harnesses do; no \\boxed{} = wrong.
"""

import zlib

import numpy as np
from math_verify import parse, verify


def boot_idx(key: str, n: int, draws: int = 10_000) -> np.ndarray:
    """Paired-bootstrap indices (draws x n, with replacement) for one problem set, seeded by its name
    ("<model>/<benchmark>" for reasoning, the result file stem for multiple choice). Every script that compares runs on
    that problem set draws the same resamples, so the table, the figure and the budget table give identical CIs."""
    return np.random.default_rng(zlib.crc32(key.encode())).integers(0, n, size=(draws, n))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator, Chen et al. 2021; same as human-eval/human_eval/evaluation.py estimate_pass_at_k."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def is_correct(completion: str, gold: str) -> bool:
    """math-verify (HF) on the final answer part after </think>; no </think> (cut off) = wrong."""
    if "</think>" not in completion:
        return False
    return bool(verify(parse(f"${gold}$"), parse(completion.split("</think>")[-1])))


def last_boxed(text: str) -> str | None:
    """Content of the last \\boxed{...} (brace-matched), or None."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None  # \boxed{ opened but cut off before closing


def is_correct_last_boxed(completion: str, gold: str) -> bool:
    b = last_boxed(completion)
    return b is not None and bool(verify(parse(f"${gold}$"), parse(f"$\\boxed{{{b}}}$")))


def summarize(per_problem: list[dict], n: int) -> dict:
    """per_problem: [{"correct": [bool]*n, "correct_last_boxed": [bool]*n, "n_tokens": [...], "finish": [...]}]."""
    P = len(per_problem)
    out = {"n_problems": P}
    for key, name in (("correct", ""), ("correct_last_boxed", "_last_boxed")):
        cs = [sum(x[key]) for x in per_problem]
        out[f"pass@1{name}"] = 100 * sum(pass_at_k(n, c, 1) for c in cs) / P
        out[f"pass@10{name}"] = 100 * sum(pass_at_k(n, c, 10) for c in cs) / P
        out[f"solved_at_least_once{name}"] = sum(c > 0 for c in cs)
    out["truncated_frac"] = sum(f == "length" for x in per_problem for f in x["finish"]) / (n * P)
    out["mean_tokens"] = sum(sum(x["n_tokens"]) for x in per_problem) / (n * P)
    return out


def mc_per_doc(samples: dict, task: str) -> list[dict]:
    """Per-question acc / acc_norm from lm-eval's `samples`. A group task (e.g. mmlu, 57 subjects) has its samples under
    the subtask names, whose doc ids restart at 0, so they are prefixed with the subtask to stay unique."""
    group = list(samples) != [task]
    return [{"doc_id": f"{sub}/{s['doc_id']}" if group else s["doc_id"], **{m: s[m] for m in ("acc", "acc_norm") if m in s}}
            for sub in sorted(samples) for s in samples[sub]]
