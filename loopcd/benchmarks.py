"""Maths reasoning benchmarks: name -> list of {id, problem, answer}.

LoopCD's own (not held out): aime2024 (HuggingFaceH4), aime2025 (opencompass, parts I+II), App. B.2.
Held out: math500, amc23, hmmt_feb2025, aime2026.
olympiadbench: LoopCD's 674-problem English maths subset (App. B.2), Hothan/OlympiadBench OE_TO_maths_en_COMP.
"""

import datasets

PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."


def _rows(name, config, split, q, a, idcol=None):
    d = datasets.load_dataset(name, config, split=split)
    return [{"id": f"{config or name}/{r[idcol] if idcol else i}", "problem": r[q], "answer": str(r[a])}
            for i, r in enumerate(d)]


def load(bench: str) -> list[dict]:
    if bench == "aime2024":
        rows = _rows("HuggingFaceH4/aime_2024", None, "train", "problem", "answer", "id")
    elif bench == "aime2025":
        rows = (_rows("opencompass/AIME2025", "AIME2025-I", "test", "question", "answer")
                + _rows("opencompass/AIME2025", "AIME2025-II", "test", "question", "answer"))
    elif bench == "math500":
        rows = _rows("HuggingFaceH4/MATH-500", None, "test", "problem", "answer", "unique_id")
    elif bench == "amc23":
        rows = _rows("math-ai/amc23", None, "test", "question", "answer", "id")
    elif bench == "hmmt_feb2025":
        rows = _rows("MathArena/hmmt_feb_2025", None, "train", "problem", "answer", "problem_idx")
    elif bench == "aime2026":
        rows = _rows("MathArena/aime_2026", None, "train", "problem", "answer", "problem_idx")
    elif bench == "olympiadbench":
        d = datasets.load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train")
        # gold is "$...$" (one entry each); strip all "$" and a trailing "." (ids 2349 "$221,$8$", 1970 "...$.")
        rows = [{"id": f"olympiadbench/{r['id']}", "problem": r["question"],
                 "answer": r["final_answer"][0].replace("$", "").strip().rstrip(".").strip()} for r in d]
    else:
        raise ValueError(bench)
    expected = {"aime2024": 30, "aime2025": 30, "math500": 500, "amc23": 40, "hmmt_feb2025": 30, "aime2026": 30,
                "olympiadbench": 674}
    assert len(rows) == expected[bench], (bench, len(rows))
    return rows
