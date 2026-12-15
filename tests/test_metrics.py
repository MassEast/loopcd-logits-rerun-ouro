import math

import pytest

from loopcd.metrics import is_correct, is_correct_last_boxed, last_boxed, mc_per_doc, pass_at_k


def test_pass_at_k_matches_closed_form():
    for n, c, k in [(16, 0, 1), (16, 3, 1), (16, 3, 10), (16, 16, 10), (16, 7, 10)]:
        exact = 1.0 - math.comb(n - c, k) / math.comb(n, k)
        assert abs(pass_at_k(n, c, k) - exact) < 1e-12


def test_pass_at_1_is_fraction_correct():
    assert pass_at_k(16, 5, 1) == pytest.approx(5 / 16)


def test_is_correct_uses_answer_after_think():
    assert is_correct("<think>maybe \\boxed{12}</think> So the answer is \\boxed{204}.", "204")
    assert not is_correct("<think>\\boxed{204}</think> The answer is \\boxed{12}.", "204")
    assert is_correct("<think>x</think>The answer is $\\boxed{\\frac{1}{2}}$", "0.5")


def test_is_correct_cut_off_is_wrong():
    # Real case (1.4B-T AIME24 #61-like): unfinished reasoning that mentions the gold number used to be credited.
    assert not is_correct("<think>so m = 110 maybe, let me check (8 + 17k)^4 = -1 mod 289, thus m = 8 + 1", "110")
    assert not is_correct("<think>... the answer is \\boxed{204}", "204")


def test_last_boxed():
    assert last_boxed("a \\boxed{1} b \\boxed{\\frac{3}{4}} c") == "\\frac{3}{4}"
    assert last_boxed("no box, just 110") is None
    assert last_boxed("cut \\boxed{\\frac{3}{") is None
    assert is_correct_last_boxed("<think>... \\boxed{204} wait", "204")
    assert not is_correct_last_boxed("<think>m = 110 is the answer", "110")
    assert not is_correct_last_boxed("<think>\\boxed{204}</think> \\boxed{12}", "204")


def test_olympiadbench_golds_grade_themselves():
    """Every OlympiadBench gold answer, boxed after </think>, is graded correct; shuffled golds are not."""
    import random

    from loopcd import benchmarks
    rows = benchmarks.load("olympiadbench")
    golds = [r["answer"] for r in rows]
    assert all(is_correct(f"<think>x</think> $\\boxed{{{g}}}$", g) for g in golds)
    shuffled = golds[:]
    random.Random(0).shuffle(shuffled)
    assert not any(is_correct(f"<think>x</think> $\\boxed{{{b}}}$", a) for a, b in zip(golds, shuffled) if a != b)


@pytest.mark.parametrize("gold,answer,expected", [
    ("7,14,18", r"\boxed{18}", False),  # only the last of several answers
    ("7,14,18", r"\boxed{7}, \boxed{14}", False),
    ("7,14,18", r"\boxed{7}, \boxed{14}, \boxed{18}", True),  # OlympiadBench multi-answer style
    ("7,14,18", r"\boxed{7, 14, 18}", True),
    ("1,3,5", r"\boxed{1}, \boxed{3}, \boxed{5}, \boxed{7}", False),  # extra wrong value
    ("2", r"\boxed{1}, \boxed{2}", False),
    ("2", r"We had 2 cases earlier. The answer is \boxed{5}", False),
    ("45", r"\boxed{45 \text{ minutes}}", True),  # units
    (r"\frac{41}{12}", r"\boxed{\frac{41}{12}\text{ km}}", True),
])
def test_is_correct_multi_answer_and_units(gold, answer, expected):
    """Strict grading on OlympiadBench-style answers; last-boxed grading would only see the final box."""
    assert is_correct("<think>x</think> " + answer, gold) is expected


def test_aime_answer_formats():
    # AIME golds in the datasets have leading zeros ("033", HuggingFaceH4/aime_2024) and one degree sign
    # ("336^\circ", opencompass AIME2025-II/4); both must match plain integer answers and vice versa (checked 2026-12-10).
    from loopcd.metrics import is_correct
    assert is_correct("</think> \\boxed{33}", "033")
    assert is_correct("</think> \\boxed{033}", "33")
    assert is_correct("</think> \\boxed{336}", "336^\\circ")
    assert is_correct("</think> **Final answer: 204**", "204")
    assert not is_correct("\\boxed{204}", "204")  # no </think>: cut off mid-reasoning = wrong


def test_mc_per_doc_single_task_and_group():
    single = {"arc_easy": [{"doc_id": 0, "acc": 1.0, "acc_norm": 0.0}, {"doc_id": 1, "acc": 0.0, "acc_norm": 1.0}]}
    assert mc_per_doc(single, "arc_easy") == [{"doc_id": 0, "acc": 1.0, "acc_norm": 0.0}, {"doc_id": 1, "acc": 0.0, "acc_norm": 1.0}]
    group = {"mmlu_b": [{"doc_id": 0, "acc": 1.0}], "mmlu_a": [{"doc_id": 0, "acc": 0.0}, {"doc_id": 1, "acc": 1.0}]}
    rows = mc_per_doc(group, "mmlu")
    assert [r["doc_id"] for r in rows] == ["mmlu_a/0", "mmlu_a/1", "mmlu_b/0"]  # unique despite repeated subtask ids
    assert [r["acc"] for r in rows] == [0.0, 1.0, 1.0]
