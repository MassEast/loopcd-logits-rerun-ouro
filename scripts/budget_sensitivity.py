"""What if the generation limit had been smaller? Re-scores our 30720-token runs at lower budgets B: a sample counts as
correct only if it was correct AND used fewer than B tokens (a longer one would have been cut off before </think>).
Neither paper states its limit; this shows how much the unguided baseline and the LoopCD gain depend on it.

Usage: PYTHONPATH=. python scripts/budget_sensitivity.py [--out results/budget_sensitivity.md]
"""

import argparse
from pathlib import Path
import json

import numpy as np

from scripts.summary_table import LOOPCD_REASONING

BUDGETS = (8192, 12288, 16384, 20480, 24576, 30720)
ARMS = {"Ouro-1.4B-Thinking": ("none", "fixed", "adaptive"), "Ouro-2.6B-Thinking": ("none", "fixed", "adaptive")}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    runs = {}
    for f in Path("results/reasoning30k").glob("*.json"):
        d = json.loads(f.read_text())
        if d["args"]["temperature"] != 1.0:
            continue
        k = (d["args"]["model"].split("/")[-1], d["summary"]["bench"], d["args"]["arm"])
        for r in d["per_problem"]:
            runs.setdefault(k, {})[r["id"]] = (np.array(r["correct"]), np.array(r["n_tokens"]))
    L = ["| model | benchmark | budget | none p@1 | fixed p@1 (Δ [CI]) | adaptive p@1 (Δ [CI]) |", "|---|---|---|---|---|---|"]
    for model in ARMS:
        for bench in ("aime2024", "aime2025"):
            lc = LOOPCD_REASONING[(model, bench)]
            L.append(f"| {model} | {bench} | LoopCD paper | {lc['none'][0]:.2f} | {lc['fixed'][0]:.2f} "
                     f"({lc['fixed'][0] - lc['none'][0]:+.2f}) | {lc['adaptive'][0]:.2f} ({lc['adaptive'][0] - lc['none'][0]:+.2f}) |")
            ids = sorted(runs[(model, bench, "none")])
            for B in BUDGETS:
                s = {arm: np.array([100 * np.mean(runs[(model, bench, arm)][i][0] & (runs[(model, bench, arm)][i][1] < B))
                                    if B < 30720 else 100 * np.mean(runs[(model, bench, arm)][i][0]) for i in ids])
                     for arm in ARMS[model]}
                cells = []
                for arm in ("fixed", "adaptive"):
                    diff = s[arm] - s["none"]
                    lo, hi = np.percentile(diff[rng.integers(0, len(ids), (10_000, len(ids)))].mean(1), [2.5, 97.5])
                    cells.append(f"{s[arm].mean():.2f} ({diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}])")
                L.append(f"| {model} | {bench} | {B} | {s['none'].mean():.2f} | {cells[0]} | {cells[1]} |")
    text = "\n".join(L)
    print(text, flush=True)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
