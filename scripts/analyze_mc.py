"""Multiple-choice results: guided - unguided per model x task with paired bootstrap CIs over documents.

Usage: python scripts/analyze_mc.py RESULTS_DIR [--out FILE.md]
Reads run_mc.py JSONs (per_arm[arm]["per_doc"]). Metric: acc_norm where lm-eval provides it, else acc
(BoolQ, COPA have acc only). Paired bootstrap: resample documents with replacement, 10k draws, 95% percentile CI.
"""

import argparse
import json
from pathlib import Path

import numpy as np

B = 10_000


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    rng = np.random.default_rng(0)
    L = ["# Multiple-choice results (lm-eval log-likelihood scoring, LoopCD Table A4 settings, k=1)", "",
         "Δ = guided − unguided, percentage points; [95% paired bootstrap CI over documents].", "",
         "| model | task | shots | metric | n | unguided | fixed (ω) | Δ fixed [CI] | adaptive (ω_max) | Δ adaptive [CI] |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    files = sorted(a.results_dir.glob("*.json"), key=lambda f: ("arc_challenge" not in f.name, f.name))
    for jf in files:
        d = json.loads(jf.read_text())
        task = jf.stem.split("_", 1)[1].rsplit("_", 1)[0]
        pa = d["per_arm"]
        m = "acc_norm" if "acc_norm" in pa["none"]["per_doc"][0] else "acc"
        x = {arm: np.array([r[m] for r in sorted(pa[arm]["per_doc"], key=lambda r: r["doc_id"])]) for arm in pa}
        assert len({len(v) for v in x.values()}) == 1
        n = len(x["none"])
        idx = rng.integers(0, n, size=(B, n))
        cells = []
        for arm in ("fixed", "adaptive"):
            diff = 100 * (x[arm] - x["none"])
            lo, hi = np.percentile(diff[idx].mean(1), [2.5, 97.5])
            cells += [f"{100 * x[arm].mean():.2f}", f"{diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"]
        L.append(f"| {d['args']['model'].split('/')[-1]} | {task} | {d['args']['shots']} | {m} | {n} "
                 f"| {100 * x['none'].mean():.2f} | {cells[0]} ({d['args']['omega']}) | {cells[1]} "
                 f"| {cells[2]} ({d['args']['omega_max']}) | {cells[3]} |")
    text = "\n".join(L)
    print(text, flush=True)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
