"""Reasoning results: guided - unguided with paired bootstrap CIs, temperature table, per-problem solve counts.

Usage: python scripts/analyze_reasoning.py RESULTS_DIR [--max-tokens 30720] [--grade strict|last_boxed] [--out FILE.md]
Reads run_reasoning.py / regrade_reasoning.py JSONs; parts (*_rows<a>-<b>) are merged per run, and seeds are pooled
(seed 0 + seed 1 = 32 samples per problem).
Paired bootstrap: resample problems with replacement (same problems for both arms), 10k draws, 95% percentile CI.
Seed noise: keep the problems fixed and redraw each problem's samples (binomial, from its observed accuracy) in both
arms; the SD of Δ pass@1 over 10k redraws is how much a run with another seed would move Δ.
"""

import argparse
import json
import re
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from loopcd.metrics import boot_idx, pass_at_k

B = 10_000
ARM_ORDER = {"none": 0, "fixed": 1, "adaptive": 2}


def load(results_dir: Path, max_tokens: int, grade: str):
    key = "correct" if grade == "strict" else "correct_last_boxed"
    runs = defaultdict(dict)  # (model, bench, arm_label, temperature) -> {problem id: per_problem row}
    seen = set()  # (key, problem id, seed): each problem once per seed; seeds are pooled (16 samples each)
    for jf in sorted(results_dir.glob("*.json")):
        d = json.loads(jf.read_text())
        a = d["args"]
        if a["max_tokens"] != max_tokens or a.get("limit") is not None:
            continue
        arm = {"none": "none", "fixed": f"fixed {a['omega']}", "adaptive": f"adaptive {a['omega_max']}"}[a["arm"]]
        k = (a["model"].split("/")[-1], d["summary"]["bench"], arm, a["temperature"])
        for r in d["per_problem"]:
            assert (k, r["id"], a["seed"]) not in seen, (k, r["id"], a["seed"])
            seen.add((k, r["id"], a["seed"]))
            prev = runs[k].get(r["id"], {"c": [], "finish": [], "n_tokens": []})
            runs[k][r["id"]] = {"c": list(prev["c"]) + list(r[key]), "finish": prev["finish"] + r["finish"],
                                "n_tokens": prev["n_tokens"] + r["n_tokens"]}
    for k in runs:
        for i, r in runs[k].items():
            runs[k][i] = {"c": np.array(r["c"], dtype=bool), "trunc": np.mean([f == "length" for f in r["finish"]]),
                          "tok": np.mean(r["n_tokens"])}
    return runs


def scores(rows, ids, k):
    return np.array([pass_at_k(len(rows[i]["c"]), int(rows[i]["c"].sum()), k) for i in ids])


def paired(base, guided, key):
    ids = sorted(base)
    assert sorted(guided) == ids, "guided and unguided runs cover different problems"
    out = {}
    idx = boot_idx(key, len(ids), B)
    for k in (1, 10):
        d = 100 * (scores(guided, ids, k) - scores(base, ids, k))
        boot = d[idx].mean(1)
        out[k] = (d.mean(), *np.percentile(boot, [2.5, 97.5]))
    return out


def seed_sd(base, guided, key):
    """SD (points) of Δ pass@1 when each problem's samples are redrawn from its observed accuracy, problems fixed."""
    ids = sorted(base)
    rng = np.random.default_rng(zlib.crc32(f"seed/{key}".encode()))
    sims = []
    for rows in (guided, base):
        n = np.array([len(rows[i]["c"]) for i in ids])
        p = np.array([rows[i]["c"].mean() for i in ids])
        sims.append((rng.binomial(n, p, size=(B, len(ids))) / n).mean(1))
    return 100 * (sims[0] - sims[1]).std()


def summary(rows):
    ids = sorted(rows)
    return {"p1": 100 * scores(rows, ids, 1).mean(), "p10": 100 * scores(rows, ids, 10).mean(),
            "solved": sum(rows[i]["c"].any() for i in ids), "n": len(ids),
            "trunc": 100 * np.mean([rows[i]["trunc"] for i in ids]), "tok": np.mean([rows[i]["tok"] for i in ids])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("results_dir", type=Path)
    p.add_argument("--max-tokens", type=int, default=30720)
    p.add_argument("--grade", choices=["strict", "last_boxed"], default="strict")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    runs = load(a.results_dir, a.max_tokens, a.grade)
    L = [f"# Reasoning results: max {a.max_tokens} new tokens, {a.grade} grading, 16 samples/problem per seed (pooled)", "",
         "Δ = guided − unguided (same model, benchmark, τ=1.0), percentage points; [95% paired bootstrap CI over problems].",
         "", "| model | benchmark | arm | pass@1 | Δ pass@1 [CI] | pass@10 | Δ pass@10 [CI] | solved ≥1 | cut off | mean tokens |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (model, bench, arm, t) in sorted(runs, key=lambda k: (k[0], k[1], ARM_ORDER[k[2].split()[0]], k[3])):
        if t != 1.0:
            continue
        rows = runs[(model, bench, arm, t)]
        s = summary(rows)
        base = runs.get((model, bench, "none", 1.0))
        if arm == "none" or base is None:
            d1 = d10 = "–"
        else:
            if sorted(base) != sorted(rows):
                d1 = d10 = f"(incomplete: {len(rows)}/{len(base)} problems)"
            else:
                pr = paired(base, rows, f"{model}/{bench}")
                d1, d10 = (f"{pr[k][0]:+.2f} [{pr[k][1]:+.2f}, {pr[k][2]:+.2f}]" for k in (1, 10))
        L.append(f"| {model} | {bench} | {arm} | {s['p1']:.2f} | {d1} | {s['p10']:.2f} | {d10} | {s['solved']}/{s['n']} "
                 f"| {s['trunc']:.1f}% | {s['tok']:.0f} |")
    temps = sorted({k for k in runs if k[2] == "none" and k[3] != 1.0} | {k for k in runs if k[2] == "none" and any(
        kk[0] == k[0] and kk[1] == k[1] and kk[3] != 1.0 for kk in runs)})
    if temps:
        L += ["", "## Temperature (unguided) vs LoopCD at τ=1.0", "",
              "| model | benchmark | setting | pass@1 | pass@10 | solved ≥1 | cut off |", "|---|---|---|---|---|---|---|"]
        mb = sorted({(k[0], k[1]) for k in temps})
        for model, bench in mb:
            for k in sorted([k for k in runs if k[0] == model and k[1] == bench],
                            key=lambda k: (ARM_ORDER[k[2].split()[0]], k[3])):
                s = summary(runs[k])
                L.append(f"| {model} | {bench} | {k[2]}, τ={k[3]} | {s['p1']:.2f} | {s['p10']:.2f} | {s['solved']}/{s['n']} "
                         f"| {s['trunc']:.1f}% |")
    L += ["", "## Seed noise of Δ pass@1 (τ=1.0)", "",
          "Problems fixed, each problem's samples redrawn from its observed accuracy in both arms, 10k draws.", "",
          "| model | benchmark | arm | Δ pass@1 | SD from seed noise |", "|---|---|---|---|---|"]
    for (model, bench, arm, t) in sorted(runs, key=lambda k: (k[0], k[1], ARM_ORDER[k[2].split()[0]], k[3])):
        base = runs.get((model, bench, "none", 1.0))
        if t != 1.0 or arm == "none" or base is None or sorted(base) != sorted(runs[(model, bench, arm, t)]):
            continue
        rows = runs[(model, bench, arm, t)]
        d = 100 * (scores(rows, sorted(base), 1) - scores(base, sorted(base), 1)).mean()
        L.append(f"| {model} | {bench} | {arm} | {d:+.2f} | {seed_sd(base, rows, f'{model}/{bench}'):.2f} |")
    L += ["", "## Per-problem solve counts (correct samples out of 16 per seed, pooled), AIME/HMMT", ""]
    for model, bench in sorted({(k[0], k[1]) for k in runs if re.match(r"aime|hmmt", k[1])}):
        ks = sorted([k for k in runs if k[0] == model and k[1] == bench],
                    key=lambda k: (ARM_ORDER[k[2].split()[0]], k[3]))
        ids = sorted(set.intersection(*[set(runs[k]) for k in ks]), key=lambda i: (len(i), i))
        L.append(f"**{model} {bench}** (columns: " + "; ".join(f"{k[2]} τ={k[3]}" for k in ks) + ")")
        L.append("")
        L.append("```")
        for i in ids:
            L.append(f"{i.split('/')[-1]:>8s}  " + "  ".join(f"{int(runs[k][i]['c'].sum()):2d}" for k in ks))
        L.append("```")
        L.append("")
    text = "\n".join(L)
    print(text, flush=True)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
