"""One table with everything: Ouro paper / LoopCD paper / our numbers, reasoning (30720 tokens, strict) and multiple choice.

Usage: PYTHONPATH=. python scripts/summary_table.py [--out FILE.md]
Paper numbers are hard-coded below with their source; ours are recomputed from results/reasoning30k and results/mc.
"?" = our run missing (not finished), "–" = not reported / not run.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from loopcd.metrics import boot_idx
from scripts.analyze_reasoning import load, paired, summary

# Ouro paper (arXiv 2510.25741), Table "Thinking" models (R4): AIME24 p@1/p@10, AIME25 p@1/p@10.
OURO_REASONING = {
    ("Ouro-1.4B-Thinking", "aime2024"): (65.0, 83.3), ("Ouro-1.4B-Thinking", "aime2025"): (46.3, 73.3),
    ("Ouro-2.6B-Thinking", "aime2024"): (64.7, 90.0), ("Ouro-2.6B-Thinking", "aime2025"): (50.3, 76.7),
    ("Ouro-1.4B-Thinking", "olympiadbench"): (71.6, None), ("Ouro-2.6B-Thinking", "olympiadbench"): (76.4, None),
}
# LoopCD (Liu et al., arXiv 2610.02185) Table 1(a), pass@1 / pass@10.
LOOPCD_REASONING = {
    ("Ouro-1.4B-Thinking", "aime2024"): {"none": (50.83, 80.33), "fixed": (56.88, 84.82), "adaptive": (59.17, 88.19)},
    ("Ouro-1.4B-Thinking", "aime2025"): {"none": (38.96, 68.09), "fixed": (46.25, 69.23), "adaptive": (47.08, 70.30)},
    ("Ouro-2.6B-Thinking", "aime2024"): {"none": (61.88, 82.65), "fixed": (70.62, 88.33), "adaptive": (73.33, 88.33)},
    ("Ouro-2.6B-Thinking", "aime2025"): {"none": (49.58, 75.95), "fixed": (58.33, 81.21), "adaptive": (56.88, 79.53)},
    ("Ouro-1.4B-Thinking", "olympiadbench"): {"none": (61.27, 76.69), "fixed": (63.75, 78.66), "adaptive": (63.48, 78.99)},
    ("Ouro-2.6B-Thinking", "olympiadbench"): {"none": (64.05, 78.22), "fixed": (66.66, 79.52), "adaptive": (67.29, 80.08)},
}
# Ouro paper Tables 10/11 (base models, T=4; ARC-C 25, ARC-E 8, HellaSwag 10, MMLU 5, WinoGrande 5 shots).
OURO_MC = {("Ouro-1.4B", "arc_challenge"): 60.92, ("Ouro-1.4B", "arc_easy"): 83.96, ("Ouro-1.4B", "hellaswag"): 74.29,
           ("Ouro-1.4B", "mmlu"): 67.45, ("Ouro-1.4B", "winogrande"): 72.30,
           ("Ouro-2.6B", "arc_challenge"): 66.38, ("Ouro-2.6B", "arc_easy"): 86.95, ("Ouro-2.6B", "hellaswag"): 79.56,
           ("Ouro-2.6B", "mmlu"): 74.60, ("Ouro-2.6B", "winogrande"): 75.53}
# LoopCD Table 2 (none / fixed / adaptive), shots per Table A2.
_T2 = {"Ouro-1.4B": {"arc_challenge": (60.41, 62.29, 61.69), "arc_easy": (84.09, 84.39, 84.26), "sciq": (94.70, 95.30, 95.20),
                     "mmlu": (44.45, 45.35, 45.67), "hellaswag": (74.48, 75.30, 75.57), "winogrande": (70.80, 69.85, 68.35),
                     "piqa": (78.51, 79.05, 78.73)},
       "Ouro-2.6B": {"arc_challenge": (66.21, 68.60, 69.71), "arc_easy": (88.01, 89.10, 89.02), "sciq": (94.20, 94.60, 94.30),
                     "mmlu": (51.09, 51.82, 52.30), "hellaswag": (79.52, 81.07, 81.66), "winogrande": (77.66, 76.87, 75.93),
                     "piqa": (80.25, 80.74, 80.69)}}
LOOPCD_MC = {(m, t): dict(zip(("none", "fixed", "adaptive"), v)) for m, tasks in _T2.items() for t, v in tasks.items()}
# MMLU in cloze form (answer text scored, lm-eval mmlu_continuation): its lm-eval headline metric is acc, and its unguided
# scores match LoopCD's MMLU column (44.45 / 51.09), so LoopCD's MMLU is compared with both our MMLU formats.
for _m in _T2:
    LOOPCD_MC[(_m, "mmlu_continuation")] = LOOPCD_MC[(_m, "mmlu")]
MC_METRIC = {"mmlu_continuation": "acc"}
BENCH = {"aime2024": "AIME 2024", "aime2025": "AIME 2025", "olympiadbench": "OlympiadBench", "aime2026": "AIME 2026 (held out)",
         "hmmt_feb2025": "HMMT Feb25 (held out)", "amc23": "AMC23 (held out)", "math500": "MATH-500 (held out)"}
ARMS = {"Ouro-1.4B-Thinking": ["none", "fixed 0.5", "adaptive 1.0"], "Ouro-2.6B-Thinking": ["none", "fixed 0.5", "adaptive 1.5"]}
B = 10_000


def ci(m, lo, hi):
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def reasoning_rows():
    runs = load(Path("results/reasoning30k"), 30720, "strict")
    L = ["| model | benchmark | arm | Ouro paper p@1 / p@10 | LoopCD paper p@1 / p@10 (Δ p@1) | ours p@1 (Δ [CI]) | ours p@10 (Δ [CI]) | ours cut off |",
         "|---|---|---|---|---|---|---|---|"]
    for model, arms in ARMS.items():
        for bench in BENCH:
            tarms = arms + (["none τ=0.3", "none τ=0.7", "none τ=1.2"] if model.startswith("Ouro-2.6B") and bench in ("aime2024", "aime2025") else [])
            # Interim (runs still finishing): restrict all arms of this model/benchmark to the problems every arm has.
            have = [runs[k] for k in ((model, bench, "none" if a.split()[0] == "none" else a, float(a.split("=")[1]) if "τ" in a else 1.0)
                                      for a in tarms) if k in runs]
            bname = BENCH[bench]
            if have and len({frozenset(r) for r in have}) > 1:
                common = set.intersection(*(set(r) for r in have))
                bname += f" (interim: {len(common)}/{max(len(r) for r in have)} problems shared by all arms)"
                for k in [k for k in runs if k[:2] == (model, bench)]:
                    runs[k] = {i: runs[k][i] for i in common}
            base = runs.get((model, bench, "none", 1.0))
            for arm in tarms:
                a0 = arm.split()[0]
                t = float(arm.split("=")[1]) if "τ" in arm else 1.0
                ouro = OURO_REASONING.get((model, bench)) if arm == "none" else None
                lc = LOOPCD_REASONING.get((model, bench), {}).get(a0) if t == 1.0 else None
                lcd = ""
                if lc and a0 != "none":
                    lcd = f" ({lc[0] - LOOPCD_REASONING[(model, bench)]['none'][0]:+.2f})"
                rows = runs.get((model, bench, "none" if a0 == "none" else arm, t))
                if rows is None:
                    p1, p10, cut = "?", "?", "?"
                else:
                    s = summary(rows)
                    cut = f"{s['trunc']:.1f}%"
                    p1, p10 = f"{s['p1']:.2f}", f"{s['p10']:.2f}"
                    if arm != "none":  # guided and temperature rows: vs our unguided τ=1.0
                        pr = paired(base, rows, f"{model}/{bench}")
                        p1, p10 = f"{p1} ({ci(*pr[1])})", f"{p10} ({ci(*pr[10])})"
                L.append(f"| {model.replace('Ouro-', '').replace('-Thinking', '-T')} | {bname} | {arm} "
                         f"| {(f'{ouro[0]:.1f} / ' + (f'{ouro[1]:.1f}' if ouro[1] else '–')) if ouro else '–'} "
                         f"| {f'{lc[0]:.2f} / {lc[1]:.2f}{lcd}' if lc else '–'} | {p1} | {p10} | {cut} |")
    return L


def a_shots(jf):
    return int(jf.stem.rsplit("_", 1)[1].removesuffix("shot"))


def mc_rows():
    L = ["| model | task | metric | n | arm | Ouro paper | LoopCD paper (Δ) | ours (Δ [CI]) |", "|---|---|---|---|---|---|---|---|"]
    files = sorted(Path("results/mc").glob("*.json"), key=lambda f: (f.name.split("_")[0], (f.name.split("_", 1)[0], f.stem.split("_", 1)[1].rsplit("_", 1)[0]) not in LOOPCD_MC,
                                                               "arc_challenge" not in f.name, f.name))
    for jf in files:
        d = json.loads(jf.read_text())
        task = jf.stem.split("_", 1)[1].rsplit("_", 1)[0]
        model = d["args"]["model"].split("/")[-1]
        pa = d["per_arm"]
        m = MC_METRIC.get(task, "acc_norm" if "acc_norm" in pa["none"]["per_doc"][0] else "acc")
        x = {arm: np.array([r[m] for r in sorted(pa[arm]["per_doc"], key=lambda r: r["doc_id"])]) for arm in pa}
        n = len(x["none"])
        idx = boot_idx(jf.stem, n, B)
        name = f"{task} {a_shots(jf)}-shot" + ("" if (model, task) in LOOPCD_MC else " (held out)")
        for arm, label in (("none", "none"), ("fixed", f"fixed {d['args']['omega']}"), ("adaptive", f"adaptive {d['args']['omega_max']}")):
            lc = LOOPCD_MC.get((model, task), {}).get(arm)
            lcs = "–" if lc is None else (f"{lc:.2f}" if arm == "none" else f"{lc:.2f} ({lc - LOOPCD_MC[(model, task)]['none']:+.2f})")
            ouro = OURO_MC.get((model, task)) if arm == "none" else None
            ours = f"{100 * x[arm].mean():.2f}"
            if arm != "none":
                diff = 100 * (x[arm] - x["none"])
                ours += f" ({ci(diff.mean(), *np.percentile(diff[idx].mean(1), [2.5, 97.5]))})"
            L.append(f"| {model.replace('Ouro-', '')} | {name} | {m} | {n} | {label} | {f'{ouro:.2f}' if ouro else '–'} "
                     f"| {lcs} | {ours} |")
    return L


def best_temperature_rows():
    """Guided (τ=1.0) vs the best unguided temperature, where we ran a temperature sweep. The best τ is picked by p@1
    after seeing the results, which favors the unguided side."""
    runs = load(Path("results/reasoning30k"), 30720, "strict")
    L = ["| model | benchmark | best unguided τ | its p@1 | arm | guided p@1 | Δ vs best τ [CI] |", "|---|---|---|---|---|---|---|"]
    for model, arms in ARMS.items():
        for bench in BENCH:
            temps = {k[3]: runs[k] for k in runs if k[:3] == (model, bench, "none")}
            if len(temps) < 2:
                continue
            t_best = max(temps, key=lambda t: summary(temps[t])["p1"])
            for arm in arms[1:]:
                rows = runs[(model, bench, arm, 1.0)]
                pr = paired(temps[t_best], rows, f"{model}/{bench}")
                L.append(f"| {model.replace('Ouro-', '').replace('-Thinking', '-T')} | {BENCH[bench]} | {t_best} "
                         f"| {summary(temps[t_best])['p1']:.2f} | {arm} | {summary(rows)['p1']:.2f} | {ci(*pr[1])} |")
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    L = ["### Reasoning (Ouro-Thinking, 16 samples/problem, max 30720 new tokens, strict grading, τ=1.0 unless stated)", "",
         *reasoning_rows(), "",
         "p@1 = share of correct samples, averaged over problems (mean over 16 samples per problem); p@10 = unbiased pass@k estimator from the 16 samples.",
         "Δ = ours vs our own unguided τ=1.0 run of the same model/benchmark (not vs the papers), also for the τ rows; "
         "[95% paired bootstrap CI]: resample problems with replacement (same problems for both runs), 10k draws. "
         "LoopCD Δ = their guided − their unguided.",
         "Ouro paper uses its own (LLM-judge) evaluation and states no token budget; LoopCD states neither.", "",
         "#### Guided vs the best unguided temperature (2.6B-T, AIME 2024/2025)", "", *best_temperature_rows(), "",
         "Best τ of 0.3 / 0.7 / 1.0 / 1.2 by p@1, picked after seeing the results (favors the unguided side); same paired bootstrap.", "",
         "### Multiple choice (base models, lm-eval log-likelihood, bf16)", "", *mc_rows(), "",
         "Δ = ours vs our own unguided run; [95% paired bootstrap CI over questions, 10k draws].",
         "mmlu = standard lm-eval MMLU (answer letter scored); mmlu_continuation = cloze form (answer text scored, acc as lm-eval "
         "reports it). LoopCD's MMLU numbers are shown next to both; their unguided scores match the cloze form.",
         "Ouro paper reports CommonsenseQA only 10-shot (Tables 10/11: 75.43 / 81.65), not comparable to our 0-shot."]
    text = "\n".join(L)
    print(text, flush=True)
    if a.out:
        a.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
