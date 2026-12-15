"""Main figure for sharing: Δ pass@1 (guided − our unguided, τ=1.0) with 95% paired bootstrap CIs, per model and benchmark,
next to the Δ LoopCD (Liu et al., arXiv 2610.02185) report, plus the best unguided temperature for 2.6B-T on AIME.

Usage: PYTHONPATH=. python scripts/fig_main.py [--layout full|horizontal|vertical_compact|horizontal_compact] [--out PATH]
  full              everything stacked, long notes (README / HF paper page): results/loopcd-logits-rerun-ouro.png
  horizontal        reasoning and multiple choice side by side, notes below: ..._horizontal.png
  vertical_compact  stacked, slimmer header and shorter notes (social posts): ..._vertical_compact.png
  horizontal_compact  side by side with the slimmer header and shorter notes: ..._horizontal_compact.png
Runs that are not finished yet show as "running".
"""

import argparse
import json
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from loopcd.metrics import boot_idx
from scripts.analyze_reasoning import load, paired
from scripts.summary_table import LOOPCD_MC, LOOPCD_REASONING, MC_METRIC

BENCH = [("aime2024", "AIME 2024"), ("aime2025", "AIME 2025"), ("olympiadbench", "OlympiadBench"),
         ("aime2026", "AIME 2026"), ("hmmt_feb2025", "HMMT Feb 2025"), ("amc23", "AMC23"), ("math500", "MATH-500")]
N_PAPER = 3  # first three are in the LoopCD paper, the rest are held out
# Multiple choice: the paper's seven (Table 2, shots per Table A2), then our held-out tasks.
MC_PAPER = [("arc_challenge_25shot", "ARC-Challenge"), ("arc_easy_8shot", "ARC-Easy"), ("hellaswag_10shot", "HellaSwag"),
            ("winogrande_5shot", "WinoGrande"), ("piqa_0shot", "PIQA"), ("sciq_0shot", "SciQ"),
            ("mmlu_continuation_5shot", "MMLU (cloze)"), ("mmlu_5shot", "MMLU (standard)")]
# MMLU twice: the cloze form (answer text scored) matches the paper's unguided MMLU scores, so the paper's Δs are drawn there;
# the standard form (answer letter scored, as in the Ouro paper) gets no paper diamonds.
NO_PAPER_DIAMONDS = {"mmlu_5shot"}
MC_TASKS = MC_PAPER + [("boolq_0shot", "BoolQ"), ("commonsense_qa_0shot", "CommonsenseQA"), ("copa_0shot", "COPA"),
                       ("openbookqa_0shot", "OpenBookQA"), ("social_iqa_0shot", "Social IQa")]
MODELS = {"Ouro-1.4B-Thinking": ("Ouro-1.4B-Thinking", "fixed 0.5", "adaptive 1.0"),
          "Ouro-2.6B-Thinking": ("Ouro-2.6B-Thinking", "fixed 0.5", "adaptive 1.5")}
# Validated with the dataviz skill's validate_palette.js (light): all checks pass.
C = {"fixed": "#2a78d6", "adaptive": "#eb6834", "temp": "#8a8984", "ink": "#0b0b0b", "ink2": "#52514e",
     "grid": "#e6e5e1", "surface": "#ffffff", "band": "#f4f1fb", "page": "#e6e0f4", "card_edge": "#d2c8ea", "accent": "#4a3592"}


def collect():
    runs = load(Path("results/reasoning30k"), 30720, "strict")
    out = {}
    for model, (_, fx, ad) in MODELS.items():
        for bench, _ in BENCH:
            keys = [k for k in runs if k[:2] == (model, bench)]
            common = set.intersection(*(set(runs[k]) for k in keys))
            n_full = max(len(runs[k]) for k in keys)
            sub = {k: {i: runs[k][i] for i in common} for k in keys}
            base = sub[(model, bench, "none", 1.0)]
            row = {"interim": len(common) < n_full, "n": len(common), "n_full": n_full}
            for name, arm in (("fixed", fx), ("adaptive", ad)):
                row[name] = paired(base, sub[(model, bench, arm, 1.0)], f"{model}/{bench}")[1]
            temps = [k for k in keys if k[2] == "none" and k[3] != 1.0]
            if temps:  # best unguided temperature by Δ p@1
                row["temp"] = max(((k[3], paired(base, sub[k], f"{model}/{bench}")[1]) for k in temps), key=lambda x: x[1][0])
            lc = LOOPCD_REASONING.get((model, bench))
            if lc:
                row["loopcd"] = {a: lc[a][0] - lc["none"][0] for a in ("fixed", "adaptive")}
            out[(model, bench)] = row
    return out


def collect_mc():
    """Δ accuracy (guided − unguided, same questions) with 95% paired bootstrap CI over questions, per base model and task."""
    out = {}
    for model in ("Ouro-1.4B", "Ouro-2.6B"):
        for task, _ in MC_TASKS:
            f = Path(f"results/mc/{model}_{task}.json")
            if not f.exists():  # run not finished yet
                continue
            d = json.loads(f.read_text())
            pa = d["per_arm"]
            m = MC_METRIC.get(task.rsplit("_", 1)[0], "acc_norm" if "acc_norm" in pa["none"]["per_doc"][0] else "acc")
            x = {arm: 100 * np.array([r[m] for r in sorted(pa[arm]["per_doc"], key=lambda r: r["doc_id"])]) for arm in pa}
            idx = boot_idx(f.stem, len(x["none"]))
            row = {"omega": d["args"]["omega"], "omega_max": d["args"]["omega_max"]}
            for arm in ("fixed", "adaptive"):
                diff = x[arm] - x["none"]
                row[arm] = (diff.mean(), *np.percentile(diff[idx].mean(1), [2.5, 97.5]))
            lc = LOOPCD_MC.get((model, task.rsplit("_", 1)[0]))
            if lc and task not in NO_PAPER_DIAMONDS:
                row["loopcd"] = {arm: lc[arm] - lc["none"] for arm in ("fixed", "adaptive")}
            out[(model, task)] = row
    return out


def panel(ax, rows, ys, n_paper, title, subtitle, held_out_label):
    """One dot-and-CI panel: rows[i] has 'fixed'/'adaptive' = (Δ, lo, hi), optional 'loopcd' and 'temp'."""
    ax.set_facecolor("none")
    ax.axhspan(ys[n_paper - 1] - 0.5, ys[0] + 0.62, color=C["band"], zorder=0, lw=0)
    ax.axvline(0, color=C["ink2"], lw=1, zorder=1)
    ax.grid(axis="x", color=C["grid"], lw=1)
    ax.set_axisbelow(True)
    for r, y in zip(rows, ys):
        if r is None:  # run not finished yet
            ax.text(0.4, y, "running", fontsize=9, color=C["ink2"], va="center", style="italic")
            continue
        for name, dy in (("fixed", 0.15), ("adaptive", -0.15)):
            m, lo, hi = r[name]
            ax.plot([lo, hi], [y + dy] * 2, color=C[name], lw=2, solid_capstyle="round", zorder=2)
            ax.plot(m, y + dy, "o", ms=8, color=C[name], mec=C["surface"], mew=2, zorder=3)
            if "loopcd" in r:
                ax.plot(r["loopcd"][name], y + dy, "D", ms=7, mfc="none", mec=C[name], mew=1.6, zorder=4)
        if "temp" in r:
            t, (m, lo, hi) = r["temp"]
            ax.plot([lo, hi], [y + 0.42] * 2, color=C["temp"], lw=1.5, zorder=2)
            ax.plot(m, y + 0.42, "s", ms=6, color=C["temp"], mec=C["surface"], mew=1.5, zorder=3)
    t_title = ax.text(0, 1.0, title, transform=ax.transAxes, fontsize=13, fontweight="semibold", color=C["ink"], va="bottom")
    t_title.set_transform(ax.transAxes + plt.matplotlib.transforms.ScaledTranslation(0, 0.26, ax.figure.dpi_scale_trans))
    ax.text(0, 1.0, subtitle, transform=ax.transAxes, fontsize=9.5, color=C["ink2"], va="bottom").set_transform(
        ax.transAxes + plt.matplotlib.transforms.ScaledTranslation(0, 0.05, ax.figure.dpi_scale_trans))
    labels = [ax.text(-9.7, y, txt, fontsize=8, color=C["ink2"], va="center", fontweight="bold", zorder=5,
                      bbox=dict(fc=C["surface"], ec="none", pad=1.5))
              for y, txt in ((ys[0] + 0.66, "IN THE PAPER"), (ys[n_paper] + 0.66, held_out_label))]
    ax.set_xlim(-10, 17)
    ax.set_ylim(ys[-1] - 0.6, ys[0] + 0.95)
    for s_ in ("top", "right", "left"):
        ax.spines[s_].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=11.5)
    ax.tick_params(axis="x", labelsize=10)
    return {"title": t_title, "held_out": labels[1]}


# Numbered findings: badge colours (green = replicates, red = does not, amber = losses), used in the summary line and in the panels.
FINDINGS = [("#2f7d4f", "2.6B reasoning gains replicate"), ("#b0352f", "1.4B AIME 2024 gain does not"),
            ("#a8701a", "Mostly no gain on held-out multiple choice or standard MMLU")]


def badge(fig, x, y, i, transform=None, size=9.5):
    """Circled number i (1-based) in its finding colour, centred at (x, y)."""
    return fig.text(x, y, str(i), transform=transform or fig.transFigure, fontsize=size, fontweight="bold", color="white",
                    ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.28", fc=FINDINGS[i - 1][0], ec="none"))


def right_of(fig, artist, pad_in=0.16):
    """Figure x just right of an artist, plus a pad in inches (measured with the renderer, no full redraw)."""
    x1 = fig.transFigure.inverted().transform(artist.get_window_extent(fig.canvas.get_renderer()))[1, 0]
    return x1 + pad_in / fig.get_figwidth()


# Layouts, all sizes in inches. Sections: (kind, left, right, top of plot area, plot height); top of plot area is below the
# section label (0.62) and the panel titles. The header is drawn across the full width.
LAYOUTS = {
    "full": dict(W=12.0, compact=False, sections=[("r", 0, 12, 3.65, 4.0), ("m", 0, 12, 9.3, 5.4)], notes_top=15.42,
                 note_cols=[(0, 6), (6, 12)]),
    "horizontal": dict(W=20.0, compact=False, sections=[("r", 0, 10, 3.65, 5.8), ("m", 10, 20, 3.65, 5.8)], notes_top=10.17,
                       note_cols=[(0, 10), (10, 20)]),
    "vertical_compact": dict(W=11.0, compact=True, sections=[("r", 0, 11, 2.95, 3.4), ("m", 0, 11, 7.95, 4.65)],
                             notes_top=13.3, note_cols=[(0, 5.5), (5.5, 11)]),
    "horizontal_compact": dict(W=18.0, compact=True, sections=[("r", 0, 9, 2.95, 4.55), ("m", 9, 18, 2.95, 4.55)],
                               notes_top=8.22, note_cols=[(0, 9), (9, 18)]),
}
LONG_NOTES = {
    "shared": ("Error bars (95% CI):", "paired bootstrap over problems; nothing is re-run. Each problem has its own Δ: the share of "
               "correct answers with guidance minus without. We draw as many problems as the benchmark has, with replacement (some "
               "twice, some not at all), average their Δs, and repeat this 10,000 times; the middle 95% of these averages is the "
               "interval. It shows how much the Δ would change with a different set of problems of the same kind. Both runs are "
               "scored on the same drawn problems, so a draw with many hard problems lowers both alike and barely moves Δ. AIME and HMMT have only 30 problems, so one problem "
               "moves pass@1 by 3.3 points and their intervals are wide. Multiple choice: the same over questions."),
    "gray": ("Gray:", "unguided 2.6B-Thinking at temperature 0.3, 0.7 and 1.2, to test whether a temperature change alone gives "
             "the gain. Shown is the best τ, which is {t} on both AIME sets; picked after seeing the results, which favors this "
             "baseline."),
    "r": [("Answers:", "16 samples per problem at temperature 1.0 and top-p 0.7 (the Ouro paper's settings), up to 30,720 new "
           "tokens (the models' full 32K context). Prompt: chat template plus \u201cPlease reason step by step, and put your final "
           "answer within \\boxed{}.\u201d"),
          ("Scoring:", "math-verify on the answer after </think>; an answer cut off before </think> counts as wrong. pass@1 is "
           "the share of correct answers, averaged over problems."),
          ("Not defined in the paper:", "token limit, prompt and grader (it says only \u201cinteger matching\u201d for AIME and "
           "\u201csymbolic equivalence\u201d for OlympiadBench). Temperature and top-p are only in the authors' OpenReview reply "
           "(1.0 / 0.7, the same as ours).")],
    "m": [("Answers:", "no sampling. lm-eval-harness 0.4.13 scores each answer option by its log-likelihood; the highest-scoring "
           "option is the answer."),
          ("Scoring:", "accuracy as in lm-eval (length-normalized acc_norm where it has one). The paper's benchmarks with its shot "
           "counts (Table A2), the held-out tasks 0-shot (lm-eval defaults)."),
          ("MMLU twice:", "cloze (the answer text is scored, lm-eval mmlu_continuation, acc), whose unguided scores match the "
           "paper's (ours 44.99 / 51.17, paper 44.45 / 51.09), so the paper's Δs are drawn there; and standard (the answer letter "
           "is scored, 67.49 / 74.39, as in the Ouro paper: 67.45 / 74.60)."),
          ("Not defined in the paper:", "the metric, the MMLU format and the harness version.")],
}
SHORT_NOTES = {
    "shared": ("Error bars (95% CI):", "paired bootstrap: the problem set is resampled with replacement 10,000 times (nothing "
               "re-run), so the bar shows how much Δ would move with other problems of the same kind. AIME and HMMT have 30 "
               "problems: one problem = 3.3 points."),
    "gray": ("Gray:", "unguided 2.6B-Thinking at temperature 0.3, 0.7, 1.2; the best is shown ({t} on both AIME sets, picked "
             "after seeing the results)."),
    "r": [("Setup:", "16 samples per problem, temperature 1.0, top-p 0.7 (Ouro paper), up to 30,720 new tokens, math-verify on "
           "the answer after </think>."),
          ("Not defined in the paper:", "token limit, prompt, grader (temperature/top-p only in the OpenReview reply, same as "
           "ours).")],
    "m": [("Setup:", "lm-eval-harness 0.4.13 log-likelihood scoring, acc_norm where it exists; the paper's shot counts, "
           "held-out tasks 0-shot."),
          ("MMLU:", "cloze (answer text scored) matches the paper's unguided scores; standard (answer letter) is Ouro "
           "paper's format."),
          ("Not defined in the paper:", "metric, MMLU format, harness version.")],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--layout", choices=list(LAYOUTS), default="full")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out is None:
        a.out = Path("results/loopcd-logits-rerun-ouro" + ("" if a.layout == "full" else f"_{a.layout}") + ".png")
    L = LAYOUTS[a.layout]
    W, compact = L["W"], L["compact"]
    data, mc = collect(), collect_mc()
    # Inter (SIL OFL, bundled in fonts/) so the figure renders the same everywhere.
    for f in Path("fonts").glob("*.ttf"):
        fm.fontManager.addfont(str(f))
    plt.rcParams.update({"font.family": "Inter", "mathtext.fontset": "custom", "mathtext.rm": "Inter",
                         "mathtext.it": "Inter:italic",
                         "font.size": 11, "axes.edgecolor": C["grid"], "xtick.color": C["ink2"],
                         "ytick.color": C["ink"], "axes.labelcolor": C["ink2"], "mathtext.default": "regular"})
    H = L["notes_top"] + 4.5  # generous; the image is cropped to the end of the notes below
    fx = lambda inch: inch / W  # noqa: E731
    fy = lambda inch: 1 - inch / H  # noqa: E731
    fig = plt.figure(figsize=(W, H), facecolor=C["page"])
    x0 = fx(0.36)
    best_t = sorted({data[k]["temp"][0] for k in data if "temp" in data[k]})
    assert len(best_t) == 1, best_t  # one value in the notes only works if it is the same τ everywhere
    best_t = best_t[0]

    # Sections: a white card with a label, two panels (one per model) and an x-axis label.
    ylab_in, gap_in, rmargin_in = 1.74, 0.42, 0.42
    sec_axes = {}
    for kind, xl, xr, top, h in L["sections"]:
        label = {"r": "REASONING: Ouro-Thinking models, math benchmarks",
                 "m": "MULTIPLE CHOICE: Ouro base models, log-likelihood scoring"}[kind]
        fig.text(fx(xl + 0.36), fy(top - 0.62), label, fontsize=9, fontweight="bold", color=C["accent"], va="bottom")
        top_in, bot_in = top - 0.88, top + h + 0.68
        fig.patches.append(plt.matplotlib.patches.FancyBboxPatch(
            (fx(xl + 0.15), fy(bot_in)), fx(xr - xl - 0.3), (bot_in - top_in) / H, boxstyle="round,pad=0,rounding_size=0.012",
            transform=fig.transFigure, fc=C["surface"], ec=C["card_edge"], lw=0.8, zorder=-10, mutation_aspect=W / H))
        pw_in = (xr - xl - ylab_in - gap_in - rmargin_in) / 2
        axes = [fig.add_axes((fx(xl + ylab_in + i * (pw_in + gap_in)), fy(top + h), fx(pw_in), h / H)) for i in (0, 1)]
        axes[1].sharey(axes[0])
        if kind == "r":
            ys = np.arange(len(BENCH))[::-1].astype(float)
            ys[N_PAPER:] -= 0.8  # gap between paper and held-out benchmarks
            arts = [panel(ax, [data[(model, b)] for b, _ in BENCH], ys, N_PAPER, model,
                          f"fixed ω = {fx_.split()[1]}, adaptive $ω_{{max}}$ = {ad.split()[1]} (paper Table A4)",
                          "HELD OUT: NOT IN THE PAPER") for ax, (model, (_, fx_, ad)) in zip(axes, MODELS.items())]
            axes[0].set_yticks(ys, [name for _, name in BENCH])
            xlab = "Δ pass@1 vs. our own unguided run (percentage points), 95% paired bootstrap CI"
        else:
            ys = np.arange(len(MC_TASKS))[::-1].astype(float)
            ys[len(MC_PAPER):] -= 0.8
            arts = []
            for ax, model in zip(axes, ("Ouro-1.4B", "Ouro-2.6B")):
                r0 = mc[(model, MC_TASKS[0][0])]
                arts.append(panel(ax, [mc.get((model, t)) for t, _ in MC_TASKS], ys, len(MC_PAPER), model,
                                  f"fixed ω = {r0['omega']:.1f}, adaptive $ω_{{max}}$ = {r0['omega_max']:.1f} (paper Table A4)",
                                  "HELD OUT: NOT IN THE PAPER"))
            axes[0].set_yticks(ys, [name for _, name in MC_TASKS])
            xlab = "Δ accuracy vs. our own unguided run (percentage points), 95% paired bootstrap CI"
        axes[1].tick_params(axis="y", labelleft=False)
        fig.text(fx(xl + ylab_in + pw_in + gap_in / 2), fy(top + h + 0.42), xlab, ha="center", fontsize=10.5 if not compact else 9.5,
                 color=C["ink2"])
        sec_axes[kind] = (axes, arts, ys)

    # Badges in the panels: (1) 2.6B reasoning title, (2) 1.4B AIME 2024 row, (3) the held-out multiple-choice labels and MMLU (standard).
    axes, arts, ys = sec_axes["r"]
    t26 = arts[1]["title"]
    bb = fig.transFigure.inverted().transform(t26.get_window_extent(fig.canvas.get_renderer()))
    badge(fig, right_of(fig, t26), (bb[0, 1] + bb[1, 1]) / 2 - 0.001, 1)
    badge(fig, 10.2, ys[0], 2, transform=axes[0].transData)
    axes, arts, ys = sec_axes["m"]
    for ax, art in zip(axes, arts):
        h_ = art["held_out"]
        x_zero = fig.transFigure.inverted().transform(ax.transData.transform((0, 0)))[0]
        bx = max(right_of(fig, h_, 0.14), x_zero + fx(0.26))
        for y_ in (h_.get_position()[1], ys[len(MC_PAPER) - 1]):  # held-out label and the MMLU (standard) row
            badge(fig, bx, y_, 3, transform=plt.matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData),
                  size=8)

    # Name clash (two papers called LoopCD): a slim light-red strip along the top edge.
    red, red_bg = "#8c3a33", "#fbefed"
    strip = 0.32
    fig.patches.append(plt.Rectangle((0, fy(strip)), 1, strip / H, transform=fig.transFigure, fc=red_bg, ec="none", zorder=0))
    fig.add_artist(plt.Line2D([0, 1], [fy(strip)] * 2, transform=fig.transFigure, color="#ecc5c0", lw=0.8))
    lead = fig.text(x0, fy(strip / 2), "Not to be confused with", fontsize=9 if not compact else 8, color=red,
                    fontweight="semibold", va="center")
    fig.text(right_of(fig, lead, 0.05), fy(strip / 2), "the EMNLP 2026 paper of the same name, \u201cLoopCD: Loop-wise "
             "Contrastive Decoding\u2026\u201d (Yu, So & Park, arXiv 2609.24196)", fontsize=9 if not compact else 8, color=red,
             va="center")

    # Headline, numbered findings, which paper we checked, legend.
    if not compact:
        y_title, y_sum, sum_fs, y_cite, leg = 0.58, 1.15, 14.5, (1.45, 1.66, 1.87), dict(y=2.12, ncol=3, fs=11.5)
    else:
        y_title, y_sum, sum_fs, y_cite, leg = 0.5, 1.02, 12.5, (1.28, 1.47), dict(y=1.68, ncol=5, fs=10)
    fig.text(x0, fy(y_title), "LoopCD-Logits, re-run independently", family="Inter Display", fontsize=25 if not compact else 22,
             fontweight="bold", color=C["ink"], va="top")
    while True:  # shrink the findings line until it ends inside the right margin
        x, drawn = x0 + fx(0.11), []
        for i, (_, txt) in enumerate(FINDINGS, 1):
            drawn.append(badge(fig, x, fy(y_sum), i, size=9.5 if not compact else 8.5))
            t = fig.text(x + fx(0.19), fy(y_sum), txt, family="Inter Display", fontsize=sum_fs, fontweight="medium",
                         color=C["ink"], va="center")
            drawn.append(t)
            x = right_of(fig, t, 0.42 if not compact else 0.32)
        if right_of(fig, t, 0) <= 1 - x0:
            break
        for art in drawn:
            art.remove()
        sum_fs -= 0.5
    print(f"findings line at {sum_fs} pt", flush=True)
    if not compact:
        cite = ["LoopCD-Logits is the method from \u201cDecoding Looped Transformers Better for (Almost) Free\u201d",
                "Liu et al., arXiv 2610.02185 \u00b7 ICLR 2027 submission: openreview.net/forum?id=Cy47kynZ5K",
                "The paper's code is not released; our setup is detailed at the bottom. Compute used here: ~1,000 GPU hours."]
        for y_, txt, fs_, col in zip(y_cite, cite, (10.5, 9.5, 9.5), (C["ink"], C["ink2"], C["ink2"])):
            fig.text(x0, fy(y_), txt, fontsize=fs_, color=col, va="top")
    else:
        cite = ["Method from \u201cDecoding Looped Transformers Better for (Almost) Free\u201d, Liu et al., arXiv 2610.02185 "
                "(ICLR 2027 submission, openreview.net/forum?id=Cy47kynZ5K)",
                "The paper's code is not released; our setup is in the notes below. Compute used here: ~1,000 GPU hours."]
        for y_, txt, col in zip(y_cite, cite, (C["ink"], C["ink2"])):
            fig.text(x0, fy(y_), txt, fontsize=8.5, color=col, va="top")
    handles = [plt.Line2D([], [], color=C["fixed"], marker="o", ms=8, mec=C["surface"], mew=2, lw=2, label="ours, fixed ω"),
               plt.Line2D([], [], color=C["adaptive"], marker="o", ms=8, mec=C["surface"], mew=2, lw=2, label="ours, adaptive ω"),
               plt.Line2D([], [], color=C["fixed"], marker="D", ms=7, mfc="none", mew=1.6, lw=0, label="paper, fixed ω"),
               plt.Line2D([], [], color=C["adaptive"], marker="D", ms=7, mfc="none", mew=1.6, lw=0, label="paper, adaptive ω"),
               plt.Line2D([], [], color=C["temp"], marker="s", ms=6, lw=1.5, label="ours, unguided, tuned temperature")]
    if leg["ncol"] == 5:  # one row: put each "ours" next to its "paper"
        handles = [handles[i] for i in (0, 2, 1, 3, 4)]
    fig.legend(handles=handles, loc="upper center", ncol=leg["ncol"], frameon=False, fontsize=leg["fs"],
               bbox_to_anchor=(0.5, fy(leg["y"])), columnspacing=2.2 if not compact else 1.4, handlelength=2.4)

    # Notes: shared bullets across the full width, then a REASONING and a MULTIPLE CHOICE column (labelled like the sections).
    notes = SHORT_NOTES if compact else LONG_NOTES
    fs, gap_n, lead = (8.5, 0.08, 1.5) if not compact else (8.0, 0.03, 1.3)
    line_in = fs * lead / 72

    def bullet(x, y_in, head, body, x_max):
        """Bullet with a bold lead-in; the body wraps word by word at x_max (measured, not counted in characters)."""
        fig.text(x, fy(y_in), "\u2022", fontsize=fs, color=C["ink2"], va="top")
        h_ = fig.text(x + fx(0.144), fy(y_in), head, fontsize=fs, fontweight="semibold", color=C["ink"], va="top")
        xs, line = right_of(fig, h_, 0.05), ""
        for w in body.split() + [None]:
            trial = (line + " " + w).strip() if w else line
            t = fig.text(xs, fy(y_in), trial, fontsize=fs, color=C["ink2"], va="top")
            if w is not None and right_of(fig, t, 0) <= x_max:
                t.remove()
                line = trial
                continue
            t.remove()
            fig.text(xs, fy(y_in), line, fontsize=fs, color=C["ink2"], va="top")
            if w is None:
                break
            y_in, xs, line = y_in + line_in, x + fx(0.144), w
        return y_in + line_in + gap_n

    nt = L["notes_top"]
    fig.text(x0, fy(nt + 0.18), "NOTES", fontsize=9, fontweight="bold", color=C["accent"], va="top")
    full = 1 - x0
    y_in = bullet(x0, nt + (0.42 if not compact else 0.38), *notes["shared"], full)
    y_in = bullet(x0, y_in, notes["gray"][0], notes["gray"][1].format(t=f"{best_t:g}"), full) + (0.06 if not compact else 0.03)
    notes_end = 0.0
    for (cl, cr), kind in zip(L["note_cols"], ("r", "m")):
        xc = fx(cl + 0.36)
        fig.text(xc, fy(y_in), {"r": "REASONING", "m": "MULTIPLE CHOICE"}[kind], fontsize=fs, fontweight="bold",
                 color=C["accent"], va="top")
        yy = y_in + (0.24 if not compact else 0.21)
        for head, body in notes[kind]:
            yy = bullet(xc, yy, head, body, fx(cr - 0.36))
        notes_end = max(notes_end, yy)
    fig.savefig(a.out, dpi=200, facecolor=C["page"])
    # The height is set generously; crop the page to the end of the notes plus a margin (notes length depends on wrapping).
    assert notes_end + 0.22 <= H, (notes_end, H)
    im = Image.open(a.out)
    im.crop((0, 0, im.width, round((notes_end + 0.22) * 200))).save(a.out)
    print(f"wrote {a.out} ({im.width}x{round((notes_end + 0.22) * 200)} px)", flush=True)
    if a.layout == "full":
        for k, r in {**data, **mc}.items():
            print(k, {n: tuple(round(float(v), 2) for v in r[n]) for n in ("fixed", "adaptive")}, flush=True)


if __name__ == "__main__":
    main()
