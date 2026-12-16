# LoopCD-Logits, re-run independently on Ouro

Code and per-problem results of our independent check of **LoopCD-Logits** from *"Decoding Looped Transformers Better
for (Almost) Free"* (Liu et al., [arXiv 2610.02185](https://arxiv.org/abs/2610.02185);
[OpenReview](https://openreview.net/forum?id=Cy47kynZ5K)) on the Ouro looped models. Not to be confused with the
EMNLP 2026 paper of the same name (LoopCD, Yu et al., [arXiv 2609.24196](https://arxiv.org/abs/2609.24196)).

Results: [Findings](#findings) below. Short summary: [Hugging Face post](https://huggingface.co/posts/Juicstus/466668333284682). All generated reasoning texts:
[Hugging Face dataset](https://huggingface.co/datasets/Juicstus/loopcd-logits-rerun-ouro).

![Main result](results/loopcd-logits-rerun-ouro_horizontal_compact.png)

The paper's code was not released when we ran this (December 2026), so everything here is our own implementation from
the paper, with the paper's settings (Table A4, k = 1) kept fixed in every run. Full table with the paper's numbers next
to ours: [`results/summary_table.md`](results/summary_table.md).

## Findings

Δ = guided minus our own unguided run of the same model on the same problems, in percentage points, given as fixed /
adaptive rule, with a 95% paired bootstrap CI in brackets (problems resampled with replacement, 10,000 draws). pass@1 =
share of correct samples (16 per problem), averaged over problems. AIME and HMMT have 30 problems each, so one problem is
3.3 points and their CIs are wide. All numbers are in [`results/summary_table.md`](results/summary_table.md) and
[`results/budget_sensitivity.md`](results/budget_sensitivity.md).

### 1. Reasoning: the 2.6B gains replicate, also on benchmarks the settings were not chosen on; the 1.4B AIME 2024 gain does not

Ouro-2.6B-Thinking, Δ pass@1:

| benchmark | ours, fixed | ours, adaptive | paper, fixed / adaptive |
|---|---|---|---|
| AIME 2024 | +6.88 [+1.67, +12.29] | +7.29 [+3.13, +11.88] | +8.74 / +11.45 |
| AIME 2025 | +6.67 [+2.08, +11.88] | +9.17 [+4.17, +14.38] | +8.75 / +7.30 |
| OlympiadBench | +2.51 [+1.67, +3.37] | +2.92 [+2.07, +3.76] | +2.61 / +3.24 |
| AIME 2026 (not in the paper) | +7.92 [+3.54, +12.71] | +9.17 [+3.33, +15.83] | – |
| HMMT Feb 2025 (not in the paper) | +6.04 [+0.42, +12.29] | +8.96 [+3.75, +15.21] | – |
| AMC23 (not in the paper) | +0.63 [-0.78, +2.19] | +1.41 [-0.32, +3.44] | – |
| MATH-500 (not in the paper) | +1.06 [+0.43, +1.70] | +1.26 [+0.66, +1.89] | – |

Ouro-1.4B-Thinking, Δ pass@1:

| benchmark | ours, fixed | ours, adaptive | paper, fixed / adaptive |
|---|---|---|---|
| AIME 2024 | -3.54 [-8.54, +0.62] | -1.88 [-6.67, +2.71] | +6.05 / +8.34 |
| AIME 2025 | +4.17 [-0.42, +9.17] | -1.46 [-6.87, +3.54] | +7.29 / +8.12 |
| OlympiadBench | +2.01 [+1.24, +2.76] | +2.39 [+1.59, +3.20] | +2.48 / +2.21 |
| AIME 2026 (not in the paper) | +4.58 [+1.04, +8.33] | +3.12 [-2.08, +8.96] | – |
| HMMT Feb 2025 (not in the paper) | +3.33 [-0.42, +7.29] | +3.33 [-1.46, +8.75] | – |
| AMC23 (not in the paper) | +4.84 [+0.94, +9.69] | +4.53 [+1.41, +8.28] | – |
| MATH-500 (not in the paper) | +0.89 [+0.26, +1.51] | +0.69 [+0.10, +1.29] | – |

- **2.6B:** +6 to +9 on all four AIME/HMMT sets with both rules, every CI above 0, including AIME 2026 (released
  February 2026, after the Ouro models) and HMMT Feb 2025. AMC23 and MATH-500 are near the ceiling (above 94% unguided).
  The gain is spread over many problems: with the adaptive rule 14 / 17 / 13 / 12 of the 30 problems improve and
  4 / 3 / 3 / 1 get worse (AIME 2024 / 2025 / 2026 / HMMT; per-problem counts from `scripts/analyze_reasoning.py`).
- **1.4B:** the AIME 2024 gain does not reproduce. On AIME 2025 the fixed rule gains less than in the paper (+4.17 vs. +7.29), the
  adaptive rule not at all. OlympiadBench reproduces.
- **Seed noise is small.** All runs are seed 0 with 16 samples per problem. Keeping the problems fixed and redrawing
  each problem's 16 samples from its observed accuracy (both arms, 10k draws) moves Δ by 2.1 / 2.3 points (1 SD) on
  1.4B AIME 2024, against a gap of about 10 points to the paper; on the AIME/HMMT sets the SD is 1.6 to 2.3, on
  MATH-500 and OlympiadBench 0.2 to 0.3 (`scripts/analyze_reasoning.py`). The bootstrap CIs above are wider, as they
  also resample the problems.
- The authors' OpenReview reply cites the mean over AIME 2024, AIME 2025 and OlympiadBench: paper 1.4B +5.27 / +6.22,
  2.6B +6.70 / +7.33; ours 1.4B +0.88 / -0.31, 2.6B +5.35 / +6.46.

### 2. The 2.6B gains are not just temperature or the token limit

- **Temperature.** The paper notes that part of the update acts like a temperature change (Sec. 5.2, App. F.2). We ran
  unguided 2.6B-Thinking at temperature 0.3 / 0.7 / 1.0 / 1.2 on AIME 2024 and 2025; the best is 1.2 on both, picked
  after seeing the results (which favors the unguided side). Guided minus this best temperature: AIME 2024
  +6.25 [+1.46, +11.04] / +6.67 [+3.33, +10.21], AIME 2025 +3.33 [-1.04, +8.13] / +5.83 [+0.21, +11.25].
- **Token limit.** The paper does not state its limit, and it matters: guidance shortens the outputs (2.6B AIME 2024:
  14.0k tokens on average unguided, 11.7k / 11.0k guided), so fewer samples are cut off (8.5% vs. 1.7% / 2.7%), and a
  cut-off sample counts as wrong. Two checks:
  - Among the samples that finished, guided accuracy is still higher (2.6B adaptive: AIME 2024 72.2 vs. 75.4,
    AIME 2025 56.1 vs. 61.5, AIME 2026 62.7 vs. 69.0, HMMT 36.7 vs. 43.0). This is descriptive only: the two arms
    finish different samples.
  - Re-scored as if the limit had been 8k, 12k, 16k, 20k, 24k or 30k tokens, the 2.6B gains on AIME 2024 and 2025 are
    there at every limit with every CI above 0; the 1.4B AIME 2024 gain is absent at every limit (Δ -3.75 to -0.21).

### 3. pass@10 mostly does not move

Δ pass@10 for 2.6B: AIME 2024 -1.25 [-6.11, +1.67] / +0.83 [+0.00, +2.05], AIME 2025 -1.55 [-8.21, +4.95] /
+1.88 [-4.44, +8.37]; the paper reports +5.68 / +5.68 and +5.26 / +3.58. Our guided pass@10 is close to the paper's
(AIME 2024 adaptive 88.72 vs. 88.33); the difference is our higher unguided baseline (87.89 vs. 82.65). Reading:
guidance makes each sample more likely to be correct but hardly adds problems the model cannot already solve in 10
tries. Two limits on that reading: unguided pass@10 is already 82 to 88% on AIME, and with 30 problems the CIs are wide.

### 4. Our unguided baselines are higher than the paper's, our guided 2.6B numbers match

| unguided pass@1 | ours 1.4B / 2.6B | LoopCD paper | Ouro paper (LLM judge) |
|---|---|---|---|
| AIME 2024 | 57.92 / 66.04 | 50.83 / 61.88 | 65.0 / 64.7 |
| OlympiadBench | 69.07 / 73.56 | 61.27 / 64.05 | 71.6 / 76.4 |

Guided 2.6B AIME 2024 adaptive is 73.33 in both, so the smaller gain comes from the baseline (+7.29 vs. +11.45).
Re-scoring at shorter limits, our unguided scores come close to the paper's at 16k tokens (1.4B AIME 2024: 50.83, the
paper's number) to 20k to 24k (2.6B). No single limit fits all four, and the prompt or grader may also differ, so this
does not show which limit the paper used.

### 5. Multiple choice: the paper's benchmarks match, MMLU matches in cloze form, held-out tasks mostly do not gain

- **The paper's seven benchmarks:** our unguided scores are within 0.4 points of the paper's on ARC-Challenge,
  ARC-Easy, HellaSwag, PIQA, SciQ and WinoGrande, and the Δs look alike (e.g. 2.6B HellaSwag +1.68 [+1.29, +2.07] /
  +2.33 [+1.85, +2.81], paper +1.55 / +2.14; 1.4B WinoGrande adaptive -3.08 [-4.97, -1.18], paper -2.45). Mean Δ
  over the seven (MMLU in cloze form): ours 1.4B +0.53 / +0.26, 2.6B +0.83 / +0.99; paper +0.58 / +0.29, +0.84 / +0.95.
- **MMLU (5-shot):** the paper's numbers (unguided 44.45 / 51.09) are consistent with the cloze form (lm-eval
  `mmlu_continuation`, answer text scored): ours 44.99 / 51.17, guided 1.4B +0.85 [+0.51, +1.20] / +0.96 [+0.54, +1.37],
  2.6B +0.83 [+0.45, +1.22] / +1.12 [+0.68, +1.55] (paper +0.90 / +1.22, +0.73 / +1.21). In the standard format
  (answer letter scored, 67.49 / 74.39, as in the Ouro paper) guidance gives small losses: 1.4B -0.48 [-0.88, -0.08] /
  -0.78 [-1.22, -0.33], 2.6B -0.12 [-0.46, +0.21] / -0.42 [-0.80, -0.04].
- **Held out (0-shot, not in the paper):** mostly no gain. Losses on 2.6B CommonsenseQA -4.83 [-6.39, -3.36] /
  -6.96 [-8.76, -5.08] and BoolQ -1.50 [-2.29, -0.67] / -1.96 [-2.78, -1.13], and 1.4B BoolQ adaptive
  -0.83 [-1.47, -0.18]; one gain, 2.6B Social IQa fixed +1.43 [+0.31, +2.56]. OpenBookQA, COPA and the rest are
  within noise.

### What the paper does not state

Token limit, prompt and grader for reasoning (it says "integer matching" for AIME and "symbolic equivalence" for
OlympiadBench), and metric, MMLU format and harness version for multiple choice. Temperature and top-p are given in the
authors' OpenReview reply (1.0 and 0.7, the same as ours). Different choices here may explain part of the differences.
Scope: Ouro only; the paper also uses Huginn, Parcae and Looped-Qwen3.

## Setup in short

- **Reasoning:** Ouro-Thinking models, vLLM 0.26.0 with our model plugin, 16 samples per problem, temperature 1.0,
  top-p 0.7, up to 30,720 new tokens, `math-verify` on the answer after `</think>` (cut-off samples count as wrong).
  Extra: unguided temperature sweep (0.3, 0.7, 1.2) for 2.6B on AIME 2024 and 2025.
- **Multiple choice:** base Ouro models, lm-eval-harness 0.4.13 log-likelihood scoring, the paper's shot counts.
- **Error bars:** every Δ is guided minus our own unguided run on the same problems, with a 95% paired bootstrap CI
  (10,000 draws over problems).
- **Compute invested:** about 1,000 GPU hours.

## Reproduce

Table and figure from the included results (CPU, a few minutes):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
PYTHONPATH=. python scripts/summary_table.py --out results/summary_table.md
PYTHONPATH=. python scripts/fig_main.py --layout full   # also: horizontal, vertical_compact, horizontal_compact
```

Generation (one GPU with ≥ 80 GB for 2.6B at 32K context; image from `Dockerfile.gen`, based on
`vllm/vllm-openai:v0.26.0`, the last vLLM release with Ouro):

```bash
python scripts/run_reasoning.py --model ByteDance/Ouro-2.6B-Thinking --benchmarks aime2024 \
    --arm adaptive --omega-max 1.5 --out-dir results/reasoning30k
python scripts/run_mc.py --model ByteDance/Ouro-1.4B --tasks arc_challenge --shots 25 \
    --omega 0.5 --omega-max 1.0 --out-dir results/mc
```

| path | what |
|---|---|
| `loopcd/core.py` | the guidance rule |
| `loopcd/vllm_ouro.py`, `loopcd/vllm_plugin.py` | Ouro for vLLM 0.26.0, returning guided logits |
| `loopcd/lmeval_model.py`, `loopcd/ouro.py` | Hugging Face / lm-eval path for multiple choice |
| `scripts/` | runs, analysis, table, figure |
| `results/reasoning30k/`, `results/mc/` | per-problem / per-question scores of every run |
| `results/summary_table.md` | all runs next to the paper's numbers |
| `results/budget_sensitivity.md` | AIME re-scored at smaller token limits (8,192 to 30,720) |
| `tests/` | guidance rule, vLLM vs Hugging Face logits, grading |

Note for re-implementers: vLLM's fused add + RMSNorm overwrites the intermediate hidden state in place, so it has to be
cloned before reuse.

## License

Code and results in this repository: MIT, see [LICENSE](LICENSE). The generated texts on Hugging Face are
CC BY-NC-SA 4.0.

## AI use

This check was done together with Claude Opus 5.5 (Anthropic) as a coding agent: implementation, cluster runs,
analysis and figure. What to test and what to conclude was decided by me.
