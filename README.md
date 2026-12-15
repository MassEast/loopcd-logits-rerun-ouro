# LoopCD-Logits, re-run independently on Ouro

Code and per-problem results of our independent check of **LoopCD-Logits** from *"Decoding Looped Transformers Better
for (Almost) Free"* (Liu et al., [arXiv 2610.02185](https://arxiv.org/abs/2610.02185);
[OpenReview](https://openreview.net/forum?id=Cy47kynZ5K)) on the Ouro looped models. Not to be confused with the
EMNLP 2026 paper of the same name (LoopCD, Yu et al., [arXiv 2609.24196](https://arxiv.org/abs/2609.24196)).

**Findings and discussion: post coming soon.** All generated reasoning texts:
[Hugging Face dataset](https://huggingface.co/datasets/Juicstus/loopcd-logits-rerun-ouro).

![Main result](results/loopcd-logits-rerun-ouro_horizontal_compact.png)

The paper's code was not released when we ran this (December 2026), so everything here is our own implementation from
the paper, with the paper's settings (Table A4, k = 1) kept fixed in every run. Full table with the paper's numbers next
to ours: [`results/summary_table.md`](results/summary_table.md).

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
