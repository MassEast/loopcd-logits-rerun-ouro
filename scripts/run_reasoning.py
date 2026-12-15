"""Sampled maths reasoning with vLLM (Ouro-Thinking), one LoopCD arm and one temperature per run.

16 samples per problem; pass@1 / pass@10 with the unbiased estimator (LoopCD App. B.2).
Default sampling = Ouro paper's reasoning settings (arXiv 2510.25741, Sec. 5.2 / Table 17): temperature 1.0, top_p 0.7.
Neither paper states a generation limit for reasoning (Ouro's max_new_tokens=8192 is its safety eval, Sec. 7.1).
Default 30720 new tokens: prompt + response fit Ouro-Thinking's 32K SFT context (model card), max_model_len 32768.
At 8192, 65-80% of AIME/HMMT samples were cut off mid-reasoning (2026-12-03 runs).

Writes <out-dir>/<tag>.json (per-problem correctness, lengths, finish reasons, summary) and
<out-dir>/<tag>.completions.jsonl.gz (all texts).
"""

import argparse
import gzip
import json
import os
import time
from pathlib import Path


# vLLM spawns its engine process (CUDA is already initialised), which re-imports this file:
# everything must sit behind the __main__ guard.
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--benchmarks", required=True, help="comma-separated, see loopcd/benchmarks.py")
    p.add_argument("--arm", choices=["none", "fixed", "adaptive"], required=True)
    p.add_argument("--omega", type=float)
    p.add_argument("--omega-max", type=float)
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=30720)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--chunk", type=int, default=64, help="problems per vLLM call (progress granularity)")
    p.add_argument("--limit", type=int)
    p.add_argument("--start", type=int, help="problem range [start, end) of each benchmark, for splitting long benchmarks into parts")
    p.add_argument("--end", type=int)
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    assert (a.arm == "fixed") == (a.omega is not None) and (a.arm == "adaptive") == (a.omega_max is not None)

    # Must be set before vLLM spawns workers: read by loopcd/vllm_plugin.py and loopcd/vllm_ouro.py.
    os.environ["LOOPCD_ARM"] = a.arm
    os.environ["LOOPCD_K"] = str(a.k)
    if a.omega is not None:
        os.environ["LOOPCD_OMEGA"] = str(a.omega)
    if a.omega_max is not None:
        os.environ["LOOPCD_OMEGA_MAX"] = str(a.omega_max)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from loopcd import benchmarks
    from loopcd.metrics import is_correct, is_correct_last_boxed, summarize
    from loopcd.ouro import REVISIONS

    tok = AutoTokenizer.from_pretrained(a.model, revision=REVISIONS[a.model])
    llm = LLM(model=a.model, revision=REVISIONS[a.model], tokenizer_revision=REVISIONS[a.model],
              trust_remote_code=True, dtype="bfloat16", max_model_len=a.max_tokens + 2048, seed=a.seed)
    # skip_special_tokens=False: <think>/</think> are special tokens in Ouro's tokenizer; vLLM strips them by default,
    # and is_correct needs </think> to tell a finished response from a cut-off one.
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, seed=a.seed,
                        skip_special_tokens=False)
    arm_tag = {"none": "none", "fixed": f"fixed{a.omega}", "adaptive": f"adaptive{a.omega_max}"}[a.arm]

    summary = []
    for bench in a.benchmarks.split(","):
        rows = benchmarks.load(bench)[a.start:a.end][: a.limit]
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["problem"] + benchmarks.PROMPT_SUFFIX}],
                                           add_generation_prompt=True, tokenize=False) for r in rows]
        tag = (f"{a.model.split('/')[-1]}_{bench}_{arm_tag}_k{a.k}_t{a.temperature}_p{a.top_p}"
               f"_m{a.max_tokens}_n{a.n}_s{a.seed}" + ("" if a.limit is None else f"_limit{a.limit}")
               + ("" if a.start is None and a.end is None else f"_rows{a.start or 0}-{a.end}"))
        out_dir = Path(a.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        t0, results = time.time(), []
        with gzip.open(out_dir / f"{tag}.completions.jsonl.gz", "wt") as fz:
            for c0 in range(0, len(rows), a.chunk):
                outs = llm.generate(prompts[c0:c0 + a.chunk], sp, use_tqdm=True)  # per-request progress + ETA in the log
                for r, o in zip(rows[c0:c0 + a.chunk], outs):
                    texts = [s.text for s in o.outputs]
                    results.append({"id": r["id"], "answer": r["answer"],
                                    "correct": [is_correct(t, r["answer"]) for t in texts],
                                    "correct_last_boxed": [is_correct_last_boxed(t, r["answer"]) for t in texts],
                                    "n_tokens": [len(s.token_ids) for s in o.outputs],
                                    "finish": [s.finish_reason for s in o.outputs]})
                    fz.write(json.dumps({"id": r["id"], "completions": texts}) + "\n")
                done = min(c0 + a.chunk, len(rows))
                el = time.time() - t0
                acc = sum(sum(x["correct"]) for x in results) / (a.n * len(results))
                print(f"[reasoning] {bench} {arm_tag} t={a.temperature}: {done}/{len(rows)} problems, "
                      f"running pass@1 {100*acc:.2f}, elapsed {el/60:.1f} min, ETA {el/done*(len(rows)-done)/60:.1f} min",
                      flush=True)

        s = {"bench": bench, **summarize(results, a.n), "minutes": (time.time() - t0) / 60}
        (out_dir / f"{tag}.json").write_text(json.dumps({"args": vars(a), "summary": s, "per_problem": results}, indent=1))
        summary.append(s)
        print(f"[reasoning] {bench} DONE -> {out_dir / tag}.json", flush=True)

    print(f"\n[reasoning] SUMMARY {a.model} arm={arm_tag} k={a.k} t={a.temperature} top_p={a.top_p} "
          f"max_tokens={a.max_tokens} n={a.n} seed={a.seed}", flush=True)
    for s in summary:
        print(f"{s['bench']:13s} pass@1 {s['pass@1']:6.2f}  pass@10 {s['pass@10']:6.2f}  "
              f"(last-boxed grading: pass@1 {s['pass@1_last_boxed']:6.2f}  pass@10 {s['pass@10_last_boxed']:6.2f})  "
              f"solved>=1 {s['solved_at_least_once']}/{s['n_problems']}  truncated {100*s['truncated_frac']:.1f}%  "
              f"mean tokens {s['mean_tokens']:.0f}", flush=True)


if __name__ == "__main__":
    main()
