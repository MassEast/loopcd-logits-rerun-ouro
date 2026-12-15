"""Greedy probe of vLLM Ouro for tests/test_vllm_ouro.py: first-step top-5 logprobs + 16 greedy tokens.

float32 (the real runs use bf16): bf16 logits are rounded to steps of 0.125-0.25 at Ouro's logit magnitudes,
larger than the bugs the test must catch (in bf16, stock vs none differed by 0.25 from rounding alone).

--arm stock leaves LOOPCD_ARM unset (vLLM's own Ouro); other arms go through loopcd/vllm_ouro.py.
"""

import argparse
import json
import os


# vLLM spawns its engine process (CUDA is already initialised), which re-imports this file:
# everything must sit behind the __main__ guard.
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--arm", choices=["stock", "none", "fixed", "adaptive"], required=True)
    p.add_argument("--omega", type=float)
    p.add_argument("--omega-max", type=float)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--prompts", required=True, help="json list of prompt strings")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    if a.arm != "stock":
        os.environ["LOOPCD_ARM"] = a.arm
        if a.omega is not None:
            os.environ["LOOPCD_OMEGA"] = str(a.omega)
        if a.omega_max is not None:
            os.environ["LOOPCD_OMEGA_MAX"] = str(a.omega_max)

    from vllm import LLM, SamplingParams

    from loopcd.ouro import REVISIONS

    prompts = json.load(open(a.prompts))
    llm = LLM(model=a.model, revision=REVISIONS[a.model], tokenizer_revision=REVISIONS[a.model],
              trust_remote_code=True, dtype="float32", max_model_len=2048, seed=0,
              enforce_eager=a.enforce_eager, gpu_memory_utilization=0.5)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=16, logprobs=5), use_tqdm=False)
    res = [{"tokens": list(o.outputs[0].token_ids),
            "top5_first": {int(t): float(lp.logprob) for t, lp in o.outputs[0].logprobs[0].items()}} for o in outs]
    json.dump(res, open(a.out, "w"))
    print(f"[vllm_probe] {a.arm} eager={a.enforce_eager} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
