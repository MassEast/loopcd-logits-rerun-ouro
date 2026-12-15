"""Write tests/data/hf_reference_ouro14t.json: the HF reference (loopcd.ouro + loopcd.core) for tests/test_vllm_ouro.py.

Run in the repo's .venv (transformers 4.57.6). Ouro's own modeling code (trust_remote_code) does not run under
transformers 5.x, which the vLLM image ships (pad_token_id dropped from the config, create_causal_mask kwarg
renamed), so the reference is computed here once and committed. fp32 on MPS/CUDA; greedy, no KV cache.
Rerun whenever QUESTIONS / ARMS / the guidance code change:  python scripts/make_hf_reference.py
"""

import json
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from loopcd.core import guide
from loopcd.device import best_device
from loopcd.ouro import REVISIONS, ouro_iteration_logits

MODEL = "ByteDance/Ouro-1.4B-Thinking"
QUESTIONS = ["What is 17 * 23? Put the answer in \\boxed{}.",
             "Find the remainder when 2^100 is divided by 7.",
             "A triangle has sides 5, 12 and 13. What is its area?"]
ARMS = {"none": {}, "fixed": {"omega": 0.5}, "adaptive": {"omega_max": 1.0}}
STEPS = 8
OUT = Path("tests/data/hf_reference_ouro14t.json")


def main():
    dev = best_device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISIONS[MODEL])
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISIONS[MODEL], trust_remote_code=True,
                                             torch_dtype=torch.float32).to(dev).eval()
    prompts = [tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
               for q in QUESTIONS]
    ids0 = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    ref = {}
    with torch.no_grad():
        for arm, kw in ARMS.items():
            ref[arm] = []
            for pi, p_ids in enumerate(ids0):
                ids = torch.tensor([p_ids], device=dev)
                toks, top5 = [], None
                for step in range(STEPS):
                    z_R, z_k, _ = ouro_iteration_logits(m, ids, k=1, use_cache=False)
                    lp = torch.log_softmax(guide(z_R[:, -1], z_k[:, -1], arm, kw.get("omega"), kw.get("omega_max")), -1)[0]
                    if step == 0:
                        v, i = lp.topk(5)
                        top5 = {int(t): float(x) for t, x in zip(i, v)}
                    nxt = int(lp.argmax())
                    toks.append(nxt)
                    ids = torch.cat([ids, torch.tensor([[nxt]], device=dev)], 1)
                ref[arm].append({"tokens": toks, "top5_first": top5})
                print(f"[hf_reference] {arm} prompt {pi + 1}/{len(ids0)}: tokens {toks}", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"model": MODEL, "revision": REVISIONS[MODEL], "transformers": transformers.__version__,
                               "dtype": "float32", "device": str(dev), "arms": ARMS, "prompts": prompts,
                               "prompt_ids": ids0, "ref": ref}, indent=1))
    print(f"[hf_reference] wrote {OUT} (transformers {transformers.__version__}, {dev})", flush=True)


if __name__ == "__main__":
    main()
