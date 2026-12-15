"""Ouro-Thinking generate() works with the pinned snapshot + transformers (UniversalTransformerCache
crashes under the model card's transformers==4.54.1 and 4.55.4; works under 4.57.6), and the model opens
<think> by itself without enable_thinking (observed on MPS for 4/4 AIME 2024 problems, 2026-12-03)."""

import datasets
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from loopcd.device import best_device
from loopcd.ouro import REVISIONS

MODEL = "ByteDance/Ouro-1.4B-Thinking"


@pytest.fixture(scope="module")
def model_tok():
    dev = best_device()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISIONS[MODEL])
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISIONS[MODEL], trust_remote_code=True,
                                             torch_dtype=torch.bfloat16).to(dev).eval()
    return m, tok, dev


@torch.no_grad()
@pytest.mark.parametrize("i", [0, 1])
def test_generates_and_opens_think_unprompted(model_tok, i):
    m, tok, dev = model_tok
    q = datasets.load_dataset("HuggingFaceH4/aime_2024", split="train")[i]["problem"]
    ids = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True,
                                  return_tensors="pt").to(dev)
    out = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=20, do_sample=False)
    text = tok.decode(out[0, ids.shape[1]:])
    print(f"\nproblem {i} on {dev}: {text!r}")
    assert text.lstrip().startswith("<think>")
