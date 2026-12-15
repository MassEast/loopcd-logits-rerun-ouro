"""Adapter vs Ouro's own forward. Downloads Ouro-1.4B (~3 GB) on first run."""

import pytest
import torch

from loopcd.device import best_device
from transformers import AutoModelForCausalLM, AutoTokenizer

from loopcd.ouro import REVISIONS, ouro_iteration_logits, ouro_native_last_step_logits

MODEL = "ByteDance/Ouro-1.4B"


@pytest.fixture(scope="module")
def model_tok():
    dev = best_device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISIONS[MODEL], trust_remote_code=True,
                                             torch_dtype=torch.bfloat16).to(dev).eval()
    return m, tok, dev


@torch.no_grad()
def test_zR_equals_native_exit_at_last_step(model_tok):
    m, tok, dev = model_tok
    ids = tok("The capital of France is Paris. The capital of Germany is", return_tensors="pt").input_ids.to(dev)
    z_R, z_1, _ = ouro_iteration_logits(m, ids, k=1, use_cache=False)
    native = ouro_native_last_step_logits(m, ids)
    assert torch.equal(z_R, native)
    assert not torch.equal(z_R, z_1)


@torch.no_grad()
def test_report_default_forward_vs_zR(model_tok):
    """Informational: how often Ouro's default early-exit forward (threshold 1.0) != z_R."""
    m, tok, dev = model_tok
    ids = tok("Question: Which gas do plants absorb from the air? Answer: carbon dioxide. " * 8,
              return_tensors="pt").input_ids.to(dev)
    z_R, _, _ = ouro_iteration_logits(m, ids, use_cache=False)
    default = m(input_ids=ids, use_cache=False).logits
    differ = (default != z_R).any(-1).float().mean().item()
    print(f"\nfraction of positions where default forward != z_R: {differ:.3f}")
