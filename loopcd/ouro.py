"""Ouro adapter: per-iteration logits z_1..z_R.

Ouro (ByteDance/Ouro-*, modeling_ouro.py, OuroModel.forward) loops its full 24/48-layer stack
total_ut_steps=4 times and appends self.norm(h) after each iteration to hidden_states_list.
There is no prelude/coda (LoopCD App. A.2), so z_k = lm_head(hidden_states_list[k-1]).
We bypass OuroForCausalLM's early-exit logic and always take the final complete iteration as z_R.
"""

import torch

# Pinned HF snapshots (commit sha). Current as of 2026-12-03; includes the 2026-02-20 fixes
# (bos/eos ids, enable_thinking template, batched-generation mask). Needs transformers>=4.56
# for generate() (UniversalTransformerCache); the model card's "4.54.1" crashes.
REVISIONS = {
    "ByteDance/Ouro-1.4B": "574fa66cb8bf5abdc979642d01cf2b79b16bfab1",
    "ByteDance/Ouro-2.6B": "1ed04250da1a9936042725d302e81c8fa2ab5abd",
    "ByteDance/Ouro-1.4B-Thinking": "3aaa2224253a92ca45cf2e3d427c360e1ef9c93d",
    "ByteDance/Ouro-2.6B-Thinking": "f1edd81e7ac41355db670500ceaf204e0f73af68",
}


def ouro_iteration_logits(model, input_ids, attention_mask=None, k: int = 1, **kw):
    """Returns (z_R, z_k, past_key_values). Logits in model dtype, shape [B, T, V]."""
    out, hs, _gates = model.model(input_ids=input_ids, attention_mask=attention_mask, **kw)
    R = len(hs)
    assert R == model.config.total_ut_steps and 1 <= k < R, (R, k)
    z_R = model.lm_head(hs[-1])
    z_k = model.lm_head(hs[k - 1])
    return z_R, z_k, out.past_key_values


@torch.no_grad()
def ouro_native_last_step_logits(model, input_ids, attention_mask=None):
    """Ouro's own path with exit_at_step=R-1, for cross-checking the adapter."""
    R = model.config.total_ut_steps
    return model(input_ids=input_ids, attention_mask=attention_mask, exit_at_step=R - 1,
                 use_cache=False).logits
