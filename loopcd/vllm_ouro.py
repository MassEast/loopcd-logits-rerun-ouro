"""LoopCD-Logits inside vLLM's own Ouro implementation (vLLM v0.26.0, the last release with Ouro;
removed in vllm-project/vllm#49786). Registered by loopcd/vllm_plugin.py when LOOPCD_ARM is set:
    LOOPCD_ARM in {none, fixed, adaptive}, LOOPCD_OMEGA, LOOPCD_OMEGA_MAX, LOOPCD_K (default 1)
"none" runs the identical code path and returns z_R, so unguided and guided runs differ only in the rule.

forward() returns [h_R | h_k] concatenated on the hidden dim; compute_logits() splits it, applies
lm_head to both (Ouro has no coda: the norm is applied after every iteration) and the guidance rule
from loopcd.core. vLLM's sampler applies temperature / top-p afterwards, i.e. guidance acts on the
raw logits as in the paper (App. A, end).
"""

import os

import torch
from torch import nn
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.ouro import OuroForCausalLM, OuroModel
from vllm.model_executor.models.utils import maybe_prefix

from loopcd.core import guide


class LoopCDOuroModel(OuroModel):
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        # Same loop as vllm/model_executor/models/ouro.py (v0.26.0) OuroModel.forward, plus keeping h_k.
        hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        h_k = None
        for current_ut in range(self.total_ut_steps):
            residual = None
            for layer in self.layers[self.start_layer:self.end_layer]:
                hidden_states, residual = layer(positions, hidden_states, current_ut, residual)
            hidden_states, _ = self.norm(hidden_states, residual)
            if current_ut + 1 == self.loopcd_k:
                # clone: the next iteration's first layer uses this tensor as `residual`, and vLLM's fused
                # add+RMSNorm (post_attention_layernorm) adds into it in place (caught by tests/test_vllm_ouro.py).
                h_k = hidden_states.clone()
        return torch.cat([hidden_states, h_k], dim=-1)


class LoopCDOuroForCausalLM(OuroForCausalLM):
    def __init__(self, *, vllm_config, prefix=""):
        # Mirrors OuroForCausalLM.__init__ (vLLM v0.26.0) with LoopCDOuroModel in place of OuroModel.
        nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        self.config = config
        self.quant_config = vllm_config.quant_config
        self.model = LoopCDOuroModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size,
                                          quant_config=self.quant_config, prefix=maybe_prefix(prefix, "lm_head"))
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

        self.loopcd_arm = os.environ["LOOPCD_ARM"]
        self.loopcd_omega = float(os.environ["LOOPCD_OMEGA"]) if self.loopcd_arm == "fixed" else None
        self.loopcd_omega_max = float(os.environ["LOOPCD_OMEGA_MAX"]) if self.loopcd_arm == "adaptive" else None
        k = int(os.environ.get("LOOPCD_K", "1"))
        assert 1 <= k < self.model.total_ut_steps, (k, self.model.total_ut_steps)
        self.model.loopcd_k = k
        print(f"[loopcd] vLLM Ouro arm={self.loopcd_arm} omega={self.loopcd_omega} "
              f"omega_max={self.loopcd_omega_max} k={k} R={self.model.total_ut_steps}", flush=True)

    def compute_logits(self, hidden_states):
        h_R, h_k = hidden_states.chunk(2, dim=-1)
        z_R = self.logits_processor(self.lm_head, h_R.contiguous())
        if self.loopcd_arm == "none":
            return z_R
        z_k = self.logits_processor(self.lm_head, h_k.contiguous())
        return guide(z_R, z_k, self.loopcd_arm, self.loopcd_omega, self.loopcd_omega_max)
