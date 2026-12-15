"""lm-evaluation-harness model wrapper: stock HFLM whose forward returns LoopCD-guided logits.

Only _model_call is overridden; tokenization, batching, scoring and metrics are lm-eval's own,
so the guided logits feed the normal likelihood scorer, as in the paper (Sec. 3).
"""

import torch
from lm_eval.models.huggingface import HFLM

from loopcd.core import guide
from loopcd.ouro import REVISIONS, ouro_iteration_logits


class LoopCDOuroLM(HFLM):
    def __init__(self, pretrained: str, arm: str = "none", omega: float | None = None,
                 omega_max: float | None = None, k: int = 1, **kw):
        super().__init__(pretrained=pretrained, revision=REVISIONS[pretrained], trust_remote_code=True, **kw)
        self.set_arm(arm, omega, omega_max)
        self.k = k

    def set_arm(self, arm, omega=None, omega_max=None):
        self.arm, self.omega, self.omega_max = arm, omega, omega_max

    def _model_call(self, inps, attn_mask=None, labels=None):
        assert attn_mask is None and labels is None  # causal-LM loglikelihood path only
        with torch.no_grad():
            z_R, z_k, _ = ouro_iteration_logits(self.model, inps, k=self.k, use_cache=False)
            return guide(z_R, z_k, self.arm, self.omega, self.omega_max)
