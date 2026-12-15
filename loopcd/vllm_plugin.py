"""vLLM general plugin (pyproject entry point vllm.general_plugins): registers LoopCD-Ouro when
LOOPCD_ARM is set. Kept free of vLLM model imports so plugin loading stays cheap and side-effect free."""

import os


def register():
    if os.environ.get("LOOPCD_ARM") is None:
        return
    from vllm import ModelRegistry
    ModelRegistry.register_model("OuroForCausalLM", "loopcd.vllm_ouro:LoopCDOuroForCausalLM")
