"""LoopCD wrapper vs stock lm-eval HFLM (arm 'none' must match; guided arms must differ).

Uses a few ARC-Challenge 2-shot requests on Ouro-1.4B.
"""

import pytest
import torch

from loopcd.device import best_device
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager, get_task_dict

from loopcd.lmeval_model import LoopCDOuroLM

MODEL = "ByteDance/Ouro-1.4B"


@pytest.fixture(scope="module")
def requests():
    task = get_task_dict(["arc_challenge"], TaskManager())["arc_challenge"]
    task.set_fewshot_seed(1234)
    task.set_config("num_fewshot", 2)
    task.build_all_requests(limit=6, rank=0, world_size=1)
    return [inst for inst in task.instances]


@torch.no_grad()
def test_none_arm_matches_stock_hflm(requests):
    dev = best_device()
    ours = LoopCDOuroLM(MODEL, arm="none", device=dev, dtype="float32", batch_size=4)
    mine = ours.loglikelihood(requests)
    ours.model.config.use_cache = False  # Ouro cache breaks under transformers 4.54.1; not needed for scoring
    stock = HFLM(pretrained=ours.model, tokenizer=ours.tokenizer, device=dev, batch_size=4)
    ref = stock.loglikelihood(requests)
    for (a, ga), (b, gb) in zip(mine, ref):
        assert abs(a - b) < 2e-2 * max(1.0, abs(b)), (a, b)
        assert ga == gb
    ours.set_arm("fixed", omega=0.5)
    fixed = ours.loglikelihood(requests)
    assert any(abs(f[0] - m[0]) > 1e-3 for f, m in zip(fixed, mine))
