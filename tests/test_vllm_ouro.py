"""vLLM LoopCD-Ouro vs (a) vLLM's stock Ouro and (b) the HF reference (loopcd.ouro + loopcd.core).

(b) is precomputed by scripts/make_hf_reference.py under transformers 4.57.6 (fp32) into
tests/data/hf_reference_ouro14t.json: Ouro's own modeling code does not run under the 5.x the vLLM image ships.

Runs only where vLLM + CUDA exist (the generation image, Dockerfile.gen). Each vLLM config runs in its
own subprocess because the plugin registration and LOOPCD_* env are per process.
"""

import json
import subprocess
import sys

import pytest
import torch

vllm = pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("needs CUDA", allow_module_level=True)

from pathlib import Path  # noqa: E402

from transformers import AutoTokenizer  # noqa: E402

from loopcd.ouro import REVISIONS  # noqa: E402

REF = json.loads((Path(__file__).parent / "data" / "hf_reference_ouro14t.json").read_text())
MODEL = REF["model"]
ARMS = REF["arms"]
assert REF["revision"] == REVISIONS[MODEL]


@pytest.fixture(scope="module")
def prompts(tmp_path_factory):
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISIONS[MODEL])
    ps = REF["prompts"]
    # Same input ids as the reference saw (tokenizer here is the vLLM image's transformers 5.x).
    assert [tok(p, add_special_tokens=False).input_ids for p in ps] == REF["prompt_ids"]
    path = tmp_path_factory.mktemp("p") / "prompts.json"
    path.write_text(json.dumps(ps))
    return tok, ps, path


def _probe(tmp, prompts_path, arm, eager=False, **kw):
    out = tmp / f"{arm}_{eager}.json"
    cmd = [sys.executable, "scripts/vllm_probe.py", "--model", MODEL, "--arm", arm,
           "--prompts", str(prompts_path), "--out", str(out)]
    if eager:
        cmd.append("--enforce-eager")
    for k, v in kw.items():
        cmd += [f"--{k.replace('_', '-')}", str(v)]
    subprocess.run(cmd, check=True)
    return json.load(open(out))


@pytest.fixture(scope="module")
def vllm_results(prompts, tmp_path_factory):
    _, _, path = prompts
    tmp = tmp_path_factory.mktemp("v")
    res = {"stock": _probe(tmp, path, "stock")}
    for arm, kw in ARMS.items():
        res[arm] = _probe(tmp, path, arm, **kw)
    res["fixed_eager"] = _probe(tmp, path, "fixed", eager=True, omega=0.5)
    return res


@pytest.fixture(scope="module")
def hf_reference():
    return REF["ref"]


def test_none_arm_equals_stock_vllm(vllm_results):
    for s, n in zip(vllm_results["stock"], vllm_results["none"]):
        assert s["tokens"] == n["tokens"]
        assert s["top5_first"].keys() == n["top5_first"].keys()
        for t in s["top5_first"]:
            assert abs(s["top5_first"][t] - n["top5_first"][t]) < 0.01, (t, s["top5_first"][t], n["top5_first"][t])


def test_compiled_equals_eager(vllm_results):
    for c, e in zip(vllm_results["fixed"], vllm_results["fixed_eager"]):
        assert c["tokens"][:8] == e["tokens"][:8]


@pytest.mark.parametrize("arm", list(ARMS))
def test_vllm_matches_hf_reference(vllm_results, hf_reference, arm):
    for v, h in zip(vllm_results[arm], hf_reference[arm]):
        print(f"\n{arm}: vllm {v['tokens'][:8]} hf {h['tokens']}\n  vllm top5 {v['top5_first']}\n  hf   top5 {h['top5_first']}")
        assert v["tokens"][0] == h["tokens"][0]
        for t, lp in h["top5_first"].items():
            if t in v["top5_first"]:
                # fp32 vs fp32 (vllm_probe.py docstring); the h_k aliasing bug was 0.43 off, bf16 rounding ~0.25.
                assert abs(v["top5_first"][t] - lp) < 0.05, (t, v["top5_first"][t], lp)
        assert v["tokens"][:4] == h["tokens"][:4]


def test_guided_differs_from_unguided(vllm_results):
    assert any(f["top5_first"] != n["top5_first"] for f, n in zip(vllm_results["fixed"], vllm_results["none"]))
