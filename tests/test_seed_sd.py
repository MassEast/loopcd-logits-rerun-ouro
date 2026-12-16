import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ar", Path(__file__).parents[1] / "scripts" / "analyze_reasoning.py")
ar = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ar)


def _rows(ps, n=16):
    return {f"p{i}": {"c": np.arange(n) < round(p * n)} for i, p in enumerate(ps)}


def test_seed_sd_matches_binomial_formula():
    pu, pg = [0.25, 0.5, 0.75, 1.0] * 5, [0.5, 0.5, 0.25, 0.75] * 5
    sd = ar.seed_sd(_rows(pu), _rows(pg), "test")
    want = 100 * np.sqrt(sum(p * (1 - p) / 16 for p in pu + pg)) / len(pu)
    assert abs(sd - want) / want < 0.03
    assert sd == ar.seed_sd(_rows(pu), _rows(pg), "test")


def test_seed_sd_zero_without_sampling_noise():
    assert ar.seed_sd(_rows([0.0, 1.0]), _rows([1.0, 0.0]), "x") == 0.0
