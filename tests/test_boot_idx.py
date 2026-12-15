import numpy as np

from loopcd.metrics import boot_idx


def test_same_key_same_draws():
    # The table, the figure and the budget table must resample the same problems for the same comparison.
    assert np.array_equal(boot_idx("Ouro-2.6B-Thinking/aime2024", 30), boot_idx("Ouro-2.6B-Thinking/aime2024", 30))


def test_other_key_other_draws_and_shape():
    a, b = boot_idx("Ouro-2.6B-Thinking/aime2024", 30), boot_idx("Ouro-2.6B-Thinking/aime2025", 30)
    assert a.shape == (10_000, 30) and a.min() >= 0 and a.max() == 29
    assert not np.array_equal(a, b)
