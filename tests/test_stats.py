import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from trees import holm, paired_bootstrap  # noqa: E402


def test_holm_multiplies_sorted_p_and_keeps_order_monotone():
    # отсортированные 0.01, 0.03, 0.04 умножаются на 3, 2, 1 -> 0.03, 0.06, 0.04 -> монотонно 0.03, 0.06, 0.06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, 0.6]) == pytest.approx([1.0, 1.0])


def test_paired_bootstrap_p_value():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    groups = np.repeat(np.arange(40), 10)
    good, coin = np.where(y == 1, 0.9, 0.1), np.full(400, 0.5)
    lo, mid, hi, p = paired_bootstrap(y, good, coin, groups, return_p=True)
    assert hi < 0 and p == pytest.approx(1 / 2000)       # заметно лучшая модель: все повторы ниже нуля
    *_, p_same = paired_bootstrap(y, coin, coin, groups, return_p=True)
    assert p_same == 1.0                                 # одинаковые прогнозы: разницы нет
