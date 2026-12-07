import sys
from pathlib import Path

import numpy as np
import pandas as pd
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



def simulated_shots(tau, leagues, per_league, matches=20, shots=3, seed=1):
    """Удары с известным ответом: у лиги свой уровень, у игрока постоянная прибавка к вероятности гола (разброс
    tau); остаток r — гол минус 0.3, то есть модель не знает ни уровня лиги, ни навыка."""
    rng = np.random.default_rng(seed)
    player = np.repeat(np.arange(leagues * per_league), matches * shots)
    league = player // per_league
    p = 0.3 + rng.normal(0, 0.1, leagues)[league] + rng.normal(0, tau, leagues * per_league)[player]
    return pd.DataFrame({"player": player, "competition": league, "match_id": np.arange(len(player)) // shots,
                         "r": (rng.random(len(player)) < p.clip(0.01, 0.99)) - 0.3})


def test_skill_estimate_finds_no_skill_despite_league_levels():
    # маленькие лиги: без вычитания уровня лиги оценка около +0.01, без поправки на это вычитание — около −0.001
    from psxg import skill_estimate

    d = simulated_shots(0.0, leagues=300, per_league=3)
    assert skill_estimate(d, "player", np.random.default_rng(0), boots=0)["tau2"] == pytest.approx(0, abs=5e-4)


def test_skill_estimate_recovers_skill_variance():
    # вычитание среднего по лиге из 30 игроков забирает 1/30 разброса навыка
    from psxg import skill_estimate

    d = simulated_shots(0.06, leagues=60, per_league=30, matches=30)
    estimate = skill_estimate(d, "player", np.random.default_rng(0), boots=0)
    assert estimate["tau2"] == pytest.approx(0.06**2 * 29 / 30, abs=5e-4)
    assert estimate["noise"] == pytest.approx(0.21, abs=0.02)  # p(1−p) около 0.3·0.7
