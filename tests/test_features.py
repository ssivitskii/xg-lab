import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import angle, distance, freeze_frame_features, goal_mouth_point, in_triangle  # noqa: E402

PENALTY_SPOT = (108, 40)


def player(x, y, teammate=False, gk=False):
    return {"location": [x, y], "teammate": teammate,
            "position": {"name": "Goalkeeper" if gk else "Center Back"}}


def test_distance_from_penalty_spot_is_12_yards():
    assert distance(*PENALTY_SPOT) == pytest.approx(12)


def test_angle_from_penalty_spot():
    # ворота 8 ярдов, 12 ярдов до линии: 2 * atan(4 / 12)
    assert angle(*PENALTY_SPOT) == pytest.approx(2 * math.atan(4 / 12))


def test_angle_symmetric_and_shrinks_towards_flank():
    assert angle(100, 30) == pytest.approx(angle(100, 50))
    assert angle(110, 40) > angle(110, 25) > angle(110, 5)


def test_angle_on_goal_line_between_posts_is_pi():
    assert angle(120, 40) == pytest.approx(math.pi)


def test_in_triangle():
    tri = ((108, 40), (120, 36), (120, 44))
    assert in_triangle((115, 40), *tri)
    assert not in_triangle((115, 30), *tri)
    assert not in_triangle((100, 40), *tri)


def test_freeze_frame_features():
    frame = [
        player(118, 40, gk=True),
        player(112, 40),            # защитник в створе
        player(110, 30),            # защитник вне створа
        player(109, 41, teammate=True),
    ]
    f = freeze_frame_features([108, 40], frame)
    assert f["n_def_in_cone"] == 1
    assert f["gk_in_cone"] == 1
    assert f["gk_to_goal"] == pytest.approx(2)
    assert f["gk_off_line"] == pytest.approx(0)
    assert f["nearest_opp"] == pytest.approx(4)
    assert f["n_opp_within_3"] == 0


def test_no_frame_gives_missing_values():
    f = freeze_frame_features([108, 40], None)
    assert f["has_frame"] == 0 and math.isnan(f["n_def_in_cone"])


def test_goal_mouth_point_extends_save_to_goal_line_on_markup_grid():
    # гол записан на линии ворот: точка не меняется
    assert goal_mouth_point((108, 40), (120, 43.2, 1.1)) == (43.2, 1.1)
    # сейв в 2 ярдах от линии: 40 + 2.1 * 12 / 10 = 42.52 -> шаг разметки 0.1, как у голов, иначе исход виден по знакам
    assert goal_mouth_point((108, 40), (118, 42.1, 0.5)) == (42.5, 0.5)
    # далеко за штангой и выше перекладины -> обрезается до ярда за штангой и до перекладины
    assert goal_mouth_point((100, 40), (110, 20, 3.0)) == (35.0, 2.67)


def test_context_features_rebound_possession_and_progress():
    """Контекст атаки (load_shots.context_features) считается только по событиям до удара в том же тайме."""
    from load_shots import context_features

    def ev(t, kind, team="A", poss=2, loc=None, period=1, **extra):
        e = {"timestamp": f"00:00:{t:06.3f}", "type": {"name": kind}, "team": {"name": team}, "possession": poss,
             "period": period, **extra}
        return {**e, "location": loc} if loc else e

    events = [
        ev(1.0, "Pass", poss=1, loc=[30, 40], **{"pass": {}}),
        ev(10.0, "Pass", loc=[60, 40], **{"pass": {}}),                            # начало владения 2
        ev(12.0, "Pass", loc=[70, 40], **{"pass": {"outcome": {"name": "Out"}}}),  # неточная — не считается
        ev(14.0, "Pass", team="B", loc=[50, 40], **{"pass": {}}),                  # передача соперника не считается
        ev(17.0, "Shot", loc=[100, 40]),
        ev(20.0, "Shot", loc=[110, 38]),
        ev(20.0, "Shot", loc=[110, 38], period=2),
    ]
    first, second, next_half = (context_features(events, i) for i in (4, 5, 6))
    assert first == {"rebound": 0, "poss_seconds": 7.0, "poss_passes": 1, "progress_10s": 40.0}
    assert second["rebound"] == 1 and second["poss_seconds"] == 10.0     # тот же удар 3 с назад — добивание
    assert second["progress_10s"] == 50.0  # окно 10 с включает передачу на 10-й секунде: 110 − 60
    assert next_half == {"rebound": 0, "poss_seconds": 0.0, "poss_passes": 0, "progress_10s": 0.0}
