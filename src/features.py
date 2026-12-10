"""Признаки удара из data/raw_shots/ -> data/shots.csv.

Координаты StatsBomb: поле 120x80 ярдов, бьющая команда атакует ворота x=120,
штанги в y=36 и y=44. Расстановка игроков (freeze frame) дана в той же системе.

    python src/features.py
"""
import csv
import json
import math
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
GOAL_X, POST_LOW, POST_HIGH = 120.0, 36.0, 44.0
GOAL_CENTER = (GOAL_X, (POST_LOW + POST_HIGH) / 2)
CROSSBAR = 2.67  # высота ворот, ярды
ON_TARGET = ("Goal", "Saved", "Saved to Post")
CONTEXT = ["rebound", "poss_seconds", "poss_passes", "progress_10s"]


def distance(x, y):
    """Расстояние до центра ворот, ярды."""
    return math.hypot(GOAL_X - x, GOAL_CENTER[1] - y)


def angle(x, y):
    """Угол, под которым из точки удара видна линия ворот между штангами, радианы."""
    a1 = math.atan2(POST_LOW - y, GOAL_X - x)
    a2 = math.atan2(POST_HIGH - y, GOAL_X - x)
    return abs(a2 - a1)


def in_triangle(p, a, b, c):
    """Лежит ли точка p в треугольнике abc (включая границу)."""
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    has_neg = d1 < 0 or d2 < 0 or d3 < 0
    has_pos = d1 > 0 or d2 > 0 or d3 > 0
    return not (has_neg and has_pos)


def dist_to_line(p, a, b):
    """Расстояние от точки p до прямой через a и b."""
    num = abs((b[0] - a[0]) * (a[1] - p[1]) - (a[0] - p[0]) * (b[1] - a[1]))
    return num / math.hypot(b[0] - a[0], b[1] - a[1])


def freeze_frame_features(loc, frame):
    """Признаки расстановки соперников в момент удара. frame=None -> пропуски."""
    nan = float("nan")
    if not frame:
        return {"has_frame": 0, "n_def_in_cone": nan, "gk_in_cone": nan, "nearest_opp": nan,
                "n_opp_within_3": nan, "gk_to_goal": nan, "gk_to_shooter": nan, "gk_off_line": nan}
    posts = (GOAL_X, POST_LOW), (GOAL_X, POST_HIGH)
    opponents = [p for p in frame if not p["teammate"]]
    gk = next((p for p in opponents if p["position"]["name"] == "Goalkeeper"), None)
    defenders = [p for p in opponents if p is not gk]
    d_opp = [math.dist(loc, p["location"]) for p in opponents]
    feats = {
        "has_frame": 1,
        "n_def_in_cone": sum(in_triangle(p["location"], loc, *posts) for p in defenders),
        "nearest_opp": min(d_opp) if d_opp else nan,
        "n_opp_within_3": sum(d <= 3 for d in d_opp),
        "gk_in_cone": nan, "gk_to_goal": nan, "gk_to_shooter": nan, "gk_off_line": nan,
    }
    if gk is not None:
        g = gk["location"]
        feats.update({
            "gk_in_cone": int(in_triangle(g, loc, *posts)),
            "gk_to_goal": math.dist(g, GOAL_CENTER),
            "gk_to_shooter": math.dist(g, loc),
            "gk_off_line": dist_to_line(g, loc, GOAL_CENTER) if tuple(loc) != GOAL_CENTER else 0.0,
        })
    return feats


def goal_mouth_point(loc, end):
    """Куда в створе шёл удар: (y на линии ворот, высота).

    У гола end_location лежит на линии ворот, а у сейва — там, где мяч взял вратарь. Поэтому горизонталь
    продлевается по прямой до линии ворот, а высота берётся как записана: траектория по высоте не прямая.
    Результат округляется до шага разметки 0,1 ярда: иначе продлённые сейвы отличались бы от голов
    лишними знаками после запятой, и модель узнавала бы исход по ним.
    """
    (x0, y0), (x1, y1, z1) = loc, end
    y = y1 if x1 - x0 < 1 else y0 + (y1 - y0) * (GOAL_X - x0) / (x1 - x0)
    return round(min(max(y, POST_LOW - 1), POST_HIGH + 1), 1), min(max(z1, 0.0), CROSSBAR)


def assist_type(key_pass):
    if key_pass is None:
        return "none"
    for flag in ("cross", "through_ball", "cut_back"):
        if key_pass.get(flag):
            return flag
    return "pass"


def shot_row(s):
    sh = s["shot"]
    x, y = s["location"][:2]
    kp = s["key_pass"]
    row = {
        "id": s["id"], "minute": s["minute"], "period": s["period"],
        "team": s["team"], "player": s["player"],
        "x": x, "y": y, "distance": distance(x, y), "angle": angle(x, y),
        "body_part": sh["body_part"]["name"],
        "shot_type": sh["type"]["name"],
        "technique": sh["technique"]["name"],
        "play_pattern": s["play_pattern"],
        "assist_type": assist_type(kp),
        "pass_height": "none" if kp is None else kp.get("height", {}).get("name", "none"),
        "under_pressure": int(s["under_pressure"]),
        "first_time": int(bool(sh.get("first_time"))),
        "one_on_one": int(bool(sh.get("one_on_one"))),
        "open_goal": int(bool(sh.get("open_goal"))),
        "follows_dribble": int(bool(sh.get("follows_dribble"))),
        "aerial_won": int(bool(sh.get("aerial_won"))),
        # контекст атаки (load_shots.context_features); нет в файлах, скачанных до него
        **{k: s.get("context", {}).get(k, float("nan")) for k in CONTEXT},
        # не признаки: цель и эталон StatsBomb
        "is_goal": int(sh["outcome"]["name"] == "Goal"),
        "outcome": sh["outcome"]["name"],
        "statsbomb_xg": sh.get("statsbomb_xg"),
        # для post-shot xG (src/psxg.py): удар в створ, точка в створе и вратарь соперника
        "on_target": int(sh["outcome"]["name"] in ON_TARGET),
        "end_y": float("nan"), "end_z": float("nan"),
        "keeper": next((p["player"]["name"] for p in sh.get("freeze_frame") or []
                        if not p["teammate"] and p["position"]["name"] == "Goalkeeper"), None),
    }
    if row["on_target"]:
        row["end_y"], row["end_z"] = goal_mouth_point((x, y), sh["end_location"])
    row.update(freeze_frame_features([x, y], sh.get("freeze_frame")))
    return row


def build_table():
    with (DATA / "matches.csv").open() as f:
        matches = list(csv.DictReader(f))
    rows, missing = [], 0
    for m in matches:
        path = DATA / "raw_shots" / f"{m['match_id']}.json"
        if not path.exists():
            missing += 1
            continue
        for s in json.loads(path.read_text()):
            row = shot_row(s)
            row.update(match_id=int(m["match_id"]), competition=m["competition"],
                       split=m["split"], match_date=m["match_date"])
            rows.append(row)
    if missing:
        print(f"нет файлов для {missing} матчей — запустите load_shots.py")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = build_table()
    df.to_csv(DATA / "shots.csv", index=False)
    print(df.groupby(["split", "competition"]).agg(
        matches=("match_id", "nunique"), shots=("id", "size"), goals=("is_goal", "sum")))
