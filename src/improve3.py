"""Третий раунд: больше мужских клубных матчей в обучении сети сайта (вариант C из improve.py).

Дополнительное обучение (выборка train_extra): Ла Лига 2004/05–2014/15 и 2016/17 и АПЛ 2003/04 — в открытых данных
это только матчи Барселоны и Арсенала. Новая отложенная выборка holdout_laliga — Ла Лига 2017/18–2019/20 (матчи
Барселоны) — до финального прогона не открывается.

--cv: leave-one-league-out на лигах 2015/16, правило то же, что в improve.py: «C + доп. данные» остаётся, если log loss
по четырём отложенным лигам вместе ниже, чем у C, и ниже хотя бы в трёх лигах из четырёх.

--final: обучение на лигах 2015/16 и Бундеслиге (и доп. данных). Гипотезы заданы до запуска, поправка Холма на две:
  1) (C + доп. данные) − C < 0 по log loss на holdout_laliga;
  2) то же на holdout_men (её открывали во втором раунде, но этот вариант по ней не выбирали).
Справочно: прежние тесты и xG StatsBomb. Сайт переходит на новую сеть, если она прошла отбор и на обеих отложенных
выборках её log loss ниже, чем у C.

    python src/improve3.py --cv
    python src/improve3.py --final
"""
import argparse

import numpy as np
import pandas as pd

from baseline import DATA
from improve import LEAGUES, fit_predict, report
from improve2 import decide, per_league
from nets import load_frames
from trees import holm

CACHE = DATA / "improve3"
C = {"more": True, "mirror": True}
NEW = {**C, "extra": True}
NAME = "C + доп. данные"
FIT = ["train", "train_more", "train_extra"]  # train_extra учитывается только при extra=True (improve.fit_predict)
HOLDOUTS = {"holdout_laliga": "Ла Лига 2017–2020 (новая отложенная)", "holdout_men": "свежие мужские сезоны 2020–2024"}
TESTS = ["test_men", "test_women", "extra_men", "extra_women"]


def cross_validate(df, players, mask):
    leagues = df["competition"].isin(LEAGUES).to_numpy()
    preds = {}
    for label, opts in [("C", C), (NAME, NEW)]:
        p = np.zeros(len(df))
        for league in LEAGUES:
            held = (df["competition"] == league).to_numpy()
            fit = df["split"].isin(FIT).to_numpy() & ~held
            p[held] = fit_predict(df, players, mask, fit, held, opts, label, (CACHE, f"cv-{league}"))
        preds[label] = p[leagues]
    sub = df[leagues].reset_index(drop=True)
    decide(sub, preds[NAME], preds["C"], f"{NAME} − C")
    preds["StatsBomb xG"] = sub["statsbomb_xg"].to_numpy()
    print("\nlog loss на отложенной лиге:")
    print(pd.DataFrame({k: per_league(sub, v) for k, v in preds.items()}).to_string(float_format="{:.4f}".format))


def final(df, players, mask):
    fit = df["split"].isin(FIT).to_numpy()
    evaluated = df["split"].isin(list(HOLDOUTS) + TESTS).to_numpy()
    sub = df[evaluated].reset_index(drop=True)
    preds = {label: fit_predict(df, players, mask, fit, evaluated, opts, label, (CACHE, "final"))
             for label, opts in [("C", C), (NAME, NEW)]}
    preds["StatsBomb xG"] = sub["statsbomb_xg"].to_numpy()
    pd.set_option("display.width", 160)

    rows = []
    for split, label in HOLDOUTS.items():
        m = (sub["split"] == split).to_numpy()
        r = report(sub[m].reset_index(drop=True), {k: v[m] for k, v in preds.items()},
                   [(NAME, "C"), (NAME, "StatsBomb xG"), ("C", "StatsBomb xG")], label)
        print(r.to_string(index=False, float_format="{:.4f}".format))
        rows.append(r.iloc[0])
    main = pd.DataFrame(rows)
    main.insert(0, "выборка", list(HOLDOUTS.values()))
    main["p Холма"] = holm(main["p"])
    print("\nГипотезы (C + доп. данные − C):")
    print(main.to_string(index=False, float_format="{:.4f}".format))

    print("\nПрежние тесты, уже виденные, — справочно:")
    m = sub["split"].isin(TESTS).to_numpy()
    r = report(sub[m].reset_index(drop=True), {k: v[m] for k, v in preds.items()},
               [(NAME, "C"), (NAME, "StatsBomb xG")], "все четыре")
    print(r.to_string(index=False, float_format="{:.4f}".format))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(DATA / "shots.csv")
    df = df[(df["shot_type"] != "Penalty") & df["split"].isin(FIT + list(HOLDOUTS) + TESTS)].reset_index(drop=True)
    if args.cv:  # выбор не видит ни тестов, ни отложенных выборок
        cv = df[df["split"].isin(FIT)].reset_index(drop=True)
        cross_validate(cv, *load_frames(cv))
    if args.final:
        final(df, *load_frames(df))


if __name__ == "__main__":
    main()
