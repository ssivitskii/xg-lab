"""Бейзлайны xG: константа, логрег на расстоянии и угле, логрег на всех признаках.

Обучение — 4 лиги 2015/16, пенальти исключены. Оценка:
  1) leave-one-league-out внутри обучающих лиг;
  2) модель на всех лигах -> турниры 2021–2025 (мужские и женские).
Рядом — xG StatsBomb на тех же ударах.

    python src/baseline.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent.parent / "data"

GEO = ["distance", "angle"]
FLAGS = ["under_pressure", "first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won"]
FRAME = ["has_frame", "n_def_in_cone", "gk_in_cone", "nearest_opp", "n_opp_within_3",
         "gk_to_goal", "gk_to_shooter", "gk_off_line"]
CATEGORICAL = ["body_part", "shot_type", "technique", "play_pattern", "assist_type", "pass_height"]


class Constant:
    def fit(self, X, y):
        self.p = y.mean()
        return self

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def logreg_geo():
    return make_pipeline(
        ColumnTransformer([("num", StandardScaler(), GEO)]),
        LogisticRegression(max_iter=1000))


def logreg_full(extra=()):
    """extra — дополнительные числовые признаки, например флаг женского футбола в src/women.py."""
    num = GEO + FLAGS + FRAME + list(extra)
    return make_pipeline(
        ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=2000))


MODELS = {"константа": Constant, "логрег: расстояние+угол": logreg_geo, "логрег: все признаки": logreg_full}


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"удары": len(y), "голы": int(y.sum()), "сумма xG": round(float(p.sum()), 1),
            "log loss": log_loss(y, p), "Brier": brier_score_loss(y, p), "ROC-AUC": roc_auc_score(y, p)}


def evaluate(train, test, models=MODELS):
    rows = {}
    for name, make in models.items():
        model = make().fit(train, train["is_goal"])
        rows[name] = metrics(test["is_goal"], model.predict_proba(test)[:, 1])
    rows["StatsBomb xG"] = metrics(test["is_goal"], test["statsbomb_xg"])
    return pd.DataFrame(rows).T


def main():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"]
    train = df[df["split"] == "train"]
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 140)

    print("== Leave-one-league-out (обучающие лиги 2015/16) ==")
    for league in sorted(train["competition"].unique()):
        print(f"\n-- тест: {league}")
        print(evaluate(train[train["competition"] != league], train[train["competition"] == league]))

    print("\n== Обучение на 4 лигах 2015/16 -> турниры ==")
    for split in ["test_men", "test_women"]:
        test = df[df["split"] == split]
        print(f"\n-- {split}: {', '.join(sorted(test['competition'].unique()))}")
        print(evaluate(train, test))


if __name__ == "__main__":
    main()
