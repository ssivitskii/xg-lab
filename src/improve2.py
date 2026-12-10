"""Второй раунд улучшений сети сайта (вариант C из improve.py). Каждый шаг добавляется к последнему оставленному:

  E  + контекст атаки: добивание, длительность владения, число точных передач в нём, продвижение мяча за 10 с
       (load_shots.context_features);
  F  + ширина сети d = 64 вместо 32;
  G  + два слоя self-attention вместо одного;
  H  + 5 сидов вместо 3;
  ансамбль — среднее логитов сети и CatBoost (trees.CatBoost на своих признаках плюс контекст, если взят E)
       с весом CatBoost w из {0.25, 0.5, 0.75}.

--cv: выбор только на лигах 2015/16, leave-one-league-out, правило то же, что в improve.py: шаг остаётся, если
log loss по четырём отложенным лигам вместе ниже, чем у последнего оставленного варианта, и ниже хотя бы в трёх
лигах из четырёх. Для ансамбля берётся лучший по четырём лигам вместе вес, и ансамбль проходит то же правило против
сети без него. Выбор сохраняется в data/improve2/choice.json.

--final: один прогон выбора. Обучение на лигах 2015/16 и Бундеслиге, проверка на отложенной выборке holdout_men
(свежие мужские сезоны, до этого прогона не открывались) и, для справки, на четырёх прежних тестах, которые уже
видены. Гипотезы заданы до запуска, поправка Холма на две:
  1) выбор − C < 0 по log loss на holdout_men;
  2) выбор − xG StatsBomb < 0 на holdout_men.

Прогноз каждого сида и CatBoost сохраняется в data/improve2/ и при перезапуске не пересчитывается.

    python src/improve2.py --cv
    python src/improve2.py --final
"""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss

from baseline import DATA, FLAGS, GEO, logreg_full
from features import CONTEXT
from improve import LEAGUES, fit_predict, report
from nets import load_frames
from trees import FEATURES, CatBoost, holm, paired_bootstrap

CACHE = DATA / "improve2"
BASE = {"more": True, "mirror": True}  # вариант C
STEPS = [("E", {"numeric": tuple(GEO + FLAGS + CONTEXT)}), ("F", {"d": 64}), ("G", {"layers": 2}),
         ("H", {"seeds": (0, 1, 2, 3, 4)})]
WEIGHTS = (0.25, 0.5, 0.75)
FIT = ["train", "train_more"]


def catboost(df, fit, pred, context, name):
    path = CACHE / f"catboost_{'context' if context else 'base'}__{name.replace('/', '-')}.npy"
    if path.exists():
        return np.load(path)
    p = CatBoost(FEATURES + (CONTEXT if context else [])).fit(df[fit], df["is_goal"][fit]).predict_proba(df[pred])[:, 1]
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, p)
    print(f"  CatBoost {name}", flush=True)
    return p


def blend(p_net, p_cb, w):
    eps = 1e-6
    return expit((1 - w) * logit(np.clip(p_net, eps, 1 - eps)) + w * logit(np.clip(p_cb, eps, 1 - eps)))


def lolo(df, players, mask, opts, label):
    p = np.zeros(len(df))
    for league in LEAGUES:
        held = (df["competition"] == league).to_numpy()
        fit = df["split"].isin(FIT).to_numpy() & ~held
        p[held] = fit_predict(df, players, mask, fit, held, opts, label, (CACHE, f"cv-{league}"))
    return p


def per_league(df, p):
    y, comp = df["is_goal"].to_numpy(), df["competition"].to_numpy()
    return pd.Series([log_loss(y[comp == lg], p[comp == lg]) for lg in LEAGUES] + [log_loss(y, p)],
                     index=LEAGUES + ["вместе"])


def decide(df, new, old, label):
    a, b = per_league(df, new), per_league(df, old)
    better = (a < b)[LEAGUES].sum()
    keep = a["вместе"] < b["вместе"] and better >= 3
    lo, mid, hi = paired_bootstrap(df["is_goal"].to_numpy(), new, old, df["match_id"].to_numpy())
    print(f"{label}: {mid:+.4f} [{lo:+.4f}; {hi:+.4f}], лучше в {better} лигах из 4 -> "
          f"{'оставить' if keep else 'не брать'}", flush=True)
    return keep


def cross_validate(df, players, mask):
    leagues = df["competition"].isin(LEAGUES).to_numpy()
    sub = df[leagues].reset_index(drop=True)
    kept, kept_name = dict(BASE), "C"
    preds = {"C": lolo(df, players, mask, kept, "C")[leagues]}
    taken = []
    for name, step in STEPS:
        opts = {**kept, **step}
        preds[name] = lolo(df, players, mask, opts, name)[leagues]
        if decide(sub, preds[name], preds[kept_name], f"{name} − {kept_name}"):
            kept, kept_name = opts, name
            taken.append(name)

    context = "numeric" in kept
    cb = np.zeros(len(df))
    for league in LEAGUES:
        held = (df["competition"] == league).to_numpy()
        cb[held] = catboost(df, df["split"].isin(FIT).to_numpy() & ~held, held, context, f"cv-{league}")
    preds["CatBoost"] = cb[leagues]
    for w in WEIGHTS:
        preds[f"ансамбль w={w}"] = blend(preds[kept_name], preds["CatBoost"], w)
    best_w = min(WEIGHTS, key=lambda w: log_loss(sub["is_goal"], preds[f"ансамбль w={w}"]))
    ensemble = decide(sub, preds[f"ансамбль w={best_w}"], preds[kept_name], f"ансамбль w={best_w} − {kept_name}")

    preds["StatsBomb xG"] = sub["statsbomb_xg"].to_numpy()
    print("\nlog loss на отложенной лиге:")
    print(pd.DataFrame({k: per_league(sub, v) for k, v in preds.items()}).to_string(float_format="{:.4f}".format))
    print("xG StatsBomb, скорее всего, обучен и на этих лигах, поэтому его строка — не честное сравнение.")
    choice = {"steps": taken, "opts": kept, "ensemble_weight": best_w if ensemble else 0.0}
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "choice.json").write_text(json.dumps(choice, ensure_ascii=False))
    print(f"\nВыбор: C + {', '.join(taken) or 'ничего'}, вес CatBoost в ансамбле {choice['ensemble_weight']}")


def final(df, players, mask):
    choice = json.loads((CACHE / "choice.json").read_text())
    opts = {k: tuple(v) if isinstance(v, list) else v for k, v in choice["opts"].items()}
    w = choice["ensemble_weight"]
    fit = df["split"].isin(FIT).to_numpy()
    evaluated = df["split"].isin(["holdout_men", "test_men", "test_women", "extra_men", "extra_women"]).to_numpy()
    sub = df[evaluated].reset_index(drop=True)
    preds = {"C": fit_predict(df, players, mask, fit, evaluated, BASE, "C", (CACHE, "final"))}
    if opts != BASE:
        preds["выбор"] = fit_predict(df, players, mask, fit, evaluated, opts, "выбор", (CACHE, "final"))
    else:
        preds["выбор"] = preds["C"]
    if w:
        cb = catboost(df, fit, evaluated, "numeric" in opts, "final")
        preds["выбор"] = blend(preds["выбор"], cb, w)
    preds["StatsBomb xG"] = sub["statsbomb_xg"].to_numpy()
    print(f"Выбор: C + {', '.join(choice['steps']) or 'ничего'}, вес CatBoost {w}")

    pd.set_option("display.width", 160)
    pairs = [("выбор", "C"), ("выбор", "StatsBomb xG")]
    m = (sub["split"] == "holdout_men").to_numpy()
    main = report(sub[m].reset_index(drop=True), {k: v[m] for k, v in preds.items()}, pairs,
                  "отложенная выборка: свежие мужские сезоны (гипотезы)")
    main["p Холма"] = holm(main["p"])
    print(main.to_string(index=False, float_format="{:.4f}".format))
    lo, mid, hi, p = paired_bootstrap(sub["is_goal"].to_numpy()[m], preds["C"][m], preds["StatsBomb xG"][m],
                                      sub["match_id"].to_numpy()[m], return_p=True)
    print(f"Справочно, вне гипотез: C − StatsBomb xG {mid:+.4f} [{lo:+.4f}; {hi:+.4f}], p = {p:.3f}")
    print("\nПо турнирам отложенной выборки (log loss, справочно):")
    comp, y = sub["competition"].to_numpy(), sub["is_goal"].to_numpy()
    names = sorted(set(comp[m]))
    print(pd.DataFrame({k: [log_loss(y[comp == c], v[comp == c], labels=[0, 1]) for c in names]
                        for k, v in preds.items()}, index=names).to_string(float_format="{:.4f}".format))

    print("\nПрежние тесты, уже виденные, — справочно:")
    for label, splits in {"мужские 2021–2024": ["test_men"], "женские 2023–2025": ["test_women"],
                          "ЧМ-2018": ["extra_men"], "женские 2019–2022": ["extra_women"],
                          "все четыре": ["test_men", "test_women", "extra_men", "extra_women"]}.items():
        m = sub["split"].isin(splits).to_numpy()
        r = report(sub[m].reset_index(drop=True), {k: v[m] for k, v in preds.items()}, pairs, label)
        print(r.to_string(index=False, float_format="{:.4f}".format))


def context_logreg(df):
    """Диагностика: даёт ли контекст атаки что-то логрегу на всех признаках (leave-one-league-out)."""
    goal = df.groupby("rebound")["is_goal"].mean()
    print(f"\nДоля голов: добивания {goal[1]:.3f}, остальные удары {goal[0]:.3f}")
    rows = {}
    for name, extra in [("логрег", ()), ("логрег + контекст", tuple(CONTEXT))]:
        p = np.zeros(len(df))
        for league in LEAGUES:
            held = (df["competition"] == league).to_numpy()
            fit = df[df["split"] == "train"][~held[(df["split"] == "train").to_numpy()]]
            p[held] = logreg_full(extra).fit(fit, fit["is_goal"]).predict_proba(df[held])[:, 1]
        rows[name] = per_league(df, p)
    print(pd.DataFrame(rows).to_string(float_format="{:.4f}".format))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()
    df = pd.read_csv(DATA / "shots.csv")
    df = df[(df["shot_type"] != "Penalty") & ~df["split"].isin(["train_women"])].reset_index(drop=True)
    if args.cv:  # выбор не видит ни тестов, ни отложенной выборки
        cv = df[df["split"].isin(FIT)].reset_index(drop=True)
        cross_validate(cv, *load_frames(cv))
        context_logreg(cv[cv["competition"].isin(LEAGUES)].reset_index(drop=True))
    if args.final:
        final(df, *load_frames(df))


if __name__ == "__main__":
    main()
