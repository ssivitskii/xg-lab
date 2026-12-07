"""Женские клубные сезоны в обучении: становится ли модель лучше на тех же турнирах.

Варианты обучения:
  A — лиги 2015/16, как в остальных скриптах;
  B — A + женские клубные сезоны 2018–2024 (split train_women);
  C — attention-сети из A, дообученные на женских клубах с шагом 1e-4 и ранней остановкой по 15% их матчей.
Нужен ли в B признак «женский футбол», решается до теста: CatBoost на B с ним и без него, валидация на 15% матчей
обучения, критерий — среднее log loss по мужским и женским валидационным матчам. Турниры в выборе не участвуют.
Затем логрег, CatBoost и attention-сеть (3 сида) обучаются на A и на B и сравниваются парным бутстрэпом по матчам,
в том числе отдельно на женском Евро-2025 — он сыгран после всех клубных сезонов B.

    python src/women.py
"""
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from baseline import DATA, FLAGS, GEO, logreg_full, metrics
from nets import SEEDS, AttentionNet, load_frames, predict, tabular, train_net
from trees import FEATURES, CatBoost, paired_bootstrap, split_by_match

TESTS = ["test_men", "test_women"]


def load():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    df["women"] = df["split"].isin(["train_women", "test_women"]).astype(int)
    return df


def choose_flag(train):
    """Валидация CatBoost с признаком «женский футбол» и без него на отложенных матчах обучения."""
    tr, va = split_by_match(train)
    scores = {}
    for flag in (False, True):
        cb = CatBoost(FEATURES + ["women"] if flag else FEATURES).fit(tr, tr["is_goal"])
        p = cb.predict_proba(va)[:, 1]
        by_sex = [log_loss(va["is_goal"][va["women"] == w], p[(va["women"] == w).to_numpy()]) for w in (0, 1)]
        scores[flag] = (float(np.mean(by_sex)), *by_sex)
        print(f"  признак women={flag}: среднее {scores[flag][0]:.4f} (мужчины {by_sex[0]:.4f}, "
              f"женщины {by_sex[1]:.4f}), деревьев {cb.n_iter_}", flush=True)
    return scores[True][0] < scores[False][0]


def fit_predict(df, is_train, extra, players, mask):
    """Логрег, CatBoost и attention-сеть на строках is_train -> прогнозы для всей таблицы, сети и их вход."""
    train = df[is_train]
    y = train["is_goal"].to_numpy()
    out = {
        "логрег": logreg_full(extra).fit(train, y).predict_proba(df)[:, 1],
        "CatBoost": CatBoost(FEATURES + extra).fit(train, y).predict_proba(df)[:, 1],
    }
    X = tabular(GEO + FLAGS + extra).fit(train).transform(df).astype(np.float32)
    runs, nets = [], []
    for seed in SEEDS:
        net, epochs = train_net(lambda n: AttentionNet(n), X[is_train], players[is_train], mask[is_train],
                                y, train["match_id"].to_numpy(), seed)
        runs.append(predict(net, X, players, mask))
        nets.append(net)
        print(f"  attention, сид {seed}: эпох {epochs}", flush=True)
    out["attention"] = np.mean(runs, axis=0)
    return out, nets, X


def finetune(df, nets, X, players, mask):
    """Вариант C: каждая сеть из A дообучается только на женских клубах с меньшим шагом."""
    is_w = (df["split"] == "train_women").to_numpy()
    y, groups = df["is_goal"].to_numpy()[is_w], df["match_id"].to_numpy()[is_w]
    runs = []
    for seed, net in zip(SEEDS, nets):
        tuned, epochs = train_net(lambda n, net=net: copy.deepcopy(net), X[is_w], players[is_w], mask[is_w], y, groups,
                                  seed, lr=1e-4)
        runs.append(predict(tuned, X, players, mask))
        print(f"  дообучение, сид {seed}: эпох {epochs}", flush=True)
    return np.mean(runs, axis=0)


def main():
    df = load()
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 160)
    print(df[df["split"].str.startswith("train")].groupby(["split", "competition"])
          .agg(матчи=("match_id", "nunique"), удары=("id", "size"), голы=("is_goal", "sum")).to_string(), "\n")

    is_a = (df["split"] == "train").to_numpy()
    is_b = df["split"].isin(["train", "train_women"]).to_numpy()
    print("Выбор признака «женский футбол» (валидация на 15% матчей обучения B):", flush=True)
    extra = ["women"] if choose_flag(df[is_b]) else []
    print(f"  -> в B {'используется' if extra else 'не используется'}\n", flush=True)

    players, mask = load_frames(df)
    print("Обучение на A (лиги 2015/16):", flush=True)
    pa, nets_a, X_a = fit_predict(df, is_a, [], players, mask)
    print("Обучение на B (+ женские клубы):", flush=True)
    pb, _, _ = fit_predict(df, is_b, extra, players, mask)
    print("C: дообучение attention из A на женских клубах:", flush=True)
    pc = finetune(df, nets_a, X_a, players, mask)

    for split in TESTS:
        m = (df["split"] == split).to_numpy()
        y, groups = df["is_goal"].to_numpy()[m], df["match_id"].to_numpy()[m]
        rows = {f"{name} · {v}": metrics(y, p[name][m]) for name in pa for v, p in [("A", pa), ("B", pb)]}
        rows["attention · C"] = metrics(y, pc[m])
        rows["xG StatsBomb"] = metrics(y, df["statsbomb_xg"].to_numpy()[m])
        print(f"\n-- {split}")
        print(pd.DataFrame(rows).T.to_string())
        print("Разница log loss B минус A, 95% бутстрэп по матчам (<0 — B лучше):")
        for name in pa:
            lo, mid, hi = paired_bootstrap(y, pb[name][m], pa[name][m], groups)
            print(f"  {name:10s} {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")
        for ref, p in [("A", pa), ("B", pb)]:
            lo, mid, hi = paired_bootstrap(y, pc[m], p["attention"][m], groups)
            print(f"  attention C минус {ref}: {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")

    # женский Евро-2025 сыгран после всех клубных сезонов B — проверка без данных из будущего
    print("\nПо женским турнирам отдельно, B минус A:")
    for comp, g in df[df["split"] == "test_women"].groupby("competition"):
        m = df.index.isin(g.index)
        print(f"  {comp}: матчей {g['match_id'].nunique()}, ударов {len(g)}, голов {g['is_goal'].sum()}")
        for name in pa:
            lo, mid, hi = paired_bootstrap(g["is_goal"].to_numpy(), pb[name][m], pa[name][m], g["match_id"].to_numpy())
            print(f"    {name:10s} {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")
        lo, mid, hi = paired_bootstrap(g["is_goal"].to_numpy(), pc[m], pa["attention"][m], g["match_id"].to_numpy())
        print(f"    attention C минус A: {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")


if __name__ == "__main__":
    main()
