"""Post-shot xG (PSxG) и рейтинг вратарей.

PSxG — вероятность гола после удара в створ, когда уже известно, куда летит мяч. Признаки — как у xG до удара
(CatBoost из trees.py) плюс точка в створе, но без положения вратаря: выбор позиции — часть мастерства, которое
оцениваем. Поэтому из расстановки остаются только защитники в створе: расстояние до ближайшего соперника и число
соперников рядом считаются и по вратарю. Обучение — удары в створ лиг 2015/16 без пенальти; для самих лиг
прогноз PSxG и xG до удара для сравнения out-of-fold (5 фолдов по матчам), для турниров — модели на всех лигах.

Вратарь: предотвращённые голы = сумма PSxG ударов в створ против него − пропущенные. Полоса ±1,96·√Σp(1−p) —
разброс, который получил бы средний вратарь на тех же ударах только из-за случая. ЧМ-2018 в рейтинг не входит:
там точка удара размечена по-старому (часть сейвов на линии ворот, часть голов — нет), и PSxG на нём заметно хуже.

Навык или удача: матчи игрока в лигах делятся на две случайные половины; ковариация его «остатков» (например,
спасённых голов) между половинами — постоянная часть, то есть навык, а остальной разброс — случай. Отсюда доля
навыка в рейтинге по n ударам: n·τ² / (n·τ² + σ²).

    python src/psxg.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from baseline import CATEGORICAL, DATA, FLAGS, GEO
from export_web import OUT, team_ru
from trees import FEATURES as PRE_SHOT
from trees import CatBoost, paired_bootstrap

PSXG = GEO + FLAGS + ["has_frame", "n_def_in_cone"] + CATEGORICAL + ["end_y", "end_z"]
# рейтинги: лиги по отдельности (от 40 ударов в створ), турниры сборных — сумма по турнирам вратаря (от 15)
GROUPS = {
    "Premier League 2015/16": ("epl", "АПЛ 2015/16"), "La Liga 2015/16": ("laliga", "Ла Лига 2015/16"),
    "Serie A 2015/16": ("seriea", "Серия А 2015/16"), "Ligue 1 2015/16": ("ligue1", "Лига 1 2015/16"),
    "test_men": ("men", "Сборные, мужчины: 2021–2024"),
    "test_women": ("women", "Сборные, женщины: 2019–2025"), "extra_women": ("women", "Сборные, женщины: 2019–2025"),
}
TOURNAMENTS = ("men", "women")
# остаток удара, повторяемость которого проверяем: ключ, подпись, только удары в створ, чей навык, остаток
SKILL = [
    ("keeper", "Вратарь: спасённые голы", True, "keeper", lambda d: d["psxg"] - d["is_goal"]),
    ("finishing", "Бьющий: голы минус xG", False, "player", lambda d: d["is_goal"] - d["xg"]),
    ("execution", "Бьющий: PSxG минус xG", False, "player", lambda d: d["psxg"] - d["xg"]),
    ("selection", "Бьющий: xG за удар", False, "player", lambda d: d["xg"]),
]


def load():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[(df["shot_type"] != "Penalty") & (df["split"] != "train_women")].reset_index(drop=True)
    # вратарь без расстановки (50 ударов) — из ближайшего по времени удара той же команды в том же матче
    df["t"] = df["period"] * 1000 + df["minute"]
    known = df.dropna(subset=["keeper"])
    for i in df.index[df["keeper"].isna() & (df["on_target"] == 1)]:
        same = known[(known["match_id"] == df.at[i, "match_id"]) & (known["team"] == df.at[i, "team"])]
        if len(same):
            df.at[i, "keeper"] = same.loc[(same["t"] - df.at[i, "t"]).abs().idxmin(), "keeper"]
    # команда вратаря — соперник бьющего; если в матче била одна команда, берём самую частую у вратаря
    teams = df.groupby("match_id")["team"].unique()
    df["keeper_team"] = [next((t for t in teams[m] if t != team), None) for m, team in zip(df["match_id"], df["team"])]
    df["keeper_team"] = df.groupby(["competition", "keeper"])["keeper_team"].transform(
        lambda s: s.fillna(s.mode().iloc[0]) if s.notna().any() else s)
    return df


def fit_predict(df):
    """xG до удара для всех ударов, PSxG для ударов в створ: out-of-fold на лигах, на турнирах — модели по лигам."""
    df = df.copy()
    on_target = df["on_target"] == 1
    train = df["split"] == "train"
    df["psxg"] = df["xg"] = np.nan
    # фолды матчей — по ударам в створ, как у PSxG; остальные удары матча идут в тот же фолд
    on_train = df[train & on_target]
    fold_of = {m: i for i, (_, te) in enumerate(GroupKFold(5).split(on_train, groups=on_train["match_id"]))
               for m in on_train["match_id"].iloc[te]}
    folds = df["match_id"].map(fold_of).where(train)
    for i in range(5):
        rest, fold = df[train & (folds != i)], df[folds == i]
        model = CatBoost(PSXG).fit(rest[rest["on_target"] == 1], rest.loc[rest["on_target"] == 1, "is_goal"])
        fold_on = fold[fold["on_target"] == 1]
        df.loc[fold_on.index, "psxg"] = model.predict_proba(fold_on)[:, 1]
        # xG до удара учится на всех ударах матчей обучения, а не только на ударах в створ
        df.loc[fold.index, "xg"] = CatBoost(PRE_SHOT).fit(rest, rest["is_goal"]).predict_proba(fold)[:, 1]
    full = CatBoost(PSXG).fit(df[train & on_target], df.loc[train & on_target, "is_goal"])
    test_on = ~train & on_target
    df.loc[test_on, "psxg"] = full.predict_proba(df[test_on])[:, 1]
    df.loc[~train, "xg"] = CatBoost(PRE_SHOT).fit(df[train], df.loc[train, "is_goal"]).predict_proba(df[~train])[:, 1]
    df.loc[~on_target, "psxg"] = 0.0
    print(f"PSxG: деревьев {full.n_iter_}")
    return df


def quality(on):
    print("\n== Удары в створ: PSxG против xG до удара ==")
    rows = []
    for split in ["train", "test_men", "test_women", "extra_men", "extra_women"]:
        s = on[on["split"] == split]
        y = s["is_goal"].to_numpy()
        lo, mid, hi = paired_bootstrap(y, s["psxg"].to_numpy(), s["xg"].to_numpy(), s["match_id"].to_numpy())
        rows.append({"выборка": split + (" (out-of-fold)" if split == "train" else ""), "удары": len(s),
                     "голы": int(y.sum()), "сумма PSxG": s["psxg"].sum(), "сумма xG": s["xg"].sum(),
                     "log loss PSxG": log_loss(y, s["psxg"]), "log loss xG": log_loss(y, s["xg"]),
                     "log loss StatsBomb": log_loss(y, s["statsbomb_xg"]),
                     "AUC PSxG": roc_auc_score(y, s["psxg"]), "AUC xG": roc_auc_score(y, s["xg"]),
                     "PSxG − xG [95%]": f"{mid:+.3f} [{lo:+.3f}; {hi:+.3f}]"})
    print(pd.DataFrame(rows).set_index("выборка").to_string(float_format="{:.3f}".format))


def keepers(on):
    on = on.assign(group=on["competition"].where(on["split"] == "train", on["split"]).map(
        lambda g: GROUPS.get(g, (None,))[0])).dropna(subset=["group"])
    out = []
    for key, g in on.groupby("group", sort=False):
        title = next(t for k, t in GROUPS.values() if k == key)
        min_shots = 15 if key in TOURNAMENTS else 40
        rows = []
        for keeper, k in g.groupby("keeper"):
            if len(k) < min_shots:
                continue
            p = k["psxg"].to_numpy()
            team = k["keeper_team"].mode().iloc[0]
            rows.append({
                "name": keeper, "team": team_ru(team) if key in TOURNAMENTS else team,
                "matches": int(k["match_id"].nunique()), "shots": len(k), "goals": int(k["is_goal"].sum()),
                "psxg": round(float(p.sum()), 2), "band": round(float(1.96 * np.sqrt((p * (1 - p)).sum())), 2),
                # удары для схемы створа: y на линии ворот, высота, PSxG, гол
                "s": [[round(float(a), 1), round(float(b), 1), round(float(c), 3), int(d)]
                      for a, b, c, d in k[["end_y", "end_z", "psxg", "is_goal"]].itertuples(index=False)],
            })
        rows.sort(key=lambda r: r["goals"] - r["psxg"])
        n_out = sum(abs(r["psxg"] - r["goals"]) > r["band"] for r in rows)
        print(f"\n== {title}: вратарей с ≥{min_shots} ударами в створ {len(rows)}, за полосой {n_out} "
              f"(случайно ожидалось бы {0.05 * len(rows):.1f}); всего голов {int(g['is_goal'].sum())}, "
              f"PSxG {g['psxg'].sum():.1f}")
        for r in rows[:5] + [None] + rows[-3:]:
            if r is None:
                print("  ...")
                continue
            print(f"  {r['name']:32s} {r['team'][:22]:22s} удары {r['shots']:3d} голы {r['goals']:3d} "
                  f"PSxG {r['psxg']:5.1f} предотвращено {r['psxg'] - r['goals']:+5.1f} ± {r['band']:.1f}")
        out.append({"key": key, "title": title, "minShots": min_shots,
                    "goals": int(g["is_goal"].sum()), "psxg": round(float(g["psxg"].sum()), 1), "keepers": rows})
    return out


def skill_variance(units, e, n, rng, bias=0.0, splits=200):
    """Дисперсия навыка на удар τ² по строкам «игрок × матч»: units — номер игрока, e — сумма остатков, n — удары.

    Матчи игрока делятся пополам случайно; случай в разных матчах независим, поэтому ковариация сумм половин
    держится только на постоянной части: E[e_A·e_B] = (τ² − bias)·n_A·n_B, где bias — сдвиг от вычитания
    среднего по лиге (по игрокам). Среднее по splits разбиениям."""
    size, out = units.max() + 1, []
    for _ in range(splits):
        a = rng.random(len(e)) < 0.5
        ea, eb = np.bincount(units, e * a, size), np.bincount(units, e * ~a, size)
        na, nb = np.bincount(units, n * a, size), np.bincount(units, n * ~a, size)
        out.append((ea * eb + bias * na * nb).sum() / (na * nb).sum())
    return float(np.mean(out))


def skill_estimate(d, who, rng, boots=300):
    """τ² с 95% интервалом и случайная часть на удар σ² по ударам d: столбцы who, competition, match_id, r."""
    league = d.groupby("competition")["r"]
    r = d["r"] - league.transform("mean")  # уровень лиги — не навык игрока
    # вычитание среднего связывает любые два удара лиги ковариацией −σ²/N; её возвращаем
    bias_of = (r**2).groupby(d["competition"]).mean() / league.size()
    g = pd.DataFrame({"who": d[who], "match": d["match_id"], "r": r,
                      "bias": d["competition"].map(bias_of)}).groupby(["who", "match"])
    g = g.agg(e=("r", "sum"), n=("r", "size"), bias=("bias", "first")).reset_index()
    units = pd.factorize(g["who"])[0]
    e, n = g["e"].to_numpy(), g["n"].to_numpy().astype(float)
    bias = g.groupby(units)["bias"].mean().to_numpy()
    tau2 = skill_variance(units, e, n, rng, bias)
    # случай считаем по суммам за матч: удары одного матча связаны (добивания, один вратарь)
    noise = float((e**2).sum() / n.sum() - tau2 * (n**2).sum() / n.sum())
    # интервал — бутстрэп по игрокам: повторно выбранный игрок становится новым
    rows = np.split(np.argsort(units, kind="stable"), np.cumsum(np.bincount(units))[:-1])
    sample = []
    for _ in range(boots):
        pick = rng.integers(0, len(rows), len(rows))
        idx = np.concatenate([rows[u] for u in pick])
        sample.append(skill_variance(np.repeat(np.arange(len(pick)), [len(rows[u]) for u in pick]),
                                     e[idx], n[idx], rng, bias[pick], splits=20))
    lo, hi = np.percentile(sample, [2.5, 97.5]) if boots else (np.nan, np.nan)
    return {"tau2": tau2, "tau2Lo": float(lo), "tau2Hi": float(hi), "noise": noise}


def skill(shots, boots=300):
    lg, rng, out = shots[shots["split"] == "train"], np.random.default_rng(0), []
    print("\n== Навык или удача: лиги 2015/16, доля навыка в рейтинге по n ударам ==")
    for key, title, on_target, who, residual in SKILL:
        d = lg[lg["on_target"] == 1] if on_target else lg
        d = d.assign(r=residual(d)).dropna(subset=[who])
        v = skill_estimate(d, who, rng, boots)
        tau2, noise = v["tau2"], v["noise"]
        tau, half = [np.sqrt(max(v[k], 0)) for k in ("tau2", "tau2Lo", "tau2Hi")], [  # ударов до доли навыка 1/2
            f"{noise / v[k]:.0f}" if v[k] > 0 else "∞" for k in ("tau2", "tau2Hi", "tau2Lo")]
        print(f"  {title:26s} игроков {d[who].nunique():4d}, ударов {len(d):5d}: τ {tau[0]:.4f} [{tau[1]:.4f}; "
              f"{tau[2]:.4f}], σ {np.sqrt(noise):.3f}, половина навыка с {half[0]} ударов [{half[1]}; {half[2]}], "
              f"на 100 ударах {100 * tau2 / (100 * tau2 + noise):.2f}")
        out.append({"key": key, "title": title, "onTarget": on_target, **{k: float(f"{x:.4g}") for k, x in v.items()}})
    on = lg[lg["on_target"] == 1].groupby("keeper").size()
    season = {"keeper": int(on[on >= 40].median()), "shooter": int(lg.groupby("player").size().nlargest(50).median())}
    print(f"  сезон: основной вратарь {season['keeper']} ударов в створ, 50 самых бьющих — {season['shooter']} ударов")
    return {"metrics": out, "season": season}


def main():
    pd.set_option("display.width", 200)
    shots = fit_predict(load())
    on = shots[shots["on_target"] == 1]
    quality(on)
    for name, data in [("keepers.json", keepers(on)), ("skill.json", skill(shots))]:
        (OUT / name).write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
        print(f"\n{name}: {(OUT / name).stat().st_size / 1e3:.0f} КБ")


if __name__ == "__main__":
    main()
