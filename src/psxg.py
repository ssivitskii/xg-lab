"""Post-shot xG (PSxG) и рейтинг вратарей.

PSxG — вероятность гола после удара в створ, когда уже известно, куда летит мяч. Признаки — как у xG до удара
(CatBoost из trees.py) плюс точка в створе, но без положения вратаря: выбор позиции — часть мастерства, которое
оцениваем. Поэтому из расстановки остаются только защитники в створе: расстояние до ближайшего соперника и число
соперников рядом считаются и по вратарю. Обучение — удары в створ лиг 2015/16 без пенальти; для самих лиг
прогноз PSxG и xG до удара для сравнения out-of-fold (5 фолдов по матчам), для турниров — модели на всех лигах.

Вратарь: предотвращённые голы = сумма PSxG ударов в створ против него − пропущенные. Полоса ±1,96·√Σp(1−p) —
разброс, который получил бы средний вратарь на тех же ударах только из-за случая. ЧМ-2018 в рейтинг не входит:
там точка удара размечена по-старому (часть сейвов на линии ворот, часть голов — нет), и PSxG на нём заметно хуже.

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
    """PSxG и xG до удара для всех ударов в створ: out-of-fold на лигах, модель на всех лигах — на турнирах."""
    on = df[df["on_target"] == 1].copy()
    train, all_train = on[on["split"] == "train"], df[df["split"] == "train"]
    on["psxg"] = on["xg"] = np.nan
    for tr, te in GroupKFold(5).split(train, groups=train["match_id"]):
        fold = train.iloc[te]
        model = CatBoost(PSXG).fit(train.iloc[tr], train["is_goal"].iloc[tr])
        on.loc[fold.index, "psxg"] = model.predict_proba(fold)[:, 1]
        # xG до удара учится на всех ударах тех же матчей обучения, а не только на ударах в створ
        rest_matches = all_train[~all_train["match_id"].isin(fold["match_id"])]
        pre_shot = CatBoost(PRE_SHOT).fit(rest_matches, rest_matches["is_goal"])
        on.loc[fold.index, "xg"] = pre_shot.predict_proba(fold)[:, 1]
    full = CatBoost(PSXG).fit(train, train["is_goal"])
    rest = on["split"] != "train"
    on.loc[rest, "psxg"] = full.predict_proba(on[rest])[:, 1]
    on.loc[rest, "xg"] = CatBoost(PRE_SHOT).fit(all_train, all_train["is_goal"]).predict_proba(on[rest])[:, 1]
    print(f"PSxG: деревьев {full.n_iter_}")
    return on, full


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


def main():
    pd.set_option("display.width", 200)
    on, _ = fit_predict(load())
    quality(on)
    data = keepers(on)
    (OUT / "keepers.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"\nkeepers.json: {(OUT / 'keepers.json').stat().st_size / 1e3:.0f} КБ")


if __name__ == "__main__":
    main()
