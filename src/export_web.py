"""Данные для веб-симулятора xG -> web/public/data/.

Обучает attention-сеть по сырой расстановке — вариант C из src/improve.py с доп. данными из src/improve3.py:
лиги 2015/16, Бундеслига, сезоны Барселоны и Арсенала (train_extra), отражение по ширине поля, 3 сида
с температурой по валидации — и логрег на геометрии и сохраняет:
  model.json         — веса, параметры предобработки и пресеты (реальные удары из теста);
  matches.json       — тестовые матчи по турнирам: команды, счёт, сумма xG модели и StatsBomb;
  shots/<турнир>.json — удары матчей с расстановкой и xG модели. Пенальти модель не оценивает:
                        для них взят xG StatsBomb; удары серии пенальти идут только в её счёт.

Списки матчей (команды, счёт, стадия) скачиваются из StatsBomb Open Data.

    python src/export_web.py
"""
import json

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from baseline import CATEGORICAL, DATA, FLAGS, GEO, logreg_geo
from improve import Data, logits
from improve import train as train_net
from load_shots import BASE, COMPETITIONS, fetch_json
from nets import SEEDS, AttentionNet, load_frames, tabular

OUT = DATA.parent / "web" / "public" / "data"
NUMERIC = GEO + FLAGS


# названия для русского интерфейса
COMPETITION_RU = {
    "Euro 2020": ("euro2020", "Евро-2020"), "World Cup 2022": ("wc2022", "ЧМ-2022"),
    "AFCON 2023": ("afcon2023", "Кубок африканских наций 2023"), "Euro 2024": ("euro2024", "Евро-2024"),
    "Copa America 2024": ("copa2024", "Копа Америка 2024"),
    "Women's World Cup 2023": ("wwc2023", "Женский ЧМ-2023"), "Women's Euro 2025": ("weuro2025", "Женский Евро-2025"),
}
STAGE_RU = {"Group Stage": "Групповой этап", "Round of 16": "1/8 финала", "Quarter-finals": "1/4 финала",
            "Semi-finals": "1/2 финала", "3rd Place Final": "Матч за 3-е место", "Final": "Финал"}
TEAM_RU = {
    "Albania": "Албания", "Algeria": "Алжир", "Angola": "Ангола", "Argentina": "Аргентина", "Australia": "Австралия",
    "Austria": "Австрия", "Belgium": "Бельгия", "Bolivia": "Боливия", "Brazil": "Бразилия",
    "Burkina Faso": "Буркина-Фасо", "Cameroon": "Камерун", "Canada": "Канада", "Cape Verde Islands": "Кабо-Верде",
    "Chile": "Чили", "China PR": "Китай", "Colombia": "Колумбия", "Congo DR": "ДР Конго", "Costa Rica": "Коста-Рика",
    "Croatia": "Хорватия", "Czech Republic": "Чехия", "Côte d'Ivoire": "Кот-д'Ивуар", "Denmark": "Дания",
    "Ecuador": "Эквадор", "Egypt": "Египет", "England": "Англия", "Equatorial Guinea": "Экваториальная Гвинея",
    "Finland": "Финляндия", "France": "Франция", "Gambia": "Гамбия", "Georgia": "Грузия", "Germany": "Германия",
    "Ghana": "Гана", "Guinea": "Гвинея", "Guinea-Bissau": "Гвинея-Бисау", "Haiti": "Гаити", "Hungary": "Венгрия",
    "Iceland": "Исландия", "Iran": "Иран", "Italy": "Италия", "Jamaica": "Ямайка", "Japan": "Япония",
    "Korea Republic": "Южная Корея", "South Korea": "Южная Корея", "Mali": "Мали", "Mauritania": "Мавритания",
    "Mexico": "Мексика", "Morocco": "Марокко", "Mozambique": "Мозамбик", "Namibia": "Намибия",
    "Netherlands": "Нидерланды", "New Zealand": "Новая Зеландия", "Nigeria": "Нигерия",
    "North Macedonia": "Северная Македония", "Northern Ireland": "Северная Ирландия", "Norway": "Норвегия",
    "Panama": "Панама", "Paraguay": "Парагвай",
    "Peru": "Перу", "Philippines": "Филиппины", "Poland": "Польша", "Portugal": "Португалия", "Qatar": "Катар",
    "Republic of Ireland": "Ирландия", "Romania": "Румыния", "Russia": "Россия", "Saudi Arabia": "Саудовская Аравия",
    "Scotland": "Шотландия", "Senegal": "Сенегал", "Serbia": "Сербия", "Slovakia": "Словакия",
    "Slovenia": "Словения", "South Africa": "ЮАР", "Spain": "Испания", "Sweden": "Швеция",
    "Switzerland": "Швейцария", "Tanzania": "Танзания", "Thailand": "Таиланд", "Tunisia": "Тунис",
    "Turkey": "Турция",
    "Ukraine": "Украина", "United States": "США", "Uruguay": "Уругвай", "Venezuela": "Венесуэла",
    "Vietnam": "Вьетнам", "Wales": "Уэльс", "Zambia": "Замбия",
}


def team_ru(name):
    base = name.removesuffix(" Women's").removesuffix(" W").removeprefix("WNT ")
    return TEAM_RU[base]


def rounded(t):
    return np.round(t.detach().numpy().astype(np.float64), 6).tolist()


def onehot_columns(ohe, train):
    """Для каждого категориального признака: значение -> номер столбца one-hot (редкие -> общий столбец)."""
    offset, out = len(NUMERIC), {}
    base = train[CATEGORICAL].mode().iloc[[0]]
    for i, col in enumerate(CATEGORICAL):
        values = list(ohe.categories_[i])
        rows = pd.concat([base] * len(values), ignore_index=True)
        rows[col] = values
        block = ohe.transform(rows)
        cols = [k for k, n in enumerate(ohe.get_feature_names_out()) if n.startswith(col + "_")]
        out[col] = {v: offset + int(cols[0] + np.argmax(block[r, cols])) for r, v in enumerate(values)}
    return out


def pick_examples(test, p):
    """Пресеты: реальные удары из турниров, разные по ситуации."""
    test = test.assign(p=p)
    euro = test[test["competition"].str.contains("Euro")]
    picks = [
        ("Один на один", test[(test["one_on_one"] == 1) & (test["is_goal"] == 1)].nlargest(1, "p")),
        ("Голова после навеса", euro[(euro["body_part"] == "Head") & (euro["assist_type"] == "cross")
                                     & (euro["is_goal"] == 1)].nlargest(1, "statsbomb_xg")),
        ("Издалека", test[(test["distance"] > 25) & (test["is_goal"] == 1)].nsmallest(1, "p")),
        ("Штрафной", test[(test["shot_type"] == "Free Kick") & (test["is_goal"] == 1)].nlargest(1, "statsbomb_xg")),
        ("Защитник на линии удара", test[(test["n_def_in_cone"] >= 3) & (test["distance"] < 12)].nsmallest(1, "p")),
        ("Острый угол", test[(test["angle"] < 0.2) & (test["distance"] < 10)].nlargest(1, "statsbomb_xg")),
    ]
    return [(name, row.iloc[0]) for name, row in picks if len(row)]


def scene(row, frame):
    return {
        "shooter": [row["x"], row["y"]],
        "players": [{"x": f["location"][0], "y": f["location"][1], "mate": bool(f["teammate"]),
                     "gk": f["position"]["name"] == "Goalkeeper"} for f in (frame or [])],
        "cat": {c: row[c] for c in CATEGORICAL},
        "flags": {c: int(row[c]) for c in FLAGS},
    }


def shot_record(row, side, xg, frame):
    return {"t": side, "m": int(row["minute"]), "p": int(row["period"]), "x": round(float(row["x"]), 1),
            "y": round(float(row["y"]), 1), "xg": round(float(xg), 6), "sb": round(float(row["statsbomb_xg"]), 4),
            "g": int(row["is_goal"]), "pl": row["player"], "pen": int(row["shot_type"] == "Penalty"),
            "c": [row[c] for c in CATEGORICAL], "f": [int(row[c]) for c in FLAGS],
            "fr": [[round(q["location"][0], 1), round(q["location"][1], 1),
                    int(bool(q["teammate"])) + 2 * int(q["position"]["name"] == "Goalkeeper")] for q in (frame or [])]}


def export_matches(p_by_id, frames):
    """matches.json и shots/<турнир>.json: тестовые матчи с ударами, xG модели и счётом."""
    shots = pd.read_csv(DATA / "shots.csv")
    shots = shots[shots["split"].str.startswith("test")]
    index = []
    (OUT / "shots").mkdir(parents=True, exist_ok=True)
    for comp, (cid, sid, _) in [(k, v) for k, v in COMPETITIONS.items() if k in COMPETITION_RU]:
        key, title = COMPETITION_RU[comp]
        matches, by_match = [], {}
        schedule = fetch_json(f"{BASE}/matches/{cid}/{sid}.json")
        for m in sorted(schedule, key=lambda m: (m["match_date"], m["kick_off"] or "")):
            home, away = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
            g = shots[shots["match_id"] == m["match_id"]]
            assert set(g["team"]) <= {home, away}, (m["match_id"], set(g["team"]))
            records, xg, sb, goals, pens = [], [0.0, 0.0], [0.0, 0.0], [0, 0], [0, 0]
            for _, row in g.sort_values(["period", "minute"]).iterrows():
                side = int(row["team"] == away)
                if row["period"] == 5:
                    pens[side] += int(row["is_goal"])
                    continue
                value = row["statsbomb_xg"] if row["shot_type"] == "Penalty" else p_by_id[row["id"]]
                records.append(shot_record(row, side, value, frames.get(row["id"])))
                xg[side] += value
                sb[side] += row["statsbomb_xg"]
                goals[side] += int(row["is_goal"])
            score = [m["home_score"], m["away_score"]]
            group = m["home_team"].get("home_team_group")
            stage = STAGE_RU[m["competition_stage"]["name"]]
            matches.append({
                "id": m["match_id"], "date": m["match_date"],
                "stage": f"{stage}, группа {group.split()[-1]}" if group and stage == "Групповой этап" else stage,
                "home": team_ru(home), "away": team_ru(away), "score": score,
                "pens": pens if (g["period"] == 5).any() else None,
                "own": [score[0] - goals[0], score[1] - goals[1]],
                "xg": [round(v, 2) for v in xg], "sb": [round(v, 2) for v in sb], "n": len(records),
            })
            by_match[m["match_id"]] = records
        (OUT / "shots" / f"{key}.json").write_text(json.dumps(by_match, ensure_ascii=False, separators=(",", ":")))
        index.append({"key": key, "title": title, "women": comp.startswith("Women"), "matches": matches})
        print(f"{title}: матчей {len(matches)}, ударов {sum(x['n'] for x in matches)}, "
              f"{(OUT / 'shots' / f'{key}.json').stat().st_size / 1e3:.0f} КБ", flush=True)
    (OUT / "matches.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))


def main():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    players, mask = load_frames(df)
    fit = df["split"].isin(["train", "train_more", "train_extra"]).to_numpy()
    train = df[fit]
    prep = tabular(NUMERIC).fit(train)
    data = Data(df, prep, players, mask)
    X, every, fit_idx = data.X, np.arange(len(df)), np.where(fit)[0]
    nets, temperatures, preds = [], [], []
    for seed in SEEDS:
        net, t = train_net(data, fit_idx, train["match_id"].to_numpy(), seed, mirror=True)
        nets.append(net)
        temperatures.append(t)
        preds.append(expit(logits(net, data, every, mirror=True) / t))
        print(f"сид {seed}: температура {t:.3f}", flush=True)
    p = np.mean(preds, axis=0)

    # проверка: округление весов до 6 знаков почти не меняет прогноз
    rounded_preds = []
    for net, t in zip(nets, temperatures):
        copy = AttentionNet(X.shape[1])
        copy.load_state_dict({k: torch.tensor(rounded(v), dtype=torch.float32) for k, v in net.state_dict().items()})
        rounded_preds.append(expit(logits(copy.eval(), data, every, mirror=True) / t))
    p_site = np.mean(rounded_preds, 0)  # ровно та сеть, что работает в браузере
    print(f"макс. изменение xG от округления весов: {np.abs(p_site - p).max():.2e}")

    leagues = df[df["split"] == "train"]  # логрег на геометрии для сравнения — как в отчёте, на четырёх лигах
    geo = logreg_geo().fit(leagues, leagues["is_goal"].to_numpy())
    scaler, lr = geo[0].named_transformers_["num"], geo[-1]
    num = prep.named_transformers_["num"]
    imputer, std = num[0], num[1]

    is_test = df["split"].str.startswith("test").to_numpy()
    test = df[is_test]
    frames = {}
    for mid in test["match_id"].unique():
        for s in json.loads((DATA / "raw_shots" / f"{mid}.json").read_text()):
            frames[s["id"]] = s["shot"].get("freeze_frame")
    examples = []
    for name, row in pick_examples(test, p[is_test]):
        examples.append({"name": name, "player": row["player"], "team": team_ru(row["team"]),
                         "minute": int(row["minute"]),
                         "period": int(row["period"]),
                         "competition": row["competition"], "goal": int(row["is_goal"]),
                         "statsbomb_xg": round(float(row["statsbomb_xg"]), 3), **scene(row, frames[row["id"]])})
        print(f"{name}: {row['player']}, {row['competition']}, xG сети {row['p']:.3f}, гол {row['is_goal']}")

    model = {
        "numeric": NUMERIC,
        "median": imputer.statistics_.tolist(), "mean": std.mean_.tolist(), "scale": std.scale_.tolist(),
        "onehot": onehot_columns(prep.named_transformers_["cat"], train),
        "n_shot": int(X.shape[1]),
        "nets": [{k: rounded(v) for k, v in net.state_dict().items()} for net in nets],
        "temperatures": [round(float(t), 6) for t in temperatures],
        "geo": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])},
        "examples": examples,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "model.json").write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")))
    print(f"model.json: {(OUT / 'model.json').stat().st_size / 1e3:.0f} КБ", flush=True)
    export_matches(dict(zip(test["id"], p_site[is_test])), frames)


if __name__ == "__main__":
    main()
