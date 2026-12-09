"""Скачивает удары из StatsBomb Open Data и сохраняет их по матчам в data/raw_shots/.

Из файла событий матча (~3 МБ) остаются только удары и пасы, после которых
они были нанесены. Повторный запуск докачивает недостающие матчи.

    python src/load_shots.py            # все соревнования из COMPETITIONS
    python src/load_shots.py --only train
    python src/load_shots.py --only train_women
    python src/load_shots.py --only train_more
"""
import argparse
import csv
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
DATA = Path(__file__).resolve().parent.parent / "data"

# имя -> (competition_id, season_id, выборка)
COMPETITIONS = {
    "Premier League 2015/16": (2, 27, "train"),
    "La Liga 2015/16": (11, 27, "train"),
    "Serie A 2015/16": (12, 27, "train"),
    "Ligue 1 2015/16": (7, 27, "train"),
    # пятая лига того же сезона: дополнительное обучение (src/improve.py)
    "1. Bundesliga 2015/16": (9, 27, "train_more"),
    "Euro 2020": (55, 43, "test_men"),
    "World Cup 2022": (43, 106, "test_men"),
    "AFCON 2023": (1267, 107, "test_men"),
    "Euro 2024": (55, 282, "test_men"),
    "Copa America 2024": (223, 282, "test_men"),
    "Women's World Cup 2023": (72, 107, "test_women"),
    "Women's Euro 2025": (53, 315, "test_women"),
    # дополнительный тест: полные турниры до 2021 года, в основные таблицы не входят (nets.py печатает их отдельно)
    "World Cup 2018": (43, 3, "extra_men"),
    "Women's World Cup 2019": (72, 30, "extra_women"),
    "Women's Euro 2022": (53, 106, "extra_women"),
    # женские клубные сезоны: дополнительное обучение (src/women.py), в тест не входят
    "WSL 2018/19": (37, 4, "train_women"),
    "WSL 2019/20": (37, 42, "train_women"),
    "WSL 2020/21": (37, 90, "train_women"),
    "WSL 2023/24": (37, 281, "train_women"),
    "Frauen-Bundesliga 2023/24": (135, 281, "train_women"),
    "Liga F 2023/24": (182, 281, "train_women"),
    "Serie A Women 2023/24": (131, 281, "train_women"),
    "NWSL 2018": (49, 3, "train_women"),
    "NWSL 2023": (49, 107, "train_women"),
}

PASS_FIELDS = ("height", "cross", "through_ball", "cut_back", "switch", "type", "technique")


def fetch_json(url, retries=4):
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def extract_shots(events):
    """Удары матча + краткое описание паса, который к ним привёл."""
    passes = {e["id"]: e for e in events if e["type"]["name"] == "Pass"}
    shots = []
    for e in events:
        if e["type"]["name"] != "Shot":
            continue
        key_pass = passes.get(e["shot"].get("key_pass_id"))
        shots.append({
            "id": e["id"],
            "minute": e["minute"],
            "period": e["period"],
            "team": e["team"]["name"],
            "player": e["player"]["name"],
            "play_pattern": e["play_pattern"]["name"],
            "under_pressure": bool(e.get("under_pressure")),
            "location": e["location"],
            "shot": e["shot"],
            "key_pass": None if key_pass is None else {
                k: key_pass["pass"][k] for k in PASS_FIELDS if k in key_pass["pass"]
            },
        })
    return shots


def load_match(match_id):
    out = DATA / "raw_shots" / f"{match_id}.json"
    if out.exists():
        return 0
    events = fetch_json(f"{BASE}/events/{match_id}.json")
    shots = extract_shots(events)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(shots, ensure_ascii=False))
    tmp.rename(out)
    return len(shots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="train / train_more / test_men / test_women / train_women / extra_men / extra_women")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    (DATA / "raw_shots").mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (cid, sid, split) in COMPETITIONS.items():
        if args.only and split != args.only:
            continue
        for m in fetch_json(f"{BASE}/matches/{cid}/{sid}.json"):
            rows.append({"match_id": m["match_id"], "competition": name, "split": split,
                         "match_date": m["match_date"]})
        print(f"{name}: матчей {sum(r['competition'] == name for r in rows)}", flush=True)

    matches_csv = DATA / "matches.csv"
    old = []
    if matches_csv.exists():
        with matches_csv.open() as f:
            old = [r for r in csv.DictReader(f) if int(r["match_id"]) not in {x["match_id"] for x in rows}]
    with matches_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["match_id", "competition", "split", "match_date"])
        w.writeheader()
        w.writerows(old + rows)

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(load_match, r["match_id"]): r["match_id"] for r in rows}
        for fut in as_completed(futures):
            try:
                fut.result()
                done += 1
            except Exception as exc:
                failed += 1
                print(f"матч {futures[fut]}: ошибка {exc}", file=sys.stderr, flush=True)
            if (done + failed) % 100 == 0:
                print(f"{done + failed}/{len(rows)}", flush=True)
    print(f"готово: {done}, ошибок: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
