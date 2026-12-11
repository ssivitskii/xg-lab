"""Попытка улучшить attention по сырой расстановке (модель сайта). Каждый шаг добавляется к предыдущему:

  A  база — как в nets.py;
  B  + Бундеслига 2015/16 в обучении (выборка train_more: 34 матча Леверкузена);
  C  + зеркальное отражение по ширине поля: при обучении каждый удар с вероятностью 1/2 отражается
       (координаты игроков по ширине меняют знак, левая и правая нога меняются местами),
       прогноз — среднее логитов исходного и отражённого удара;
  D  + вспомогательная голова исхода удара (гол / сейв / блок / мимо), вес 0.5 в функции потерь.

--cv: выбор только на лигах 2015/16, leave-one-league-out: сеть учится на трёх лигах (и Бундеслиге с шага B),
прогноз на четвёртой. Правило задано до запуска: шаг остаётся, если log loss по четырём отложенным лигам вместе
ниже, чем у предыдущего оставленного варианта, и ниже хотя бы в трёх лигах из четырёх.

--test VARIANT: один прогон выбранного варианта на всех турнирах против базы A и xG StatsBomb.
Гипотеза задана до запуска: вариант − xG StatsBomb < 0 по log loss на всех четырёх тестах вместе.

    python src/improve.py --cv
    python src/improve.py --test C
"""
import argparse
import copy
import hashlib

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.metrics import log_loss
from torch import nn

from baseline import DATA, FLAGS, GEO, metrics
from nets import SEEDS, AttentionNet, load_frames, tabular
from trees import holm, paired_bootstrap, split_by_match

LEAGUES = ["Premier League 2015/16", "La Liga 2015/16", "Serie A 2015/16", "Ligue 1 2015/16"]
VARIANTS = {"A": {}, "B": {"more": True}, "C": {"more": True, "mirror": True},
            "D": {"more": True, "mirror": True, "aux": True}}
OUTCOMES = {"Goal": 0, "Saved": 1, "Saved to Post": 1, "Blocked": 2}  # остальное — мимо (3)
FLIP = np.array([1, -1, 1, -1, 1, 1, 1, 1], dtype=np.float32)  # знак колонок токена игрока при отражении
AUX_WEIGHT = 0.5


class Net(AttentionNet):
    """AttentionNet с выбором ширины d и числа слоёв self-attention; при layers=1 совпадает с AttentionNet."""

    def __init__(self, n_shot, d=32, layers=1, **kw):
        super().__init__(n_shot, d, **kw)
        heads, dropout = kw.get("heads", 4), kw.get("dropout", 0.1)
        self.extra = nn.ModuleList(nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                                              batch_first=True, norm_first=True)
                                   for _ in range(layers - 1))

    def forward(self, x, players, mask):
        if not len(self.extra):
            return super().forward(x, players, mask)
        q = self.shot(x)
        p = torch.cat([self.null.expand(len(x), -1, -1), self.player(players)], 1)
        pad = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool), ~mask], 1)
        for layer in [self.encoder, *self.extra]:
            p = layer(p, src_key_padding_mask=pad)
        pooled, _ = self.pool(q.unsqueeze(1), p, p, key_padding_mask=pad, need_weights=False)
        return self.head(torch.cat([q, pooled.squeeze(1)], -1)).squeeze(-1)


class AuxNet(AttentionNet):
    """AttentionNet с дополнительной головой исхода удара на скрытом слое основной головы."""

    def __init__(self, n_shot, d=32, **kw):
        super().__init__(n_shot, d, **kw)
        self.aux = nn.Linear(d, 4)

    def both(self, x, players, mask):
        q = self.shot(x)
        p = torch.cat([self.null.expand(len(x), -1, -1), self.player(players)], 1)
        pad = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool), ~mask], 1)
        p = self.encoder(p, src_key_padding_mask=pad)
        pooled, _ = self.pool(q.unsqueeze(1), p, p, key_padding_mask=pad, need_weights=False)
        hidden = self.head[:3](torch.cat([q, pooled.squeeze(1)], -1))
        return self.head[3](hidden).squeeze(-1), self.aux(hidden)


def mirrored(df):
    """Тот же удар, отражённый по ширине поля: табличные признаки модели меняются только у части тела."""
    out = df.copy()
    out["body_part"] = df["body_part"].replace({"Left Foot": "Right Foot", "Right Foot": "Left Foot"})
    return out


class Data:
    def __init__(self, df, prep, players, mask):
        self.X = prep.transform(df).astype(np.float32)
        self.Xm = prep.transform(mirrored(df)).astype(np.float32)
        self.P, self.Pm, self.M = players, players * FLIP, mask
        self.y = df["is_goal"].to_numpy()
        self.out = df["outcome"].map(OUTCOMES).fillna(3).astype(int).to_numpy() if "outcome" in df else None

    def batch(self, idx, flip=None):
        X, P = self.X[idx], self.P[idx]
        if flip is not None:
            X, P = np.where(flip[:, None], self.Xm[idx], X), np.where(flip[:, None, None], self.Pm[idx], P)
        return torch.tensor(X), torch.tensor(P), torch.tensor(self.M[idx])


def logits(net, data, idx, mirror):
    with torch.no_grad():
        z = net(*data.batch(idx)).numpy()
        if mirror:
            z = (z + net(*data.batch(idx, np.ones(len(idx), bool))).numpy()) / 2
    return z


def train(data, idx, groups, seed, mirror=False, aux=False, d=32, layers=1,
          max_epochs=200, patience=15, batch=512, lr=1e-3):
    """Как nets.train_net, плюс отражение, голова исхода, ширина и глубина. Возвращает сеть и температуру."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_df, va_df = split_by_match(pd.DataFrame({"match_id": groups}))
    tr, va = idx[tr_df.index.to_numpy()], idx[va_df.index.to_numpy()]
    net = AuxNet(data.X.shape[1]) if aux else Net(data.X.shape[1], d=d, layers=layers)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    bce, ce = nn.BCEWithLogitsLoss(), nn.CrossEntropyLoss()
    best, best_state, bad = np.inf, None, 0
    for _ in range(max_epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            xb, pb, mb = data.batch(b, rng.random(len(b)) < 0.5 if mirror else None)
            opt.zero_grad()
            y = torch.tensor(data.y[b], dtype=torch.float32)
            if aux:
                z, a = net.both(xb, pb, mb)
                loss = bce(z, y) + AUX_WEIGHT * ce(a, torch.tensor(data.out[b]))
            else:
                loss = bce(net(xb, pb, mb), y)
            loss.backward()
            opt.step()
        net.eval()
        val = log_loss(data.y[va], expit(logits(net, data, va, mirror)), labels=[0, 1])
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    z = logits(net, data, va, mirror)
    t = minimize_scalar(lambda t: log_loss(data.y[va], expit(z / t), labels=[0, 1]),
                        bounds=(0.25, 4), method="bounded").x
    return net, t


def fit_predict(df, players, mask, fit, pred, opts, label, cache=None):
    """Обучение на строках fit, прогноз с температурой на строках pred — среднее вероятностей сидов.

    opts: more, extra, mirror, aux, numeric (признаки удара), d, layers, seeds. cache — (папка, имя разбиения):
    прогноз каждого сида сохраняется на диск и при повторном запуске не пересчитывается.
    """
    if not opts.get("more"):
        fit = fit & (df["split"] != "train_more").to_numpy()
    if not opts.get("extra"):
        fit = fit & (df["split"] != "train_extra").to_numpy()
    fit_idx, pred_idx = np.where(fit)[0], np.where(pred)[0]
    data = None
    mirror = opts.get("mirror", False)
    key = hashlib.md5(",".join(f"{k}={opts[k]}" for k in sorted(opts) if k != "seeds").encode()).hexdigest()[:12]
    runs = []
    for seed in opts.get("seeds", SEEDS):
        path = cache and cache[0] / f"{key}__{cache[1].replace('/', '-')}__{seed}.npy"
        if path and path.exists():
            runs.append(np.load(path))
            continue
        if data is None:
            prep = tabular(opts.get("numeric", GEO + FLAGS)).fit(df.iloc[fit_idx])
            data = Data(df, prep, players, mask)
        net, t = train(data, fit_idx, df["match_id"].to_numpy()[fit_idx], seed, mirror, opts.get("aux", False),
                       opts.get("d", 32), opts.get("layers", 1))
        runs.append(expit(logits(net, data, pred_idx, mirror) / t))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, runs[-1])
        print(f"  {label}, сид {seed}: T = {t:.3f}", flush=True)
    return np.mean(runs, axis=0)


def report(df, preds, pairs, label):
    y, g = df["is_goal"].to_numpy(), df["match_id"].to_numpy()
    print(f"\n-- {label}: матчей {df['match_id'].nunique()}, ударов {len(df)}, голов {y.sum()}")
    print(pd.DataFrame({k: metrics(y, v) for k, v in preds.items()}).T.to_string(float_format="{:.4f}".format))
    rows = []
    for a, b in pairs:
        lo, mid, hi, p = paired_bootstrap(y, preds[a], preds[b], g, return_p=True)
        rows.append({"сравнение": f"{a} − {b}", "разница": mid, "2.5%": lo, "97.5%": hi, "p": p})
    return pd.DataFrame(rows)


def cross_validate(df, players, mask):
    is_league = df["competition"].isin(LEAGUES).to_numpy()
    preds = {v: np.zeros(len(df)) for v in VARIANTS}
    for league in LEAGUES:
        held = (df["competition"] == league).to_numpy()
        fit = df["split"].isin(["train", "train_more"]).to_numpy() & ~held
        print(f"Отложена {league}", flush=True)
        for v in VARIANTS:
            preds[v][held] = fit_predict(df, players, mask, fit, held, VARIANTS[v], v)
    preds["StatsBomb xG"] = df["statsbomb_xg"].to_numpy()
    leagues = df[is_league].reset_index(drop=True)
    p = {k: v[is_league] for k, v in preds.items()}

    print("\nlog loss на отложенной лиге:")
    y, comp = leagues["is_goal"].to_numpy(), leagues["competition"].to_numpy()
    table = pd.DataFrame({k: [log_loss(y[comp == lg], v[comp == lg]) for lg in LEAGUES] + [log_loss(y, v)]
                          for k, v in p.items()}, index=LEAGUES + ["вместе"])
    print(table.to_string(float_format="{:.4f}".format))
    print("xG StatsBomb, скорее всего, обучен и на этих лигах, поэтому его строка — не честное сравнение.")

    kept = "A"
    for v in list(VARIANTS)[1:]:
        better = (table[v] < table[kept])
        keep = better["вместе"] and better[LEAGUES].sum() >= 3
        lo, mid, hi = paired_bootstrap(leagues["is_goal"].to_numpy(), p[v], p[kept], leagues["match_id"].to_numpy())
        print(f"{v} − {kept}: {mid:+.4f} [{lo:+.4f}; {hi:+.4f}], лучше в {better[LEAGUES].sum()} лигах из 4 -> "
              f"{'оставить' if keep else 'не брать'}")
        if keep:
            kept = v
    print(f"\nВыбранный вариант: {kept}")


def test(df, players, mask, variant):
    fit = df["split"].isin(["train", "train_more"]).to_numpy()
    tests = df["split"].isin(["test_men", "test_women", "extra_men", "extra_women"]).to_numpy()
    preds = {v: fit_predict(df, players, mask, fit, tests, VARIANTS[v], v) for v in dict.fromkeys(["A", variant])}
    sub = df[tests].reset_index(drop=True)
    preds["StatsBomb xG"] = sub["statsbomb_xg"].to_numpy()
    pairs = [(variant, "StatsBomb xG"), (variant, "A")] if variant != "A" else [("A", "StatsBomb xG")]
    groups = {"мужские 2021–2024": ["test_men"], "женские 2023–2025": ["test_women"], "ЧМ-2018": ["extra_men"],
              "женские 2019–2022": ["extra_women"],
              "все четыре теста (гипотеза)": ["test_men", "test_women", "extra_men", "extra_women"]}
    rows = []
    for label, splits in groups.items():
        m = sub["split"].isin(splits).to_numpy()
        r = report(sub[m].reset_index(drop=True), {k: v[m] for k, v in preds.items()}, pairs, label)
        rows.append(r.assign(тест=label))
    rows = pd.concat(rows)
    rows["p Холма"] = holm(rows["p"])
    pd.set_option("display.width", 160)
    print("\nРазница log loss, 95% бутстрэп по матчам, Холм на все сравнения:")
    print(rows[["тест", "сравнение", "разница", "2.5%", "97.5%", "p", "p Холма"]]
          .to_string(index=False, float_format="{:.4f}".format))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", action="store_true")
    ap.add_argument("--test", choices=list(VARIANTS))
    args = ap.parse_args()
    df = pd.read_csv(DATA / "shots.csv")
    df = df[(df["shot_type"] != "Penalty") & ~df["split"].isin(["train_women"])].reset_index(drop=True)
    players, mask = load_frames(df)
    if args.cv:
        cross_validate(df, players, mask)
    if args.test:
        test(df, players, mask, args.test)


if __name__ == "__main__":
    main()
