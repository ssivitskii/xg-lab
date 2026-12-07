"""Нейросети для xG: MLP на табличных признаках и attention по расстановке игроков.

Модели:
  MLP                     — те же признаки, что у логрега (лекции 9–10);
  attention: сырая расстановка — признаки удара БЕЗ ручных признаков расстановки + координаты всех игроков;
                             сеть сама решает, на кого смотреть (лекция 13);
  attention: + ручные признаки — то же плюс ручные признаки расстановки.

Каждая сеть обучается с 3 сидами, ранняя остановка по 15% матчей обучения; итоговый прогноз — среднее сидов.
Для attention по сырой расстановке отдельно считается вариант с температурой логитов, подобранной
на тех же валидационных матчах. В конце — десять парных сравнений из отчёта с поправкой Холма, а если загружен
дополнительный тест (ЧМ-2018, женские ЧМ-2019 и Евро-2022, выборки extra_*), те же сравнения на нём отдельно
и на объединении с основным тестом.

    python src/nets.py
"""
import copy
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.metrics import log_loss  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder, StandardScaler  # noqa: E402
from torch import nn  # noqa: E402

from baseline import CATEGORICAL, DATA, FLAGS, FRAME, GEO, logreg_full, metrics  # noqa: E402
from features import GOAL_CENTER, GOAL_X, POST_HIGH, POST_LOW, in_triangle  # noqa: E402
from plots import FIG, INK2, SEQ, draw_half_pitch  # noqa: E402
from trees import CatBoost, holm, paired_bootstrap, split_by_match  # noqa: E402

MAX_PLAYERS = 22
SEEDS = [0, 1, 2]
torch.set_num_threads(8)


# ---------- данные ----------

def tabular(numeric):
    return ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL),
    ])


def player_tokens(loc, frame):
    """Игроки в момент удара -> (MAX_PLAYERS, 8) и маска реальных строк.

    Признаки игрока: смещение от бьющего, положение относительно центра ворот, расстояние до бьющего,
    партнёр/соперник, вратарь, стоит ли в треугольнике «мяч — штанги».
    """
    tokens = np.zeros((MAX_PLAYERS, 8), dtype=np.float32)
    mask = np.zeros(MAX_PLAYERS, dtype=bool)
    for i, p in enumerate((frame or [])[:MAX_PLAYERS]):
        px, py = p["location"][:2]
        tokens[i] = [
            (px - loc[0]) / 10, (py - loc[1]) / 10,
            (px - GOAL_CENTER[0]) / 20, (py - GOAL_CENTER[1]) / 20,
            np.hypot(px - loc[0], py - loc[1]) / 10,
            float(p["teammate"]), float(p["position"]["name"] == "Goalkeeper"),
            float(in_triangle((px, py), loc, (GOAL_X, POST_LOW), (GOAL_X, POST_HIGH))),
        ]
        mask[i] = True
    return tokens, mask


def load_frames(df):
    """id удара -> расстановка из data/raw_shots/."""
    frames = {}
    for mid in df["match_id"].unique():
        for s in json.loads((DATA / "raw_shots" / f"{mid}.json").read_text()):
            frames[s["id"]] = (s["location"][:2], s["shot"].get("freeze_frame"))
    toks, masks = zip(*(player_tokens(*frames[i]) for i in df["id"]))
    return np.stack(toks), np.stack(masks)


# ---------- модели ----------

class MLPNet(nn.Module):
    def __init__(self, n_in, hidden=(64, 32), dropout=0.2):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        self.body = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, x, players=None, mask=None):
        return self.body(x).squeeze(-1)


class AttentionNet(nn.Module):
    """Игроки -> слой self-attention (Transformer encoder) -> attention-пулинг с запросом от удара -> голова.

    В набор игроков всегда добавлен обучаемый «пустой» токен: пулингу есть куда смотреть,
    даже если расстановки нет.
    """

    def __init__(self, n_shot, d=32, heads=4, dropout=0.1):
        super().__init__()
        self.shot = nn.Sequential(nn.Linear(n_shot, d), nn.ReLU(), nn.Linear(d, d))
        self.player = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.encoder = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                                  batch_first=True, norm_first=True)
        self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x, players, mask, return_attention=False):
        q = self.shot(x)                                                    # (B, d)
        p = self.player(players)                                            # (B, P, d)
        p = torch.cat([self.null.expand(len(p), -1, -1), p], 1)
        pad = torch.cat([torch.zeros(len(p), 1, dtype=torch.bool), ~mask], 1)
        p = self.encoder(p, src_key_padding_mask=pad)
        pooled, attn = self.pool(q.unsqueeze(1), p, p, key_padding_mask=pad, need_weights=True)
        logit = self.head(torch.cat([q, pooled.squeeze(1)], -1)).squeeze(-1)
        return (logit, attn.squeeze(1)) if return_attention else logit


# ---------- обучение ----------

def to_tensors(X, players, mask, idx):
    return (torch.tensor(X[idx], dtype=torch.float32),
            torch.tensor(players[idx]), torch.tensor(mask[idx]))


def train_net(make_net, X, players, mask, y, groups, seed, max_epochs=200, patience=15, batch=512, lr=1e-3):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr_df, va_df = split_by_match(pd.DataFrame({"match_id": groups}))
    tr, va = tr_df.index.to_numpy(), va_df.index.to_numpy()
    net = make_net(X.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    Xv, Pv, Mv = to_tensors(X, players, mask, va)
    best, best_state, best_epoch, bad = np.inf, None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        order = rng.permutation(tr)
        for i in range(0, len(order), batch):
            b = order[i:i + batch]
            xb, pb, mb = to_tensors(X, players, mask, b)
            opt.zero_grad()
            loss = loss_fn(net(xb, pb, mb), torch.tensor(y[b], dtype=torch.float32))
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = log_loss(y[va], torch.sigmoid(net(Xv, Pv, Mv)).numpy(), labels=[0, 1])
        if val < best - 1e-5:
            best, best_state, best_epoch, bad = val, copy.deepcopy(net.state_dict()), epoch + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best_epoch


def logits(net, X, players, mask):
    with torch.no_grad():
        return net(torch.tensor(X, dtype=torch.float32), torch.tensor(players), torch.tensor(mask)).numpy()


def predict(net, X, players, mask, temperature=1.0):
    return expit(logits(net, X, players, mask) / temperature)


def fit_temperature(net, X, players, mask, y, groups):
    """Температура логитов по log loss на тех же валидационных матчах, что и ранняя остановка в train_net."""
    va = split_by_match(pd.DataFrame({"match_id": groups}))[1].index.to_numpy()
    z = logits(net, X[va], players[va], mask[va])
    return minimize_scalar(lambda t: log_loss(y[va], expit(z / t), labels=[0, 1]),
                           bounds=(0.25, 4), method="bounded").x


# ---------- карта внимания ----------

DIVERGING = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#257de0", "#efefef", "#ec4647", "#a32b2c"])


def net_outputs(net, X, players, mask):
    with torch.no_grad():
        logit, attn = net(torch.tensor(X, dtype=torch.float32), torch.tensor(players), torch.tensor(mask),
                          return_attention=True)
    return torch.sigmoid(logit).numpy(), attn.numpy()


def occlusion(net, x, players, mask):
    """На сколько изменится xG, если убрать игрока из расстановки (по одному)."""
    base, _ = net_outputs(net, x[None], players[None], mask[None])
    real = np.where(mask)[0]
    masks = np.repeat(mask[None], len(real), 0)
    masks[np.arange(len(real)), real] = False
    p, _ = net_outputs(net, np.repeat(x[None], len(real), 0), np.repeat(players[None], len(real), 0), masks)
    return p - base[0]


def attention_figure(net, prep, df, players, mask, path):
    """Два удара из теста со средним xG: слева вес внимания пулинга к игроку, справа изменение xG без игрока.

    Выбраны удары, где удаление одного игрока сильнее всего повышает и сильнее всего понижает xG.
    """
    X = prep.transform(df).astype(np.float32)
    p, attn = net_outputs(net, X, players, mask)
    candidates = np.where(mask.any(1) & (p > 0.1) & (p < 0.6))[0]
    occl = {i: occlusion(net, X[i], players[i], mask[i]) for i in candidates}
    picks = [max(candidates, key=lambda i: occl[i].max()), min(candidates, key=lambda i: occl[i].min())]
    w_max = max(attn[i, 1:][mask[i]].max() for i in picks)
    d_max = max(np.abs(occl[i]).max() for i in picks)

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.4), layout="constrained")
    for r, i in enumerate(picks):
        row = df.iloc[i]
        tok = players[i][mask[i]]
        px, py = row["x"] + tok[:, 0] * 10, row["y"] + tok[:, 1] * 10
        team, gk = tok[:, 5] == 1, tok[:, 6] == 1
        for c, (values, cmap, vmin, vmax) in enumerate([
            (attn[i, 1:][mask[i]], SEQ, 0, w_max),
            (occl[i], DIVERGING, -d_max, d_max),
        ]):
            ax = axes[r, c]
            draw_half_pitch(ax)
            ax.set_ylim(84, 121.5)
            ax.fill([row["y"], POST_LOW, POST_HIGH], [row["x"], GOAL_X, GOAL_X], color="#efefef", zorder=0)
            kw = dict(cmap=cmap, vmin=vmin, vmax=vmax, s=90, edgecolors="white", linewidths=1.5, zorder=4)
            sc = ax.scatter(py[~team], px[~team], c=values[~team], marker="o", label="соперники", **kw)
            ax.scatter(py[team], px[team], c=values[team], marker="s", label="партнёры", **kw)
            ax.scatter(py[gk & ~team], px[gk & ~team], s=220, facecolors="none", edgecolors=INK2, lw=1.2, zorder=5)
            ax.scatter([row["y"]], [row["x"]], marker="*", s=220, color="#f47230", edgecolors="white", zorder=6,
                       label="бьющий")
            if r == 1:
                cb = fig.colorbar(sc, ax=axes[:, c], orientation="horizontal", fraction=0.04)
                cb.set_label(["вес внимания к игроку", "изменение xG, если убрать игрока"][c], color=INK2)
                cb.outline.set_visible(False)
                cb.locator = matplotlib.ticker.MaxNLocator(5)
                if c == 1:
                    cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.2f}")
                cb.update_ticks()
        outcome = "гол" if row["is_goal"] else "не гол"
        axes[r, 0].set_title(f"xG сети {p[i]:.2f} · {row['competition']} · {outcome}", loc="left", fontsize=9)
        axes[r, 1].set_title(f"пустой токен: {attn[i, 0]:.2f} внимания", loc="left", fontsize=9)
    axes[0, 0].legend(loc="lower left", fontsize=8)
    fig.savefig(path)
    plt.close(fig)
    return [(df.iloc[i]["competition"], float(p[i]), float(attn[i, 0]),
             float(attn[i, 1:][mask[i]].max()), float(occl[i].min()), float(occl[i].max())) for i in picks]


CALIBRATED = "attention: сырая расстановка"
COMPARISONS = [("CatBoost", "логрег: все признаки"), ("CatBoost", "StatsBomb xG"), ("MLP", "CatBoost"),
               ("attention: сырая расстановка", "CatBoost"), ("attention: + ручные признаки", "CatBoost")]


def compare(df, preds, tests):
    """COMPARISONS на каждом наборе выборок из tests: разница log loss, 95% бутстрэп по матчам, p и p Холма."""
    rows = []
    for test, splits in tests.items():
        m = df["split"].isin(splits).to_numpy()
        for a, b in COMPARISONS:
            lo, mid, hi, p = paired_bootstrap(df["is_goal"].to_numpy()[m], preds[a][m], preds[b][m],
                                              df["match_id"].to_numpy()[m], return_p=True)
            rows.append({"тест": test, "сравнение": f"{a} − {b}", "разница": mid, "2.5%": lo, "97.5%": hi, "p": p})
    rows = pd.DataFrame(rows)
    rows["p Холма"] = holm(rows["p"])
    return rows


def main():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    players, mask = load_frames(df)
    is_train = (df["split"] == "train").to_numpy()
    train = df[is_train]
    y_tr, groups = train["is_goal"].to_numpy(), train["match_id"].to_numpy()

    variants = {
        "MLP": (GEO + FLAGS + FRAME, lambda n: MLPNet(n)),
        "attention: сырая расстановка": (GEO + FLAGS, lambda n: AttentionNet(n)),
        "attention: + ручные признаки": (GEO + FLAGS + FRAME, lambda n: AttentionNet(n)),
    }
    preds, per_seed, nets = {}, [], {}
    calibrated, temperatures = [], []
    for name, (numeric, make) in variants.items():
        prep = tabular(numeric).fit(train)
        X = prep.transform(df).astype(np.float32)
        runs = []
        for seed in SEEDS:
            net, epochs = train_net(make, X[is_train], players[is_train], mask[is_train], y_tr, groups, seed)
            runs.append(predict(net, X, players, mask))
            if name == CALIBRATED:
                t = fit_temperature(net, X[is_train], players[is_train], mask[is_train], y_tr, groups)
                temperatures.append(t)
                calibrated.append(predict(net, X, players, mask, t))
            for split in ["test_men", "test_women"]:
                m = (df["split"] == split).to_numpy()
                per_seed.append({"модель": name, "сид": seed, "эпох": epochs, "тест": split,
                                 "log loss": log_loss(df["is_goal"][m], runs[-1][m])})
            print(f"{name}, сид {seed}: эпох до лучшей валидации {epochs}", flush=True)
        preds[name] = np.mean(runs, axis=0)
        nets[name] = (net, prep)
    preds[CALIBRATED + " + температура"] = np.mean(calibrated, axis=0)
    print("Температура по валидации:", ", ".join(f"{t:.3f}" for t in temperatures), flush=True)

    cb = CatBoost().fit(train, y_tr)
    preds["CatBoost"] = cb.predict_proba(df)[:, 1]
    preds["логрег: все признаки"] = logreg_full().fit(train, y_tr).predict_proba(df)[:, 1]
    preds["StatsBomb xG"] = df["statsbomb_xg"].to_numpy()

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    print("\nРазброс по сидам (log loss):")
    print(pd.DataFrame(per_seed).groupby(["тест", "модель"])["log loss"].agg(["mean", "std", "min", "max"]))

    for split in ["test_men", "test_women"]:
        m = (df["split"] == split).to_numpy()
        y = df["is_goal"].to_numpy()[m]
        print(f"\n-- {split} (сети — среднее 3 сидов)")
        print(pd.DataFrame({k: metrics(y, v[m]) for k, v in preds.items()}).T)
        print("Разница log loss модель минус CatBoost, 95% бутстрэп по матчам:")
        for name in variants:
            lo, mid, hi = paired_bootstrap(y, preds[name][m], preds["CatBoost"][m], df["match_id"].to_numpy()[m])
            print(f"  {name:30s} {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")
        lo, mid, hi = paired_bootstrap(y, preds[CALIBRATED + " + температура"][m], preds[CALIBRATED][m],
                                       df["match_id"].to_numpy()[m])
        print(f"Температура минус без неё ({CALIBRATED}): {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")

    print("\nДесять парных сравнений из отчёта с поправкой Холма:")
    print(compare(df, preds, {"test_men": ["test_men"], "test_women": ["test_women"]}).to_string(index=False))
    if df["split"].str.startswith("extra").any():
        print("\nДополнительный тест (турниры до 2021 года), те же сравнения, Холм отдельно:")
        for name in ["extra_men", "extra_women"]:
            m = (df["split"] == name).to_numpy()
            y = df["is_goal"].to_numpy()[m]
            print(f"-- {name}: матчей {df['match_id'][m].nunique()}, ударов {m.sum()}, голов {y.sum()}")
            print(pd.DataFrame({k: metrics(y, preds[k][m]) for k in ["логрег: все признаки", "CatBoost", CALIBRATED,
                                                                         "StatsBomb xG"]}).T)
        print(compare(df, preds, {"extra_men": ["extra_men"], "extra_women": ["extra_women"]}).to_string(index=False))
        print("\nОсновной и дополнительный тест вместе:")
        print(compare(df, preds, {"все мужские": ["test_men", "extra_men"],
                                  "все женские": ["test_women", "extra_women"]}).to_string(index=False))

    net, prep = nets["attention: сырая расстановка"]
    test = df["split"].str.startswith("test").to_numpy()
    info = attention_figure(net, prep, df[test].reset_index(drop=True), players[test], mask[test],
                            FIG / "attention.png")
    print("\nКарта внимания (последний сид, сырая расстановка):")
    for r in info:
        print(f"  {r[0]}: xG {r[1]:.2f}, внимание к пустому токену {r[2]:.2f}, макс. к игроку {r[3]:.2f}, "
              f"изменение xG без игрока от {r[4]:+.3f} до {r[5]:+.3f}")


if __name__ == "__main__":
    main()
