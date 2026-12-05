"""Калибровка моделей и графики данных -> figures/.

    python src/plots.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from baseline import DATA, logreg_full, logreg_geo  # noqa: E402
from trees import CatBoost  # noqa: E402

FIG = DATA.parent / "figures"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # категориальные слоты 1–4, фиксированный порядок
SEQ = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 150, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "legend.frameon": False, "legend.labelcolor": INK2,
})


def draw_half_pitch(ax):
    """Половина поля StatsBomb (120x80), ворота справа; ось x вертикально, как на карте ударов."""
    kw = dict(color=AXIS, lw=1, zorder=3)
    ax.plot([0, 80, 80, 0, 0], [60, 60, 120, 120, 60], **kw)          # граница половины
    ax.plot([18, 18, 62, 62], [120, 102, 102, 120], **kw)             # штрафная
    ax.plot([30, 30, 50, 50], [120, 114, 114, 120], **kw)             # вратарская
    ax.plot([36, 44], [120.6, 120.6], color=INK, lw=2.5, zorder=3)    # ворота
    ax.scatter([40], [108], s=4, color=AXIS, zorder=3)                # точка пенальти
    ax.set_xlim(0, 80)
    ax.set_ylim(60, 121.5)
    ax.set_aspect("equal")
    ax.axis("off")


def zone_map(train):
    bins_y, bins_x = np.arange(0, 81, 4), np.arange(60, 121, 4)
    shots, _, _ = np.histogram2d(train["y"], train["x"], bins=[bins_y, bins_x])
    goals, _, _ = np.histogram2d(train["y"], train["x"], bins=[bins_y, bins_x], weights=train["is_goal"])
    rate = np.where(shots >= 30, goals / np.maximum(shots, 1), np.nan)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.9), layout="constrained")
    for ax, data, title, label, fmt in [
        (axes[0], np.where(shots > 0, shots, np.nan), "Число ударов (лиги 2015/16, без пенальти)", "ударов в зоне 4×4 ярда", None),
        (axes[1], rate, "Доля голов", "доля голов (зоны с ≥30 ударами)", "pct"),
    ]:
        draw_half_pitch(ax)
        m = ax.pcolormesh(bins_y, bins_x, data.T, cmap=SEQ, shading="flat", zorder=1,
                          edgecolors="white", linewidth=0.5)
        cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02)
        cb.set_label(label, color=INK2)
        cb.outline.set_visible(False)
        if fmt == "pct":
            cb.ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(title, loc="left")
    fig.savefig(FIG / "shot_map.png")
    plt.close(fig)


def binned_rate(values, y, edges):
    idx = np.digitize(values, edges) - 1
    rows = []
    for i in range(len(edges) - 1):
        mask = idx == i
        n = mask.sum()
        if n >= 30:
            p = y[mask].mean()
            rows.append((values[mask].mean(), p, np.sqrt(p * (1 - p) / n)))
    return np.array(rows)


def distance_angle(train):
    model = logreg_geo().fit(train, train["is_goal"])
    y = train["is_goal"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, col, edges, xlabel in [
        (axes[0], "distance", np.arange(0, 42, 2), "расстояние до центра ворот, ярды"),
        (axes[1], "angle", np.linspace(0, 1.6, 17), "угол обзора ворот, радианы"),
    ]:
        r = binned_rate(train[col].to_numpy(), y, edges)
        ax.errorbar(r[:, 0], r[:, 1], yerr=1.96 * r[:, 2], fmt="o", ms=4, color=SERIES[0],
                    ecolor=SERIES[0], elinewidth=1, capsize=0, label="факт по корзинам, 95% ДИ", zorder=3)
        # кривая логрега: среднее предсказание модели в той же корзине
        p = model.predict_proba(train)[:, 1]
        idx = np.digitize(train[col], edges) - 1
        mean_p = [(train[col][idx == i].mean(), p[idx == i].mean())
                  for i in range(len(edges) - 1) if (idx == i).sum() >= 30]
        mp = np.array(mean_p)
        ax.plot(mp[:, 0], mp[:, 1], color=SERIES[1], lw=2, label="логрег: расстояние + угол", zorder=2)
        ax.set_xlabel(xlabel)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].set_ylabel("доля голов")
    axes[0].set_title("Доля голов падает с расстоянием", loc="left")
    axes[1].set_title("и растёт с углом обзора", loc="left")
    axes[1].legend(loc="upper left")
    fig.savefig(FIG / "distance_angle.png")
    plt.close(fig)


def calibration_table(y, p, n_bins=10):
    """Квантильные корзины: среднее предсказание, доля голов, стандартная ошибка."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    out = []
    for i in range(len(edges) - 1):
        m = idx == i
        obs = y[m].mean()
        out.append((p[m].mean(), obs, np.sqrt(max(obs * (1 - obs), 1e-4) / m.sum()), m.sum()))
    return np.array(out)


def ece(y, p, n_bins=10):
    t = calibration_table(y, p, n_bins)
    return float(np.sum(t[:, 3] * np.abs(t[:, 0] - t[:, 1])) / t[:, 3].sum())


def calibration(df, train):
    models = {
        "логрег: расстояние + угол": logreg_geo().fit(train, train["is_goal"]),
        "логрег: все признаки": logreg_full().fit(train, train["is_goal"]),
        "CatBoost": CatBoost().fit(train, train["is_goal"]),
    }
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4), sharey=True)
    rows = []
    for ax, (split, title) in zip(axes, [("test_men", "Мужские турниры 2021–2024"),
                                         ("test_women", "Женские турниры 2023–2025")]):
        test = df[df["split"] == split]
        y = test["is_goal"].to_numpy()
        preds = {name: m.predict_proba(test)[:, 1] for name, m in models.items()}
        preds["xG StatsBomb"] = test["statsbomb_xg"].to_numpy()
        ax.plot([0.005, 1], [0.005, 1], color=AXIS, lw=1, ls="--", zorder=1)
        for color, (name, p) in zip(SERIES, preds.items()):
            t = calibration_table(y, p)
            ax.errorbar(t[:, 0], t[:, 1], yerr=1.96 * t[:, 2], color=color, lw=2, marker="o", ms=4,
                        elinewidth=0.8, capsize=0, label=name, zorder=2, alpha=0.95)
            rows.append({"тест": split, "модель": name, "ECE": ece(y, p),
                         "голы": int(y.sum()), "сумма xG": float(p.sum())})
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(0.008, 1)
        ax.set_ylim(0.004, 1)
        ticks = [0.01, 0.03, 0.1, 0.3, 1]
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
            axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0%}" if v < 1 else "100%"))
            axis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlabel("предсказанный xG (среднее в корзине)")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("фактическая доля голов")
    axes[1].legend(loc="upper left")
    fig.suptitle("Калибровка: 10 квантильных корзин, 95% ДИ, обе оси логарифмические",
                 x=0.02, ha="left", color=INK, fontsize=11)
    fig.savefig(FIG / "calibration.png")
    plt.close(fig)
    return pd.DataFrame(rows), models["CatBoost"]


def by_competition(df, cb):
    rows = []
    for comp, g in df[df["split"].str.startswith("test")].groupby("competition"):
        rows.append({"соревнование": comp, "удары": len(g), "голы": int(g["is_goal"].sum()),
                     "xG CatBoost": cb.predict_proba(g)[:, 1].sum(), "xG StatsBomb": g["statsbomb_xg"].sum()})
    return pd.DataFrame(rows).set_index("соревнование")


def main():
    FIG.mkdir(exist_ok=True)
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    train = df[df["split"] == "train"]
    pd.set_option("display.float_format", "{:.3f}".format)
    pd.set_option("display.width", 140)

    zone_map(train)
    distance_angle(train)
    table, cb = calibration(df, train)
    print("Калибровка на турнирах (ECE по 10 квантильным корзинам):")
    print(table.to_string(index=False))
    print("\nГолы и сумма xG по турнирам (без пенальти):")
    print(by_competition(df, cb).round(1))
    print(f"\nГрафики: {', '.join(sorted(p.name for p in FIG.glob('*.png')))}")


if __name__ == "__main__":
    main()
