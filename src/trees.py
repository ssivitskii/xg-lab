"""Деревья и ансамбли для xG: дерево решений, случайный лес, градиентный бустинг sklearn, CatBoost.

Гиперпараметры дерева и леса подбираются leave-one-league-out по log loss только на лигах 2015/16;
бустинги останавливаются по 15% матчей обучения. Турниры в подборе не участвуют.

    python src/trees.py
"""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from baseline import CATEGORICAL, DATA, FLAGS, FRAME, GEO, evaluate, logreg_full

NUMERIC = GEO + FLAGS + FRAME
FEATURES = NUMERIC + CATEGORICAL
SEED = 0


def onehot_then(model):
    """Числовые признаки как есть (NaN деревья sklearn умеют), категории — one-hot."""
    return make_pipeline(
        ColumnTransformer([
            ("num", "passthrough", NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), CATEGORICAL),
        ], verbose_feature_names_out=False),
        model)


def tree(max_depth):
    return lambda: onehot_then(DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=50, random_state=SEED))


def forest(min_samples_leaf):
    return lambda: onehot_then(RandomForestClassifier(
        n_estimators=300, min_samples_leaf=min_samples_leaf, max_features="sqrt", n_jobs=-1, random_state=SEED))


def split_by_match(X, val_size=0.15):
    tr, va = next(GroupShuffleSplit(1, test_size=val_size, random_state=SEED).split(X, groups=X["match_id"]))
    return X.iloc[tr], X.iloc[va]


class HistGB:
    """Градиентный бустинг sklearn с нативными категориями и ранней остановкой по матчам."""

    @staticmethod
    def _make(n_iter, **kw):
        return HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=n_iter, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
            categorical_features="from_dtype", early_stopping=False, random_state=SEED, **kw)

    def fit(self, X, y):
        # ранняя остановка по отложенным матчам: дорастаем по 50 деревьев, пока log loss падает
        tr, va = split_by_match(X)
        probe, best, best_it = self._make(50, warm_start=True), np.inf, 0
        for it in range(50, 2001, 50):
            probe.set_params(max_iter=it).fit(self._prep(tr), tr["is_goal"])
            loss = log_loss(va["is_goal"], probe.predict_proba(self._prep(va))[:, 1])
            if loss < best:
                best, best_it = loss, it
            elif it - best_it >= 200:
                break
        self.n_iter_ = best_it
        self.model = self._make(best_it).fit(self._prep(X), y)
        return self

    @staticmethod
    def _prep(X):
        out = X[FEATURES].copy()
        for c in CATEGORICAL:
            out[c] = out[c].astype("category")
        return out

    def predict_proba(self, X):
        return self.model.predict_proba(self._prep(X))


class CatBoost:
    """CatBoost с категориальными признаками как есть; число деревьев — по ранней остановке."""

    def __init__(self, features=FEATURES):
        self.features = list(features)

    def fit(self, X, y):
        tr, va = split_by_match(X)
        params = dict(learning_rate=0.03, depth=6, l2_leaf_reg=3, loss_function="Logloss",
                      cat_features=CATEGORICAL, random_seed=SEED, verbose=False, thread_count=-1,
                      allow_writing_files=False)
        probe = CatBoostClassifier(iterations=3000, od_type="Iter", od_wait=200, **params)
        f = self.features
        probe.fit(tr[f], tr["is_goal"], eval_set=(va[f], va["is_goal"]), use_best_model=True)
        self.n_iter_ = probe.get_best_iteration() + 1
        self.model = CatBoostClassifier(iterations=self.n_iter_, **params).fit(X[f], y)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.features])


def lolo_logloss(train, make):
    losses = []
    for league in train["competition"].unique():
        tr, te = train[train["competition"] != league], train[train["competition"] == league]
        losses.append(log_loss(te["is_goal"], make().fit(tr, tr["is_goal"]).predict_proba(te)[:, 1]))
    return float(np.mean(losses))


def paired_bootstrap(y, p_a, p_b, groups, n_boot=2000, return_p=False):
    """Разница среднего log loss (a - b): точечная оценка и 95% интервал, матчи ресэмплируются целиком.

    return_p=True добавляет двустороннее бутстрэп p-значение: удвоенная доля повторов по другую сторону нуля.
    """
    eps = 1e-6
    p_a, p_b = np.clip(p_a, eps, 1 - eps), np.clip(p_b, eps, 1 - eps)
    diff = -(y * np.log(p_a) + (1 - y) * np.log(1 - p_a)) + (y * np.log(p_b) + (1 - y) * np.log(1 - p_b))
    per_match = pd.DataFrame({"g": groups, "d": diff}).groupby("g")["d"].agg(["sum", "size"])
    s, n = per_match["sum"].to_numpy(), per_match["size"].to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    lo, mid, hi = np.percentile(boot, 2.5), s.sum() / n.sum(), np.percentile(boot, 97.5)
    if not return_p:
        return lo, mid, hi
    p = 2 * min((boot <= 0).mean(), (boot >= 0).mean())
    return lo, mid, hi, min(1.0, max(p, 1 / n_boot))


def holm(p):
    """Поправка Холма на множественные сравнения: скорректированные p-значения в исходном порядке."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def main():
    df = pd.read_csv(DATA / "shots.csv")
    df = df[df["shot_type"] != "Penalty"].reset_index(drop=True)
    train = df[df["split"] == "train"]
    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.width", 140)

    print("== Подбор по leave-one-league-out (log loss), только лиги 2015/16 ==")
    tree_scores = {d: lolo_logloss(train, tree(d)) for d in [3, 4, 5, 6, 8, 10]}
    forest_scores = {m: lolo_logloss(train, forest(m)) for m in [5, 20, 50, 100]}
    print("дерево, max_depth:", {k: round(v, 4) for k, v in tree_scores.items()})
    print("лес, min_samples_leaf:", {k: round(v, 4) for k, v in forest_scores.items()})
    best_depth = min(tree_scores, key=tree_scores.get)
    best_leaf = min(forest_scores, key=forest_scores.get)

    models = {
        "логрег: все признаки": logreg_full,
        f"дерево (глубина {best_depth})": tree(best_depth),
        f"случайный лес (лист ≥{best_leaf})": forest(best_leaf),
        "HistGradientBoosting": HistGB,
        "CatBoost": CatBoost,
    }

    print("\n== Leave-one-league-out ==")
    for league in sorted(train["competition"].unique()):
        print(f"\n-- тест: {league}")
        print(evaluate(train[train["competition"] != league], train[train["competition"] == league], models))

    print("\n== Обучение на 4 лигах 2015/16 -> турниры ==")
    for split in ["test_men", "test_women"]:
        print(f"\n-- {split}")
        print(evaluate(train, df[df["split"] == split], models))

    # парное сравнение на турнирах: бутстрэп по матчам разницы log loss
    cb = CatBoost().fit(train, train["is_goal"])
    lr = logreg_full().fit(train, train["is_goal"])
    print(f"\nCatBoost: деревьев по ранней остановке {cb.n_iter_}")
    print("\nРазница log loss CatBoost минус X на турнирах, 95% бутстрэп-интервал по матчам (<0 — CatBoost лучше):")
    for split in ["test_men", "test_women"]:
        test = df[df["split"] == split]
        p_cb = cb.predict_proba(test)[:, 1]
        for name, p_other in [("логрег", lr.predict_proba(test)[:, 1]), ("StatsBomb", test["statsbomb_xg"].to_numpy())]:
            lo, mid, hi = paired_bootstrap(test["is_goal"].to_numpy(), p_cb, p_other, test["match_id"].to_numpy())
            print(f"  {split:10s} vs {name:9s}: {mid:+.4f} [{lo:+.4f}; {hi:+.4f}]")

    test_men = df[df["split"] == "test_men"]
    perm = permutation_importance(cb, test_men[FEATURES], test_men["is_goal"],
                                  scoring=lambda m, X, y: -log_loss(y, m.predict_proba(X)[:, 1]),
                                  n_repeats=5, random_state=SEED)
    imp = pd.DataFrame({"рост log loss": perm.importances_mean, "std": perm.importances_std}, index=FEATURES)
    print("\nPermutation importance CatBoost на мужских турнирах (рост log loss при перемешивании):")
    print(imp.sort_values("рост log loss", ascending=False).head(12))

    rf = forest(best_leaf)().fit(train, train["is_goal"])
    names = rf[0].get_feature_names_out()
    mdi = pd.Series(rf[-1].feature_importances_, index=names).sort_values(ascending=False)
    print("\nMDI случайного леса (топ-12):")
    print(mdi.head(12).round(4).to_string())

    small = onehot_then(DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=SEED))
    small.fit(train, train["is_goal"])
    print("\nДерево глубины 3 (в листьях — число ударов [не гол, гол]):")
    print(export_text(small[-1], feature_names=list(small[0].get_feature_names_out()),
                      show_weights=True, decimals=2))


if __name__ == "__main__":
    main()
