
"""ML algorithm advisor: profiles the dataset, infers the task, recommends algorithms with reasons,
and (optionally) benchmarks a few candidates with cross-validation on a sample.

Safety: only a fixed list of scikit-learn models with fixed hyper-parameters is ever used.
Nothing is trained on user-supplied code, and the dataset itself is never modified.
"""

import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans

from services.profiler import column_kind
from utils.errors import ToolInputError
from utils.validators import require_columns


MAX_CATEGORIES = 30
ID_UNIQUE_RATIO = 0.95
BENCH_MAX_ROWS = 5000

STRONG_HINTS = (
    "target", "label", "churn", "outcome", "status", "default",
    "fraud", "survived", "species", "diagnosis", "revenue",
    "sales", "profit", "income", "salary", "price"
)

WEAK_HINTS = ("class", "score", "rating", "grade")
INPUT_HINTS = ("unit", "quantity", "qty", "discount")


# -------------------------------------------------------------------------
# Helpers
# -------------------------------------------------------------------------

def _is_id_like(s: pd.Series, name: str) -> bool:
    n = s.notna().sum()

    if n == 0:
        return False

    ratio = s.nunique(dropna=True) / n

    if name.lower().endswith("id") or name.lower() in ("id", "index"):
        return ratio > 0.5

    if column_kind(s) == "numeric":
        return ratio > ID_UNIQUE_RATIO and bool(
            (s.dropna() % 1 == 0).all()
        )

    return column_kind(s) == "categorical" and ratio > ID_UNIQUE_RATIO


def infer_task(df: pd.DataFrame, target: str) -> tuple[str, str]:
    s = df[target].dropna()

    if s.empty:
        raise ToolInputError(f"Target column '{target}' has no values.")

    nun = s.nunique()

    if column_kind(s) == "numeric":
        integer_like = bool((s % 1 == 0).all())

        if nun <= 10 and integer_like or (
            nun <= 20 and integer_like and nun / len(s) < 0.05
        ):
            return (
                "classification",
                f"'{target}' is numeric but has only {nun} distinct whole-number values, so it is treated as classes."
            )

        return (
            "regression",
            f"'{target}' is numeric with {nun} distinct values (a continuous quantity)."
        )

    if nun > 50:
        raise ToolInputError(
            f"'{target}' has {nun} distinct text values - too many for classification (looks like free text or an ID)."
        )

    if nun < 2:
        raise ToolInputError(
            f"'{target}' has only one distinct value; nothing to predict."
        )

    return "classification", f"'{target}' is categorical with {nun} classes."


def target_candidates(df: pd.DataFrame) -> list[dict]:
    scored = []

    for i, c in enumerate(df.columns):
        s = df[c]

        if column_kind(s) == "datetime" or _is_id_like(s, c) or s.nunique() < 2:
            continue

        name = c.lower()
        strong = [k for k, h in enumerate(STRONG_HINTS) if h in name]

        score = (
            (3 + (len(STRONG_HINTS) - strong[0]) / 100 if strong else 0)
            + (1 if any(h in name for h in WEAK_HINTS) else 0)
            + (1 if i == len(df.columns) - 1 else 0)
            - (2 if any(h in name for h in INPUT_HINTS) else 0)
        )

        try:
            task, _ = infer_task(df, c)
        except ToolInputError:
            continue

        scored.append({
            "column": c,
            "suggested_task": task,
            "score": score,
            "name_hint": score >= 3
        })

    scored.sort(key=lambda d: -d["score"])

    return [
        {k: v for k, v in d.items() if k != "score"}
        for d in scored[:6]
    ]


# -------------------------------------------------------------------------
# Feature preparation
# -------------------------------------------------------------------------

def prepare_features(df: pd.DataFrame, target: str):

    X, y = df.drop(columns=[target]), df[target]

    # FIX: Convert Boolean feature columns into numeric values.
    # True = 1.0, False = 0.0, Missing = NaN.
    # This prevents SimpleImputer from failing on Boolean dtype.
    X = X.copy()

    for c in X.columns:
        if pd.api.types.is_bool_dtype(X[c]):
            X[c] = X[c].map({
                True: 1.0,
                False: 0.0
            })

    keep = y.notna()
    X, y = X[keep], y[keep]

    dropped, num, cat = [], [], []

    for c in X.columns:
        s, kind = X[c], column_kind(X[c])

        if s.isna().all():
            dropped.append({
                "column": c,
                "reason": "all values missing"
            })

        elif s.nunique(dropna=True) < 2:
            dropped.append({
                "column": c,
                "reason": "constant column"
            })

        elif kind == "datetime":
            dropped.append({
                "column": c,
                "reason": "date column (use it for forecasting, or derive year/month features)"
            })

        elif _is_id_like(s, c):
            dropped.append({
                "column": c,
                "reason": "looks like an ID (almost every value is unique)"
            })

        elif kind == "categorical" and s.nunique() > MAX_CATEGORIES:
            dropped.append({
                "column": c,
                "reason": f"too many categories ({s.nunique()}) for one-hot encoding"
            })

        else:
            (num if kind == "numeric" else cat).append(c)

    return X[num + cat], y, num, cat, dropped


# -------------------------------------------------------------------------
# Recommendations
# -------------------------------------------------------------------------

def _rec(name, sklearn_class, why, strengths, watch_out):
    return {
        "algorithm": name,
        "sklearn_class": sklearn_class,
        "why": why,
        "strengths": strengths,
        "watch_out": watch_out
    }


def _recommend(task: str, t: dict) -> list[dict]:

    n, f = t["rows_used"], t["n_features"]
    recs = []

    if task == "classification":

        recs.append(_rec(
            "Logistic Regression",
            "sklearn.linear_model.LogisticRegression",
            "Fast, interpretable baseline that every classification project should start with.",
            "Explains each feature's effect; works well on small data.",
            "Only learns linear boundaries; needs scaled numeric features."
        ))

        recs.append(_rec(
            "Random Forest",
            "sklearn.ensemble.RandomForestClassifier",
            "Handles mixed numeric/categorical data and non-linear patterns with little tuning."
            + (" A strong choice because the dataset is small." if n < 1000 else ""),
            "Robust to outliers; gives feature importance.",
            "Larger and slower than linear models; less interpretable."
        ))

        recs.append(_rec(
            "Gradient Boosting (HistGB)",
            "sklearn.ensemble.HistGradientBoostingClassifier",
            "Usually the most accurate family on tabular data"
            + (" with this many rows." if n >= 1000 else
               " but can overfit small data - verify with cross-validation."),
            "Handles missing values natively; fast on large data.",
            "More hyper-parameters to tune; can overfit small samples."
        ))

        if n <= 5000 and f <= 20:
            recs.append(_rec(
                "K-Nearest Neighbors",
                "sklearn.neighbors.KNeighborsClassifier",
                "Simple, no training step; reasonable for small, low-dimensional data.",
                "Easy to understand.",
                "Slow on big data; needs scaling; hurt by irrelevant features."
            ))

    elif task == "regression":

        recs.append(_rec(
            "Ridge Regression",
            "sklearn.linear_model.Ridge",
            "Regularized linear baseline; stable when features are correlated.",
            "Interpretable, very fast.",
            "Cannot capture non-linear relationships."
        ))

        recs.append(_rec(
            "Random Forest",
            "sklearn.ensemble.RandomForestRegressor",
            "Captures non-linear effects and interactions with minimal preprocessing.",
            "Robust to outliers; feature importance.",
            "Cannot extrapolate beyond the training range."
        ))

        recs.append(_rec(
            "Gradient Boosting (HistGB)",
            "sklearn.ensemble.HistGradientBoostingRegressor",
            "Typically top accuracy for tabular regression"
            + ("." if n >= 1000 else
               "; check for overfitting on small data."),
            "Handles missing values natively.",
            "Needs tuning for best results."
        ))

        if f > 20:
            recs.append(_rec(
                "Lasso Regression",
                "sklearn.linear_model.Lasso",
                f"With {f} features, Lasso can automatically drop weak ones.",
                "Built-in feature selection.",
                "Unstable with highly correlated features."
            ))

    elif task == "clustering":

        recs += [
            _rec(
                "K-Means",
                "sklearn.cluster.KMeans",
                "Standard way to find compact groups in numeric data.",
                "Fast and simple.",
                "You must choose k; assumes round, similar-sized clusters."
            ),
            _rec(
                "DBSCAN",
                "sklearn.cluster.DBSCAN",
                "Finds irregular-shaped clusters and flags outliers as noise.",
                "No need to choose k.",
                "Sensitive to its eps parameter; struggles with varying density."
            ),
            _rec(
                "PCA (preprocessing)",
                "sklearn.decomposition.PCA",
                "Reduce many features to 2-3 components to visualize clusters.",
                "Great for plots.",
                "Components are harder to interpret."
            ),
            _rec(
                "Isolation Forest",
                "sklearn.ensemble.IsolationForest",
                "Best choice if the goal is spotting anomalies.",
                "Works without labels.",
                "Needs a guess of the outlier fraction."
            )
        ]

    else:

        recs += [
            _rec(
                "SARIMA / ETS",
                "statsmodels.tsa",
                "Classic models for a single series with trend and seasonality.",
                "Interpretable; good for short series.",
                "Needs regular time spacing; one series at a time."
            ),
            _rec(
                "Prophet",
                "prophet",
                "Handles trend, seasonality and holidays with little tuning.",
                "Robust to missing data.",
                "Extra dependency."
            ),
            _rec(
                "Lag features + Gradient Boosting",
                "sklearn.ensemble.HistGradientBoostingRegressor",
                "Turn the series into a table (previous values, month, day-of-week) and use a regressor.",
                "Can use extra columns (price, promotions).",
                "Needs careful time-ordered validation."
            )
        ]

    return recs


# -------------------------------------------------------------------------
# Benchmark
# -------------------------------------------------------------------------

def _preprocessor(num, cat, scale: bool):

    steps = []

    if num:
        parts = [("imp", SimpleImputer(strategy="median"))]

        if scale:
            parts.append(("sc", StandardScaler()))

        steps.append(("num", Pipeline(parts), num))

    if cat:
        steps.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ))
            ]),
            cat
        ))

    return ColumnTransformer(steps)


def _models(task: str, imbalanced: bool, small_n: bool) -> dict:

    cw = "balanced" if imbalanced else None

    if task == "classification":

        return {
            "Logistic Regression": (
                LogisticRegression(max_iter=1000, class_weight=cw), True
            ),
            "Random Forest": (
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=1,
                    class_weight=cw
                ), False
            ),
            "Gradient Boosting (HistGB)": (
                HistGradientBoostingClassifier(
                    max_iter=100,
                    random_state=42,
                    class_weight=cw
                ), False
            ),
            "K-Nearest Neighbors": (
                KNeighborsClassifier(), True
            )
        }

    return {
        "Ridge Regression": (Ridge(), True),
        "Random Forest": (
            RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=1
            ), False
        ),
        "Gradient Boosting (HistGB)": (
            HistGradientBoostingRegressor(
                max_iter=100,
                random_state=42
            ), False
        )
    }


def _benchmark(task, X, y, num, cat, imbalanced) -> dict:

    if len(X) > BENCH_MAX_ROWS:
        idx = X.sample(BENCH_MAX_ROWS, random_state=42).index
        X, y = X.loc[idx], y.loc[idx]

    if len(X) < 30:
        raise ToolInputError(
            f"Only {len(X)} usable rows - too few for a reliable benchmark (need at least 30)."
        )

    if task == "classification":

        y = y.astype(str)
        min_class = int(y.value_counts().min())

        if min_class < 2:
            raise ToolInputError(
                "At least one class has a single row, so cross-validation is impossible. "
                "Merge or remove rare classes first."
            )

        cv = StratifiedKFold(
            n_splits=min(5, min_class),
            shuffle=True,
            random_state=42
        )

        binary = y.nunique() == 2

        scoring = {
            "accuracy": "accuracy",
            "f1_macro": "f1_macro",
            **({"roc_auc": "roc_auc"} if binary else {})
        }

        primary = "f1_macro"
        base = DummyClassifier(strategy="most_frequent")

    else:

        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        scoring = {
            "r2": "r2",
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error"
        }

        primary = "r2"
        base = DummyRegressor(strategy="mean")

    def evaluate(estimator, scale):

        pipe = Pipeline([
            ("prep", _preprocessor(num, cat, scale)),
            ("model", estimator)
        ])

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            res = cross_validate(
                pipe,
                X,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=1,
                error_score="raise"
            )

        out = {}

        for k in scoring:
            v = float(np.mean(res[f"test_{k}"]))
            out[k] = round(
                abs(v) if k in ("rmse", "mae") else v,
                4
            )

        return out

    results, failures = [], []

    for name, (est, scale) in _models(task, imbalanced, len(X) < 500).items():

        try:
            results.append({
                "algorithm": name,
                **evaluate(est, scale)
            })

        except Exception as exc:
            failures.append({
                "algorithm": name,
                "error": str(exc)[:200]
            })

    if not results:
        raise ToolInputError(
            f"Benchmark failed for every model: {failures}"
        )

    results.sort(key=lambda r: -r[primary])
    baseline = evaluate(base, False)

    return {
        "rows_used": len(X),
        "cv_folds": cv.get_n_splits(),
        "primary_metric": primary,
        "results_ranked": results,
        "baseline_dummy_model": baseline,
        "failures": failures,
        "note": (
            "Quick screening with default settings and cross-validation; scores are NOT tuned and "
            "the best model should still be validated on held-out data."
        )
    }


def _cluster_benchmark(df: pd.DataFrame, num: list[str]) -> dict:

    if len(num) < 2:
        raise ToolInputError(
            "Clustering needs at least two numeric columns."
        )

    data = df[num].dropna()

    if len(data) > BENCH_MAX_ROWS:
        data = data.sample(BENCH_MAX_ROWS, random_state=42)

    if len(data) < 20:
        raise ToolInputError(
            "Too few complete rows for clustering."
        )

    Z = StandardScaler().fit_transform(data)
    scores = []

    for k in range(2, 7):
        labels = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        ).fit_predict(Z)

        scores.append({
            "k": k,
            "silhouette": round(
                float(silhouette_score(Z, labels)), 4
            )
        })

    best = max(scores, key=lambda s: s["silhouette"])

    return {
        "method": "KMeans + silhouette score on standardized numeric columns",
        "rows_used": len(data),
        "columns_used": num,
        "scores": scores,
        "best_k": best["k"],
        "note": (
            "Silhouette above ~0.5 = clear clusters, 0.25-0.5 = weak structure, "
            "below 0.25 = little cluster structure."
        )
    }


# -------------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------------

def advise(
    df: pd.DataFrame,
    target_column=None,
    task: str = "auto",
    run_benchmark: bool = True
) -> dict:

    if target_column:
        require_columns(df, [target_column])

    if task == "auto" and not target_column:
        task = "clustering"
        needs_target = True
    else:
        needs_target = False

    traits: dict = {"total_rows": len(df)}
    warnings_out: list[str] = []
    out: dict = {}

    if task in ("clustering",):

        num = [
            c for c in df.columns
            if column_kind(df[c]) == "numeric"
            and not _is_id_like(df[c], c)
            and df[c].nunique() > 1
        ]

        traits.update(
            rows_used=len(df),
            n_features=len(num),
            n_numeric=len(num),
            n_categorical=0
        )

        out.update(
            task="clustering",
            task_reason=(
                "No target column was given, so unsupervised learning is suggested."
                if needs_target else "Clustering was requested."
            )
        )

        recs = _recommend("clustering", traits)

        if run_benchmark:
            out["benchmark"] = _cluster_benchmark(df, num)

            out["final_recommendation"] = (
                f"K-Means with k={out['benchmark']['best_k']} "
                "(best silhouette on the numeric columns); use PCA to visualize."
            )

        else:
            out["final_recommendation"] = (
                "K-Means (start with k from the elbow/silhouette method), plus PCA for plots."
            )

        if needs_target:
            out["needs_target"] = True
            out["target_candidates"] = target_candidates(df)

            out["message"] = (
                "No target column given. If the user wants to PREDICT something, "
                "ask which column (see target_candidates) and call again with target_column."
            )

        out.update(
            dataset_traits=traits,
            recommendations=recs,
            warnings=warnings_out
        )

        return out

    if not target_column:
        raise ToolInputError(
            "target_column (the column to predict / forecast) is required for this task."
        )

    if task == "forecasting":

        dts = [
            c for c in df.columns
            if column_kind(df[c]) == "datetime"
        ]

        if not dts:
            raise ToolInputError(
                "Forecasting needs a date/time column but none was detected."
            )

        if column_kind(df[target_column]) != "numeric":
            raise ToolInputError(
                "Forecasting needs a numeric target column."
            )

        traits.update(
            rows_used=len(df),
            n_features=df.shape[1] - 1,
            date_columns=dts
        )

        if len(df) < 50:
            warnings_out.append(
                "Fewer than 50 observations - forecasts will be unreliable."
            )

        out.update(
            task="forecasting",
            task_reason=f"Numeric target '{target_column}' with date column(s) {dts}.",
            dataset_traits=traits,
            recommendations=_recommend("forecasting", traits),
            warnings=warnings_out,
            final_recommendation=(
                "Start with SARIMA/ETS for a single series; use lag features + gradient "
                "boosting if you also have extra predictor columns. Validate with a "
                "time-ordered split (never random folds)."
            ),
            note=(
                "No benchmark is run for forecasting; random cross-validation would leak future data."
            )
        )

        return out

    if task == "auto":
        task, reason = infer_task(df, target_column)

    else:
        _, inferred_reason = infer_task(df, target_column)
        reason = f"Task set by user to {task}. ({inferred_reason})"

        if task == "regression" and column_kind(df[target_column]) != "numeric":
            raise ToolInputError(
                "Regression needs a numeric target column."
            )

    X, y, num, cat, dropped = prepare_features(df, target_column)

    if not num + cat:
        raise ToolInputError(
            "No usable feature columns remain after removing IDs, dates and constants."
        )

    traits.update(
        rows_used=len(X),
        n_features=len(num) + len(cat),
        n_numeric=len(num),
        n_categorical=len(cat),
        feature_missing_pct=round(
            float(X.isna().mean().mean() * 100), 2
        ),
        target_missing_rows_removed=len(df) - len(X)
    )

    imbalanced = False

    if task == "classification":

        shares = y.value_counts(normalize=True)

        traits.update(
            n_classes=int(len(shares)),
            class_distribution={
                str(k): round(float(v), 4)
                for k, v in shares.items()
            }
        )

        if shares.min() < 0.2:
            imbalanced = True

            warnings_out.append(
                f"Imbalanced classes (smallest class = {shares.min():.1%}). "
                "Use class_weight='balanced' and judge models by F1 or ROC-AUC, not accuracy."
            )

    else:

        skew = float(y.skew())

        traits.update(
            target_min=float(y.min()),
            target_max=float(y.max()),
            target_skew=round(skew, 3)
        )

        if abs(skew) > 1 and y.min() > 0:
            warnings_out.append(
                f"Target is skewed (skew={skew:.2f}); consider predicting log(target)."
            )

        for c in num:
            if X[c].nunique() > 1 and abs(X[c].corr(y)) > 0.98:
                warnings_out.append(
                    f"'{c}' is almost perfectly correlated with the target - possible data leakage."
                )

    if len(X) < 200:
        warnings_out.append(
            f"Only {len(X)} usable rows: prefer simple models and rely on cross-validation; high risk of overfitting."
        )

    if traits["feature_missing_pct"] > 20:
        warnings_out.append(
            "More than 20% of feature values are missing; imputation quality will matter."
        )

    recs = _recommend(task, traits)

    out.update(
        task=task,
        task_reason=reason,
        target=target_column,
        dataset_traits=traits,
        dropped_columns=dropped,
        warnings=warnings_out
    )

    if run_benchmark:

        bench = _benchmark(
            task, X, y, num, cat, imbalanced
        )

        out["benchmark"] = bench

        order = {
            r["algorithm"]: i
            for i, r in enumerate(bench["results_ranked"])
        }

        score = {
            r["algorithm"]: r
            for r in bench["results_ranked"]
        }

        for r in recs:
            r["cv_scores"] = {
                k: v
                for k, v in score.get(r["algorithm"], {}).items()
                if k != "algorithm"
            } or None

        recs.sort(
            key=lambda r: order.get(r["algorithm"], 99)
        )

        best = bench["results_ranked"][0]
        base = bench["baseline_dummy_model"][bench["primary_metric"]]
        pm = bench["primary_metric"]

        verdict = (
            f"{best['algorithm']} scored best ({pm}={best[pm]}) "
            f"vs a do-nothing baseline of {base}."
        )

        if best[pm] - base < 0.05:
            verdict += (
                " That is barely above baseline - the available columns may not predict this target well."
            )

        out["final_recommendation"] = verdict

    else:

        out["final_recommendation"] = (
            f"Start with {recs[0]['algorithm']} as a baseline, then compare with "
            f"{recs[1]['algorithm']} and {recs[2]['algorithm']} using cross-validation."
        )

    out["recommendations"] = recs

    return out


def auto_advise(df: pd.DataFrame, run_benchmark: bool = True) -> dict:
    """Fully automatic: the user gives NOTHING (no target, no algorithm).
    We guess the most likely target column, recommend algorithms for it,
    and also offer the unsupervised alternative.
    """

    cands = target_candidates(df)

    unsup = advise(
        df,
        None,
        "auto",
        run_benchmark and len(df) >= 20
    )

    unsupervised = {
        "algorithms": [
            r["algorithm"] for r in unsup["recommendations"][:2]
        ],
        "final_recommendation": unsup["final_recommendation"],
        "best_k": (unsup.get("benchmark") or {}).get("best_k")
    }

    out = {
        "detected_target": None,
        "target_confidence": "none",
        "primary": None,
        "other_possible_targets": cands[1:],
        "unsupervised_option": unsupervised
    }

    if not cands:
        out["message"] = (
            "No column looks like something to predict, so clustering / pattern discovery is suggested."
        )
        return out

    top = cands[0]

    out["detected_target"] = top["column"]
    out["target_confidence"] = (
        "high" if top["name_hint"] else "low"
    )

    try:
        out["primary"] = advise(
            df,
            top["column"],
            "auto",
            run_benchmark
        )

        guess = (
            "" if top["name_hint"]
            else " (this is only a guess - tell me if you want to predict a different column)"
        )

        out["message"] = (
            f"Auto-detected '{top['column']}' as the most likely column to predict{guess}. "
            f"Task: {out['primary']['task']}. "
            f"{out['primary']['final_recommendation']}"
        )

    except ToolInputError as exc:
        out["message"] = (
            f"Could not evaluate '{top['column']}' as a target: {exc.message}"
        )

    return out
