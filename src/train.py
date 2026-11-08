import warnings

import pandas as pd
from scipy.stats import randint
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate

from src.config import N_SPLITS, RANDOM_STATE, SCORING
from src.pipeline import get_models, make_pipeline


def cv_strategy():
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def compare_models(X_train, y_train):
    models = {
        "Baseline(Dummy)": make_pipeline(DummyClassifier(strategy="prior")),
        **get_models(),
    }
    metrics = ["roc_auc", "accuracy", "precision", "recall", "f1"]
    rows = []
    for name, pipe in models.items():
        res = cross_validate(
            pipe, X_train, y_train, cv=cv_strategy(), scoring=metrics, n_jobs=-1
        )
        row = {"model": name}
        for m in metrics:
            row[m] = res[f"test_{m}"].mean()
        row["roc_auc_std"] = res["test_roc_auc"].std()
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values("roc_auc", ascending=False)
        .reset_index(drop=True)
    )

PARAM_SPACES = {
    "RandomForest": {
        "model__n_estimators": randint(100, 400),
        "model__max_depth": randint(3, 15),
        "model__min_samples_leaf": randint(1, 8),
    },
    "GradientBoosting": {
        "model__n_estimators": randint(50, 300),
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": randint(2, 5),
    },
    "SVM": {
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": ["scale", 0.01, 0.001],
    },
    "LogisticRegression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "KNN": {
        "model__n_neighbors": randint(3, 25),
        "model__weights": ["uniform", "distance"],
    },
}


def tune_model(name, X_train, y_train, n_iter=15):
    pipe = get_models()[name]
    search = RandomizedSearchCV(
        pipe,
        PARAM_SPACES[name],
        n_iter=n_iter,
        scoring=SCORING,
        cv=cv_strategy(),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        search.fit(X_train, y_train)
    return search
