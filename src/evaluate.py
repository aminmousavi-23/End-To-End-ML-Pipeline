import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.config import RANDOM_STATE, REPORTS_DIR


def get_scores(model, X):
    """Probability if available, otherwise SVM-style decision scores (fine for ROC-AUC)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_on_test(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = get_scores(model, X_test)
    print(classification_report(y_test, y_pred, target_names=["malignant", "benign"]))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=["malignant", "benign"]
    )
    plt.savefig(REPORTS_DIR / "confusion_matrix.png", bbox_inches="tight")
    plt.close()
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.savefig(REPORTS_DIR / "roc_curve.png", bbox_inches="tight")
    plt.close()
    return {
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def error_analysis(model, X_test, y_test):
    """Look at the actual mistakes: which samples, how confident was the model?"""
    out = X_test.copy()
    out["y_true"] = y_test
    out["y_pred"] = model.predict(X_test)
    out["score_benign"] = get_scores(model, X_test)
    errors = out[out.y_true != out.y_pred]
    # False negative here = malignant predicted as benign (the dangerous error)
    fn = errors[(errors.y_true == 0) & (errors.y_pred == 1)]
    fp = errors[(errors.y_true == 1) & (errors.y_pred == 0)]
    print(
        f"Total errors: {len(errors)} | dangerous (malignant->benign): {len(fn)} | "
        f"false alarms (benign->malignant): {len(fp)}"
    )
    errors[["y_true", "y_pred", "score_benign"]].to_csv(REPORTS_DIR / "errors.csv")
    return errors


def feature_importance(model, X_test, y_test, top_k=10):
    """Permutation importance works for ANY model (model-agnostic)."""
    r = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=10,
        scoring="roc_auc",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp = (
        pd.Series(r.importances_mean, index=X_test.columns)
        .sort_values(ascending=False)
        .head(top_k)
    )
    imp.sort_values().plot.barh(title="Permutation importance (test set)")
    plt.savefig(REPORTS_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close()
    return imp
