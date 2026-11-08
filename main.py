import joblib

from src.config import MODEL_PATH
from src.data import load_data, quick_eda, split_data
from src.evaluate import error_analysis, evaluate_on_test, feature_importance
from src.report import write_report
from src.train import compare_models, tune_model


def main():
    print("== Data & split ==")
    X, y = load_data()
    quick_eda(X, y)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print("\n== Compare models (pipelines + Stratified CV) ==")
    comparison = compare_models(X_train, y_train)
    print(comparison.round(4).to_string(index=False))

    best_name = comparison.iloc[0]["model"]
    print(f"\n== Tune best model: {best_name} ==")
    search = tune_model(best_name, X_train, y_train)
    print("Best params:", search.best_params_)
    print(f"CV ROC-AUC: {search.best_score_:.4f}")
    final_model = search.best_estimator_

    print("\n== Test evaluation, error analysis, feature importance ==")
    test_metrics = evaluate_on_test(final_model, X_test, y_test)
    error_analysis(final_model, X_test, y_test)
    top_features = feature_importance(final_model, X_test, y_test)
    print(top_features.round(4).to_string())

    print("\n== Final report ==")
    joblib.dump(final_model, MODEL_PATH)
    path = write_report(comparison, best_name, search.best_params_,
                        search.best_score_, test_metrics, top_features)
    print(f"Report: {path}\nModel saved: {MODEL_PATH}")


if __name__ == "__main__":
    main()
