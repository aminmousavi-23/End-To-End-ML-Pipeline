from src.config import REPORTS_DIR


def write_report(
    comparison_df, best_name, best_params, cv_score, test_metrics, top_features
):
    path = REPORTS_DIR / "final_report.md"
    md = f"""# Final Model Selection Report

## 1. Model comparison (5-fold Stratified CV, train set only)
{comparison_df.round(4).to_markdown(index=False)}

## 2. Selected model
- **Model:** {best_name}
- **Best params:** `{best_params}`
- **CV ROC-AUC after tuning:** {cv_score:.4f}

## 3. Final test-set performance (used ONCE)
- **ROC-AUC:** {test_metrics["test_roc_auc"]:.4f}
- **Confusion matrix** [[TN, FP], [FN, TP]]: {test_metrics["confusion_matrix"]}

## 4. Top features (permutation importance)
{top_features.round(4).to_markdown()}

## 5. Decision
Chosen by highest CV ROC-AUC with low variance across folds; the test set was
not used for any selection or tuning decision.
"""
    path.write_text(md, encoding="utf-8")
    return path
