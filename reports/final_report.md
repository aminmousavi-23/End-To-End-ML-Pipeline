# Final Model Selection Report

## 1. Model comparison (5-fold Stratified CV, train set only)
| model              |   roc_auc |   accuracy |   precision |   recall |     f1 |   roc_auc_std |
|:-------------------|----------:|-----------:|------------:|---------:|-------:|--------------:|
| LogisticRegression |    0.9959 |     0.978  |      0.9795 |   0.986  | 0.9825 |        0.005  |
| SVM                |    0.9956 |     0.9692 |      0.9728 |   0.9789 | 0.9756 |        0.0048 |
| GradientBoosting   |    0.9918 |     0.9516 |      0.9617 |   0.9614 | 0.9614 |        0.0053 |
| RandomForest       |    0.9896 |     0.9626 |      0.9755 |   0.9649 | 0.9699 |        0.0083 |
| KNN                |    0.9882 |     0.9626 |      0.9592 |   0.9825 | 0.9705 |        0.0081 |
| Baseline(Dummy)    |    0.5    |     0.6264 |      0.6264 |   1      | 0.7703 |        0      |

## 2. Selected model
- **Model:** LogisticRegression
- **Best params:** `{'model__C': 1}`
- **CV ROC-AUC after tuning:** 0.9959

## 3. Final test-set performance (used ONCE)
- **ROC-AUC:** 0.9954
- **Confusion matrix** [[TN, FP], [FN, TP]]: [[41, 1], [1, 71]]

## 4. Top features (permutation importance)
|                      |      0 |
|:---------------------|-------:|
| worst smoothness     | 0.0035 |
| area error           | 0.0034 |
| radius error         | 0.0034 |
| worst texture        | 0.0034 |
| worst concave points | 0.0032 |
| worst area           | 0.0032 |
| worst radius         | 0.003  |
| mean concave points  | 0.0021 |
| worst perimeter      | 0.0021 |
| worst concavity      | 0.0016 |

## 5. Decision
Chosen by highest CV ROC-AUC with low variance across folds; the test set was
not used for any selection or tuning decision.
