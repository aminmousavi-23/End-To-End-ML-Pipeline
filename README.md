# Breast Cancer Classification — End-to-End ML Pipeline
# طبقه‌بندی سرطان سینه — پایپ‌لاین کامل یادگیری ماشین

[English](#english) | [فارسی](#فارسی)

---

<a name="english"></a>
## 🇬🇧 English

> **Note:** This is a learning project covering the fundamentals of basic ML. It was developed with the help of AI and exists purely to better understand ML concepts and how ML projects are structured.

### Overview
A compact, reproducible machine learning pipeline for binary classification (malignant vs. benign) on the *Breast Cancer Wisconsin* dataset bundled with scikit-learn (569 samples, 30 numeric features). It covers the full workflow: data splitting, model comparison, hyperparameter tuning, evaluation, error analysis, and reporting. No external data download is required.

### Project structure
```
ml_project/
├── main.py              # entry point: runs the full workflow
├── requirements.txt     # dependencies
├── README.md
├── src/
│   ├── config.py        # constants: seed, test size, CV folds, metric, paths
│   ├── data.py          # data loading, quick EDA, stratified train/test split
│   ├── pipeline.py      # Pipeline(StandardScaler -> model) + candidate models
│   ├── train.py         # model comparison, cross-validation, RandomizedSearchCV
│   ├── evaluate.py      # test metrics, error analysis, permutation importance
│   └── report.py        # generates the final model selection report
└── reports/             # generated artifacts (report, plots, errors.csv, model)
```

### How it works
1. **Data & split** — Loads the dataset, checks class balance and missing values, then performs a stratified 80/20 train/test split. The test set is held out and not touched until the final evaluation.
2. **Model comparison** — Logistic Regression, KNN, SVM, Random Forest and Gradient Boosting are compared against a Dummy baseline using the same 5-fold Stratified CV and the same metrics (ROC-AUC, accuracy, precision, recall, F1).
3. **Pipelines** — Every model is wrapped in `Pipeline(StandardScaler → model)`, so preprocessing is fitted only on the training folds of each split, which prevents data leakage.
4. **Hyperparameter tuning** — The best model (by CV ROC-AUC) is tuned with `RandomizedSearchCV`, using the training set only.
5. **Evaluation & error analysis** — The tuned model is evaluated once on the test set: classification report, confusion matrix, ROC curve, a list of misclassified samples (false negatives vs. false positives), and permutation feature importance.
6. **Reporting** — A markdown report is generated and the final model is serialized with `joblib`.

### Design principles
- **Baseline first** — every model must beat a trivial classifier.
- **Single use of the test set** — never used for model selection or tuning.
- **Leakage-safe preprocessing** — all transformations live inside the pipeline.
- **Fair comparison** — identical folds and metrics for all models; fold-to-fold variance is reported.
- **Metric awareness** — in a medical context, a malignant case predicted as benign is costlier than a false alarm, so accuracy alone is not enough.

### Getting started
```bash
pip install -r requirements.txt
python main.py
```

### Outputs (`reports/`)
| File | Description |
|---|---|
| `final_report.md` | Model comparison, selected model, test results, top features |
| `confusion_matrix.png` | Confusion matrix on the test set |
| `roc_curve.png` | ROC curve on the test set |
| `feature_importance.png` | Permutation importance of top features |
| `errors.csv` | Misclassified test samples with scores |
| `final_model.joblib` | Trained final pipeline |

### Using the saved model
```python
import joblib

model = joblib.load("reports/final_model.joblib")
predictions = model.predict(X_new)   # X_new: DataFrame with the same 30 columns
```

---

<a name="فارسی"></a>
## 🇮🇷 فارسی

<div dir="rtl">

> **توجه:** این پروژه یک پروژه یادگیری مبانی پایه ML است که به کمک هوش مصنوعی (AI) توسعه داده شده و صرفاً برای درک بهتر مفاهیم و ساختار پروژه‌های ML ساخته شده است.

### معرفی
یک پایپ‌لاین فشرده و قابل بازتولید یادگیری ماشین برای طبقه‌بندی دودویی (بدخیم / خوش‌خیم) روی دیتاست *Breast Cancer Wisconsin* که همراه scikit-learn ارائه می‌شود (۵۶۹ نمونه، ۳۰ ویژگی عددی). کل چرخه کار را پوشش می‌دهد: تقسیم داده، مقایسه مدل‌ها، تیونینگ هایپرپارامترها، ارزیابی، آنالیز خطا و تولید گزارش. نیازی به دانلود داده خارجی نیست.

### ساختار پروژه
```
ml_project/
├── main.py              # نقطه شروع: اجرای کل مراحل
├── requirements.txt     # وابستگی‌ها
├── README.md
├── src/
│   ├── config.py        # ثابت‌ها: seed، اندازه تست، تعداد فولد، متریک، مسیرها
│   ├── data.py          # بارگذاری داده، EDA سریع، تقسیم Stratified
│   ├── pipeline.py      # Pipeline(StandardScaler -> model) + مدل‌های کاندید
│   ├── train.py         # مقایسه مدل‌ها، کراس‌ولیدیشن، RandomizedSearchCV
│   ├── evaluate.py      # ارزیابی تست، آنالیز خطا، Permutation Importance
│   └── report.py        # تولید گزارش نهایی انتخاب مدل
└── reports/             # خروجی‌ها (گزارش، نمودارها، errors.csv، مدل)
```

### سازوکار پروژه
1. **داده و تقسیم‌بندی** — داده بارگذاری می‌شود، توازن کلاس‌ها و مقادیر گمشده بررسی می‌شود و تقسیم ۸۰/۲۰ به‌صورت Stratified انجام می‌گیرد. داده تست تا ارزیابی نهایی دست‌نخورده می‌ماند.
2. **مقایسه مدل‌ها** — Logistic Regression، KNN، SVM، Random Forest و Gradient Boosting با یک مدل Baseline (Dummy) مقایسه می‌شوند؛ با کراس‌ولیدیشن ۵-فولد Stratified یکسان و متریک‌های یکسان (ROC-AUC، Accuracy، Precision، Recall، F1).
3. **پایپ‌لاین** — هر مدل داخل `Pipeline(StandardScaler → model)` قرار دارد؛ بنابراین پیش‌پردازش فقط روی فولدهای آموزش هر تقسیم fit می‌شود و از Data Leakage جلوگیری می‌شود.
4. **تیونینگ هایپرپارامترها** — بهترین مدل (بر اساس ROC-AUC در CV) با `RandomizedSearchCV` و فقط روی داده آموزش تیون می‌شود.
5. **ارزیابی و آنالیز خطا** — مدل تیون‌شده فقط یک‌بار روی داده تست ارزیابی می‌شود: Classification Report، ماتریس درهم‌ریختگی، منحنی ROC، لیست نمونه‌های اشتباه (False Negative در برابر False Positive) و Permutation Importance.
6. **گزارش‌دهی** — گزارش Markdown تولید می‌شود و مدل نهایی با `joblib` ذخیره می‌گردد.

### اصول طراحی
- **اول Baseline** — هر مدل باید از یک مدل ساده بهتر عمل کند.
- **استفاده یک‌باره از داده تست** — هرگز برای انتخاب یا تیون مدل استفاده نمی‌شود.
- **پیش‌پردازش بدون Leakage** — همه تبدیل‌ها داخل پایپ‌لاین انجام می‌شوند.
- **مقایسه منصفانه** — فولدها و متریک‌های یکسان برای همه مدل‌ها؛ واریانس بین فولدها هم گزارش می‌شود.
- **توجه به انتخاب متریک** — در حوزه پزشکی، تشخیص «بدخیم به‌عنوان خوش‌خیم» هزینه بیشتری از هشدار اشتباه دارد؛ پس Accuracy به‌تنهایی کافی نیست.

### شروع کار
```bash
pip install -r requirements.txt
python main.py
```

### خروجی‌ها (`reports/`)
| فایل | توضیح |
|---|---|
| `final_report.md` | مقایسه مدل‌ها، مدل انتخابی، نتایج تست، مهم‌ترین ویژگی‌ها |
| `confusion_matrix.png` | ماتریس درهم‌ریختگی روی داده تست |
| `roc_curve.png` | منحنی ROC روی داده تست |
| `feature_importance.png` | اهمیت ویژگی‌ها (Permutation) |
| `errors.csv` | نمونه‌های تست که اشتباه پیش‌بینی شده‌اند، به‌همراه امتیاز مدل |
| `final_model.joblib` | پایپ‌لاین نهایی آموزش‌دیده |

### استفاده از مدل ذخیره‌شده
```python
import joblib

model = joblib.load("reports/final_model.joblib")
predictions = model.predict(X_new)   # X_new: دیتافریم با همان ۳۰ ستون
```

</div>