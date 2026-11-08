from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import RANDOM_STATE


def make_pipeline(estimator):
    return Pipeline([("scaler", StandardScaler()), ("model", estimator)])


def get_models():
    return {
        "LogisticRegression": make_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        ),
        "KNN": make_pipeline(KNeighborsClassifier()),
        "SVM": make_pipeline(SVC(random_state=RANDOM_STATE)),
        "RandomForest": make_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE)
        ),
        "GradientBoosting": make_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE)
        ),
    }
