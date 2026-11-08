from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, TEST_SIZE


def load_data():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target       
    return X, y


def split_data(X, y):
    return train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )


def quick_eda(X, y):
    print(f"Samples: {X.shape[0]} | Features: {X.shape[1]}")
    print("Class distribution:\n", y.value_counts(normalize=True).round(3).to_string())
    print("Missing values:", int(X.isna().sum().sum()))
