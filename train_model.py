"""Entrenamiento de los clasificadores de diabetes (CDC Diabetes Health Indicators).

Reproduce LogisticRegresion_395699.ipynb: misma partición 80/20 estratificada, mismo preprocesamiento
(StandardScaler en un Pipeline) y los hiperparámetros elegidos con GridSearchCV en el notebook (constantes BEST_*).

Guarda model/classifiers.joblib con los modelos ajustados con todo Train: DummyClassifier, SGDClassifier
(inicial y optimizado) y LogisticRegression (inicial y optimizado, el seleccionado).

Uso: python train_model.py (unos segundos). Requiere data/cdc_diabetes.csv.gz (python prepare_data.py).
"""
import os

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "data", "cdc_diabetes.csv.gz")
TARGET = "Diabetes_binary"
RANDOM_STATE = 42
THRESHOLD = 0.5  # threshold de la evaluación final, fijado antes de usar Test

# Hiperparámetros óptimos de GridSearchCV (scoring = ROC-AUC, StratifiedKFold de 5 folds)
BEST_SGD = {"alpha": 0.001, "penalty": "l2"}
BEST_LR = {"C": 0.01}

FEATURES = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth",
            "DiffWalk", "Sex", "Age", "Education", "Income"]


def load_raw():
    return pd.read_csv(RAW)


def split_data(df):
    """Partición estratificada 80/20 del notebook (random_state = 42): índices de Train y de Test."""
    train_idx, test_idx = train_test_split(df.index, test_size=0.20, random_state=RANDOM_STATE, stratify=df[TARGET])
    return train_idx, test_idx


def make_sgd(**params):
    return Pipeline([("scaler", StandardScaler()),
                     ("model", SGDClassifier(loss="log_loss", random_state=RANDOM_STATE, **params))])


def make_logistic(**params):
    return Pipeline([("scaler", StandardScaler()),
                     ("model", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE, **params))])


def make_models():
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "sgd_default": make_sgd(),
        "sgd": make_sgd(**BEST_SGD),
        "lr_default": make_logistic(),
        "lr": make_logistic(**BEST_LR),
    }


def main():
    df = load_raw()
    train_idx, _ = split_data(df)
    X_train, y_train = df.loc[train_idx, FEATURES], df.loc[train_idx, TARGET].to_numpy()
    models = {name: model.fit(X_train, y_train) for name, model in make_models().items()}
    os.makedirs(os.path.join(HERE, "model"), exist_ok=True)
    joblib.dump({"models": models, "selected": "lr", "threshold": THRESHOLD,
                 "params": {"sgd": BEST_SGD, "lr": BEST_LR}},
                os.path.join(HERE, "model", "classifiers.joblib"), compress=3)
    print("Modelos guardados:", ", ".join(models))


if __name__ == "__main__":
    main()
