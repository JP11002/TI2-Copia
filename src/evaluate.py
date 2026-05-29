import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
    roc_curve
)


def evaluate_model(model, X, y, threshold=0.5):

    y_proba = model.predict(X).flatten()

    y_pred = (y_proba > threshold).astype(int)

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "recall": recall_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "kappa": cohen_kappa_score(y, y_pred)
    }


def get_confusion_matrix(model, X, y, threshold=0.5):

    y_proba = model.predict(X).flatten()

    y_pred = (y_proba > threshold).astype(int)

    return confusion_matrix(y, y_pred)


def get_classification_report(model, X, y, threshold=0.5):

    y_proba = model.predict(X).flatten()

    y_pred = (y_proba > threshold).astype(int)

    return classification_report(y, y_pred)


def compare_models(results_dict):

    df = pd.DataFrame(results_dict).T

    return df.sort_values("f1", ascending=False)


def find_best_threshold(model, X_test, y_test):

    y_proba = model.predict(X_test).flatten()

    fpr, tpr, thresholds = roc_curve(y_test, y_proba)

    best_idx = np.argmax(tpr - fpr)

    return thresholds[best_idx]


def evaluate_threshold(model, X_test, y_test, threshold):

    return evaluate_model(
        model,
        X_test,
        y_test,
        threshold=threshold
    )