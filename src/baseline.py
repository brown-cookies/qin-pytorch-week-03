import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def labels_from_subset(subset):
    dataset = subset.dataset
    if not hasattr(dataset, "y"):
        raise AttributeError("Underlying dataset must expose labels as `.y`")

    labels = np.asarray(dataset.y, dtype=np.int64)
    indices = np.asarray(subset.indices, dtype=np.int64)

    if indices.ndim != 1:
        raise ValueError("Subset indices must be one-dimensional")
    return labels[indices]


def fit_dummy_classifier(*, train_labels, strategy: str = "most_frequent", random_state: int = 42):
    y_train = np.asarray(train_labels, dtype=np.int64)

    if y_train.ndim != 1 or y_train.size == 0:
        raise ValueError(
            "train_labels must be a non-empty one-dimensional array")
    if np.any(y_train < 0):
        raise ValueError(
            "train_labels must contain non-negative class indices")

    dummy = DummyClassifier(strategy=strategy, random_state=random_state)
    X_train = np.zeros((y_train.shape[0], 1), dtype=np.uint8)

    dummy.fit(X_train, y_train)
    return dummy


def evaluate_dummy_classifier(*, classifier: DummyClassifier, labels, class_names, random_state: int | None = None):
    y_true = np.asarray(labels, dtype=np.int64)
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("labels must be a non-empty one-dimensional array")

    if not hasattr(classifier, "classes_"):
        raise ValueError("classifier must be fitted before evaluation")

    X_eval = np.zeros((y_true.shape[0], 1), dtype=np.uint8)

    y_pred = classifier.predict(X_eval)
    label_indices = np.arange(len(class_names), dtype=np.int64)

    accuracy = accuracy_score(y_true, y_pred)
    confusion = confusion_matrix(y_true, y_pred, labels=labels)
    f1 = f1_score(y_true, y_pred, zero_division=0, average="macro")
    precision = precision_score(
        y_true, y_pred, zero_division=0, average="macro")
    recall = recall_score(y_true, y_pred,
                          zero_division=0, average="macro")

    return {
        "accuracy": float(accuracy),
        "confusion": confusion.tolist(),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }
