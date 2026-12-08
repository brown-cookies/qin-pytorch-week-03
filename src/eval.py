import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@torch.no_grad()
def evaluate_model(*, model, loader, class_names, device):

    model.eval()

    labels = list(range(len(class_names)))
    predictions = []
    scores = []
    actual = []

    for X, y in loader:
        X = X.to(device)
        y = y.to(device)

        z = model(X)
        probs = torch.softmax(z, dim=1)
        preds = torch.argmax(probs, dim=1)

        predictions.extend(preds.cpu().numpy().reshape(-1))
        scores.extend(probs.cpu().numpy().reshape(-1))
        actual.extend(y.cpu().numpy().reshape(-1))

    accuracy = accuracy_score(actual, predictions)
    confusion = confusion_matrix(actual, predictions, labels=labels)
    f1 = f1_score(actual, predictions, zero_division=0, average="macro")
    precision = precision_score(
        actual, predictions, zero_division=0, average="macro")
    recall = recall_score(actual, predictions,
                          zero_division=0, average="macro")

    return {
        "accuracy": float(accuracy),
        "confusion": confusion.tolist(),
        "f1": float(f1),
        "precision": float(precision),
        "recall": float(recall),
    }
