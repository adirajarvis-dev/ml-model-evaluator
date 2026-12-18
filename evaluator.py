"""Lightweight classification model evaluation utilities."""

from collections import Counter


def accuracy(y_true, y_pred):
    correct = sum(1 for a, b in zip(y_true, y_pred) if a == b)
    return correct / len(y_true) if y_true else 0.0


def precision_recall_f1(y_true, y_pred, positive=1):
    tp = sum(1 for a, b in zip(y_true, y_pred) if a == positive and b == positive)
    fp = sum(1 for a, b in zip(y_true, y_pred) if a != positive and b == positive)
    fn = sum(1 for a, b in zip(y_true, y_pred) if a == positive and b != positive)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def confusion_matrix(y_true, y_pred):
    labels = sorted(set(y_true) | set(y_pred))
    matrix = {a: Counter() for a in labels}
    for a, b in zip(y_true, y_pred):
        matrix[a][b] += 1
    return {a: dict(matrix[a]) for a in labels}


if __name__ == "__main__":
    y_true = [1, 0, 1, 1, 0, 1, 0, 0]
    y_pred = [1, 0, 1, 0, 0, 1, 1, 0]
    print("Accuracy:", round(accuracy(y_true, y_pred), 3))
    print("Precision/Recall/F1:", [round(x, 3) for x in precision_recall_f1(y_true, y_pred)])
    print("Confusion matrix:", confusion_matrix(y_true, y_pred))
