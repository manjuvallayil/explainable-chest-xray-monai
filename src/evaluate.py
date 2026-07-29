"""Evaluation metrics framed as clinical "quality measures", not just accuracy.

Sensitivity/specificity and ROC-AUC matter more than raw accuracy for a
screening task like this one, where missing a pneumonia case (false negative)
is far costlier than a false alarm.
"""

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.model import to_three_channel


@torch.no_grad()
def predict_all(model: torch.nn.Module, loader, device: torch.device) -> dict:
    model.eval()
    all_labels, all_probs, all_preds = [], [], []
    for batch in loader:
        images = to_three_channel(batch["image"]).to(device)
        labels = batch["label"]
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()  # P(PNEUMONIA)
        preds = (probs >= 0.5).astype(int)

        all_labels.extend(labels.numpy().tolist())
        all_probs.extend(probs.tolist())
        all_preds.extend(preds.tolist())

    return {
        "labels": np.array(all_labels),
        "probs": np.array(all_probs),
        "preds": np.array(all_preds),
    }


def compute_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(labels, preds).ravel()

    accuracy = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")  # recall on PNEUMONIA
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")  # recall on NORMAL
    auc = roc_auc_score(labels, probs)

    return {
        "accuracy": accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "roc_auc": auc,
        "confusion_matrix": np.array([[tn, fp], [fn, tp]]),
    }


def roc_points(labels: np.ndarray, probs: np.ndarray):
    return roc_curve(labels, probs)
