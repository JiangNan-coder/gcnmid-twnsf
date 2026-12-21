"""与论文一致：F1 = 2TP / (2TP + FP + FN)，由 pooled TP/FP/FN 计算。"""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score


def pooled_counts(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    return tp, fp, fn, tn


def compute_metrics(y_true, y_score, threshold):
    y_pred = (np.asarray(y_score) >= threshold).astype(int)
    tp, fp, fn, tn = pooled_counts(y_true, y_pred)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    auc = roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan
    aupr = average_precision_score(y_true, y_score) if len(set(y_true)) > 1 else np.nan

    return {
        "AUC": float(auc),
        "AUPR": float(aupr),
        "F1": float(f1),
        "Recall": float(recall),
        "Precision": float(precision),
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
    }