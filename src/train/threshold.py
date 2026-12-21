"""分类阈值仅在训练数据上确定。"""
import numpy as np
from sklearn.metrics import f1_score


def select_threshold_on_train(y_true, y_score):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        f1 = f1_score(y_true, (y_score >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = t, f1
    return best_t