from src.evaluation.metrics import compute_metrics


def test_f1_consistency():
    y_true = [1, 0, 1, 0, 1]
    y_score = [0.9, 0.2, 0.8, 0.7, 0.4]
    m = compute_metrics(y_true, y_score, threshold=0.6)
    # F1 必须由 pooled TP/FP/FN 计算，与 Precision/Recall 一致
    p, r = m["Precision"], m["Recall"]
    if p + r > 0:
        assert abs(m["F1"] - 2 * p * r / (p + r)) < 1e-12