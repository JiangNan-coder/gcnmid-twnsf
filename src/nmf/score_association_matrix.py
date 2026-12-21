"""NMF 对稀疏关联矩阵逐项打分，避免把未验证的 0 当作真负样本。"""
import numpy as np


def nmf_score_matrix(Y, r, max_iter=1000, tol=1e-6,
                     random_state=42, eps=1e-10):
    rng = np.random.default_rng(random_state)
    l, m = Y.shape
    U = rng.random((r, l))
    V = rng.random((r, m))

    prev_error = np.inf
    for _ in range(max_iter):
        U = U * (V @ Y.T) / (V @ V.T @ U + eps)
        V = V * (U @ Y) / (U @ U.T @ V + eps)

        Y_hat = U.T @ V
        error = np.linalg.norm(Y - Y_hat, ord="fro")
        if abs(prev_error - error) < tol:
            break
        prev_error = error

    return U.T @ V