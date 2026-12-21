"""相似度加权评分：用于 TWNSF 可信负样本筛选。"""
import numpy as np


def cosine_similarity_matrix(X):
    X = np.asarray(X, dtype=float)
    norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    Xn = X / norm
    return Xn @ Xn.T


def weighted_negative_score(train_pos, candidate_pairs,
                            mirna_sim, sm_sim):
    """对每个候选对计算相似度加权得分；得分越低越像可信负样本。"""
    scores = []
    train_pos = set(map(tuple, train_pos))
    for sm_i, mir_j in candidate_pairs:
        # 与该候选 miRNA 相似且与小分子有已知正关联的训练正样本
        w = 0.0
        for sm_k, mir_l in train_pos:
            w += mirna_sim[mir_j, mir_l] * sm_sim[sm_i, sm_k]
        scores.append(w)
    return np.array(scores)