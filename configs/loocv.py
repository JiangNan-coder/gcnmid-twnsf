"""正样本留一交叉验证。"""
import numpy as np


def loocv_positive(positive_pairs, candidate_pairs, neg_sampler, random_seed=42):
    positive_pairs = [tuple(p) for p in positive_pairs]
    candidate_pairs = [tuple(p) for p in candidate_pairs]

    folds = []
    for i, test_pos in enumerate(positive_pairs):
        train_pos = [p for j, p in enumerate(positive_pairs) if j != i]
        train_pos_set = set(train_pos)
        test_pos_set = {test_pos}

        neg_candidates = [
            p for p in candidate_pairs
            if p not in train_pos_set and p not in test_pos_set
        ]
        train_neg = neg_sampler(train_pos, neg_candidates, random_seed)

        folds.append({
            "train_pos": np.array(train_pos),
            "train_neg": np.array(train_neg),
            "test_pos": np.array([test_pos]),
        })
    return folds