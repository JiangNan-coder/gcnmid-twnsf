"""留一 miRNA 交叉验证。"""
import numpy as np


def leave_one_mirna_out(positive_pairs, candidate_pairs, neg_sampler):
    positive_pairs = [tuple(p) for p in positive_pairs]
    candidate_pairs = [tuple(p) for p in candidate_pairs]
    all_mirnas = sorted(set(p[1] for p in positive_pairs))

    folds = []
    for test_mirna in all_mirnas:
        test_pos = [p for p in positive_pairs if p[1] == test_mirna]
        train_pos = [p for p in positive_pairs if p[1] != test_mirna]

        train_pos_set, test_pos_set = set(train_pos), set(test_pos)
        neg_candidates = [
            p for p in candidate_pairs
            if p not in train_pos_set and p not in test_pos_set
        ]
        train_neg = neg_sampler(train_pos, neg_candidates)

        folds.append({
            "test_mirna": test_mirna,
            "train_pos": np.array(train_pos),
            "train_neg": np.array(train_neg),
            "test_pos": np.array(test_pos),
        })
    return folds