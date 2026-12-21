"""SM2miR4 外部验证：训练集固定为 SM2miR1-3 并集，SM2miR4 仅测试。"""
import numpy as np
from sklearn.model_selection import KFold


def external_leave_mirna_out(train_pos_union, candidate_pairs_union,
                             test_pos_sm2mir4, neg_sampler):
    test_mirnas = sorted(set(p[1] for p in test_pos_sm2mir4))
    folds = []
    for mirna in test_mirnas:
        test_pos = [p for p in test_pos_sm2mir4 if p[1] == mirna]
        neg_candidates = [p for p in candidate_pairs_union
                          if tuple(p) not in set(map(tuple, train_pos_union))]
        train_neg = neg_sampler(train_pos_union, neg_candidates)
        folds.append({
            "test_mirna": mirna,
            "train_pos": np.array(train_pos_union),
            "train_neg": np.array(train_neg),
            "test_pos": np.array(test_pos),
        })
    return folds


def external_leave_sm_out(train_pos_union, candidate_pairs_union,
                          test_pos_sm2mir4, neg_sampler):
    test_sms = sorted(set(p[0] for p in test_pos_sm2mir4))
    folds = []
    for sm in test_sms:
        test_pos = [p for p in test_pos_sm2mir4 if p[0] == sm]
        neg_candidates = [p for p in candidate_pairs_union
                          if tuple(p) not in set(map(tuple, train_pos_union))]
        train_neg = neg_sampler(train_pos_union, neg_candidates)
        folds.append({
            "test_sm": sm,
            "train_pos": np.array(train_pos_union),
            "train_neg": np.array(train_neg),
            "test_pos": np.array(test_pos),
        })
    return folds


def external_lopo(train_pos_union, candidate_pairs_union,
                  test_pos_sm2mir4, neg_sampler):
    """外部留一对配对验证；每折仅留出一个 SM2miR4 配对，训练集不变。"""
    neg_candidates = [p for p in candidate_pairs_union
                      if tuple(p) not in set(map(tuple, train_pos_union))]
    train_neg = neg_sampler(train_pos_union, neg_candidates)
    folds = []
    for pair in test_pos_sm2mir4:
        folds.append({
            "train_pos": np.array(train_pos_union),
            "train_neg": np.array(train_neg),
            "test_pos": np.array([pair]),
        })
    return folds


def external_5fold_test_resampling(train_pos_union, candidate_pairs_union,
                                   test_pos_sm2mir4, neg_sampler,
                                   n_splits=5, seed=42):
    """外部五折测试重采样；训练集固定，仅划分 SM2miR4 测试集。"""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    neg_candidates = [p for p in candidate_pairs_union
                      if tuple(p) not in set(map(tuple, train_pos_union))]
    train_neg = neg_sampler(train_pos_union, neg_candidates)
    folds = []
    for tr_idx, te_idx in kf.split(test_pos_sm2mir4):
        folds.append({
            "train_pos": np.array(train_pos_union),
            "train_neg": np.array(train_neg),
            "test_pos": np.array(test_pos_sm2mir4)[te_idx],
        })
    return folds