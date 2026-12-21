"""TWNSF：仅基于训练正样本筛选可信负样本；不接触测试标签。"""
import numpy as np
from src.twnsf.similarity_weight import weighted_negative_score


def twnsf_filter(train_pos, neg_candidates, mirna_sim, sm_sim,
                 ratio=1.0, seed=42):
    """选择得分最低的候选作为可信负样本。"""
    if len(neg_candidates) == 0:
        return []

    scores = weighted_negative_score(train_pos, neg_candidates, mirna_sim, sm_sim)
    n_neg = min(int(len(train_pos) * ratio), len(neg_candidates))
    order = np.argsort(scores)  # 低分优先
    selected = order[:n_neg]
    return [neg_candidates[i] for i in selected]


def make_twnsf_sampler(mirna_sim, sm_sim, ratio=1.0):
    """工厂函数：返回符合 neg_sampler(train_pos, candidates, seed) 签名的可调用对象。"""
    def sampler(train_pos, candidates, seed=42):
        return twnsf_filter(train_pos, candidates, mirna_sim, sm_sim,
                            ratio=ratio, seed=seed)
    return sampler