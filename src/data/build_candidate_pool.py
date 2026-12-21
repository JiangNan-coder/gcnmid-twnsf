"""构建全 miRNA × 小分子配对候选池，并排除已知正样本。"""
import itertools


def build_candidate_pool(mirna_ids, sm_ids):
    return [(sm, mir) for sm, mir in itertools.product(sm_ids, mirna_ids)]


def exclude_known_positives(candidate_pairs, positive_pairs):
    pos = set(map(tuple, positive_pairs))
    return [p for p in map(tuple, candidate_pairs) if p not in pos]