"""加载 SM2miR1-4 的原始配对数据。"""
import pandas as pd


def load_pairs(path, columns=("smiles", "mirna", "label")):
    """读取 whitespace-separated 的 data.txt。"""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=list(columns))
    return df


def load_external_benchmark(path_sm2mir4):
    """读取外部基准 SM2miR4。"""
    return load_pairs(path_sm2mir4)


def union_training_sets(paths):
    """外部验证时固定训练集为 SM2miR1-3 并集。"""
    dfs = [load_pairs(p) for p in paths]
    return pd.concat(dfs, ignore_index=True)