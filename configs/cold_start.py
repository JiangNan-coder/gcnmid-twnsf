"""时序冷启动划分（按 cold_col 判断测试实体是否在训练集中出现）。"""
import numpy as np
import pandas as pd


def temporal_cold_start_folds(df, k=5, min_train_frac=0.5, cold_col="item_id"):
    df = df.sort_values("ts").reset_index(drop=True)
    n = len(df)
    start = int(n * min_train_frac)
    cuts = np.linspace(start, n, k + 1).astype(int)

    for i in range(k):
        train_idx = np.arange(0, cuts[i])
        test_idx = np.arange(cuts[i], cuts[i + 1])
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        train_cold_values = set(df.iloc[train_idx][cold_col])
        seen_mask = df.iloc[test_idx][cold_col].isin(train_cold_values).to_numpy()

        yield {
            "fold": i,
            "train_idx": train_idx,
            "test_idx": test_idx,
            "test_seen_mask": seen_mask,
            "test_unseen_mask": ~seen_mask,
        }