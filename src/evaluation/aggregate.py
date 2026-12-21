"""汇总各折/各设置的测试级预测，统一计算指标。"""
import argparse
import glob
import os
import pandas as pd

from src.evaluation.metrics import compute_metrics


def aggregate(pred_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for f in glob.glob(os.path.join(pred_dir, "*.csv")):
        df = pd.read_csv(f)
        # 阈值需已由 threshold.py 在训练集确定并写入文件列
        thr = float(df["threshold"].iloc[0])
        m = compute_metrics(df["y_true"], df["y_score"], thr)
        m.update({"file": os.path.basename(f)})
        rows.append(m)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    aggregate(a.predictions, a.out)