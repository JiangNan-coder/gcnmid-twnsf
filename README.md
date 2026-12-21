# GCNMID + TWNSF

Code package aligned with the manuscript pipeline.

## Quick start

```bash
conda env create -f environment.yml
conda activate gcnmid
python -m src.splits.run_split --dataset SM2miR1 --setting loocv --seed 42
python -m src.train.run --dataset SM2miR1 --setting loocv --seed 42 --twnsf no
python -m src.evaluation.aggregate --predictions results/predictions --out results/metrics