# Predictive Maintenance with Spark: from raw sensor data to distributed deep learning

An end-to-end pipeline that predicts the **Remaining Useful Life (RUL)** of turbofan engines from the NASA **C-MAPSS FD001** dataset. It is built in two connected parts:

| Part | Notebook | What it does |
|---|---|---|
| **Lab 5: data pipeline and classical baseline** | [`Lab5/Assignment1_PredictiveMaintenance.ipynb`](Lab5/Assignment1_PredictiveMaintenance.ipynb) | Bronze → Silver → Gold with PySpark, three Spark MLlib regressors, streaming scoring, export of a DL-ready dataset |
| **Lab 6: distributed deep learning** | [`Lab6/Lab6_DistributedDL_PredictiveMaintenance.ipynb`](Lab6/Lab6_DistributedDL_PredictiveMaintenance.ipynb) | Spark builds sequence shards, a 1-D CNN (RulNet) is trained with PyTorch DDP through Spark `TorchDistributor`, then Spark runs distributed inference |

```
raw .txt ─► BRONZE ─► SILVER ─────────► GOLD ────────────► MLlib baseline ─► streaming scoring
            typed      labels (RUL,      43 rolling-window   RF / GBT / LR
            Parquet    capped at 125)    features
                          │
                          └─► dl_ready (min-max scaled) ─► Lab 6: sequence shards ─► RulNet (DDP) ─► Spark inference
```

## Results (100 test engines, last cycle, true RUL)

| Model | RMSE | MAE | NASA score |
|---|---|---|---|
| Lab 5: Random Forest (43 hand-made features) | 18.17 | 13.36 | 608 |
| **Lab 6: RulNet 1-D CNN (DDP, 2 workers, scored by Spark)** | **15.13** | **11.00** | **372** |

Strong scaling of the DDP training (same global batch of 256): speedup **1.49** on 2 workers (efficiency 0.75) and **2.20** on 4 workers (efficiency 0.55).

## Repository layout

```
Lab5/
  Assignment1_PredictiveMaintenance.ipynb
  data/CMAPSSData/            raw C-MAPSS FD001 files
  lab5_outputs/
    dl_ready/                 hand-off to Lab 6 (train, test, normalization.json)
    baseline_metrics.json     Lab 5 results, used by Lab 6 for the comparison
Lab6/
  Lab6_DistributedDL_PredictiveMaintenance.ipynb
  lab6_outputs/
    dl_metrics.json
    models/rulnet.pt          trained weights
```

The other intermediate tables (bronze, silver, gold, stream, shards, checkpoints) are not committed. The notebooks rebuild them.

> **Keep `Lab5/` and `Lab6/` side by side.** Lab 6 finds its input at `../Lab5/lab5_outputs/`.

## How to run

Requirements: Java 17+, Python 3.10+, then:

```bash
pip install "pyspark>=3.4" pandas pyarrow matplotlib torch
```

1. Run `Lab5/Assignment1_PredictiveMaintenance.ipynb` from top to bottom. This step is optional if you only want Lab 6, because the hand-off files are already committed.
2. Run `Lab6/Lab6_DistributedDL_PredictiveMaintenance.ipynb`.

On Windows, the Lab 6 notebook writes a small `win_fix/sitecustomize.py` patch so that `TorchDistributor` runs. On Windows, Spark also needs `HADOOP_HOME` with `winutils.exe`.

Tested with Spark 4.2 and PyTorch (CPU).

## Team

Omar Elkhali · Ayoub Moutik · Jamila Ouzzane (Advanced Big Data course)

## Data

NASA C-MAPSS Turbofan Engine Degradation Simulation dataset (A. Saxena, K. Goebel, NASA Ames Prognostics Data Repository).
