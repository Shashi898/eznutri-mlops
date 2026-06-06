# EzNutri MLOps Pipeline
Incremental food classifier training → evaluation → promotion gate → auto-deploy to server.

## Quick Start

```powershell
# 1. Install dependencies
cd E:\eznutri-mlops
pip install -r requirements.txt

# 2. Add food images (see dataset/README.md)
# dataset\biryani\img001.jpg, dataset\dal\img001.jpg, etc.

# 3. Run full pipeline
.\scripts\run_pipeline.ps1

# 4. View results in MLflow
mlflow ui --port 5500 --backend-store-uri E:\eznutri-mlops\mlflow_runs
```

## Pipeline Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `src/train.py` | Incremental training — loads previous model, fine-tunes on new data |
| 2 | `src/evaluate.py` | Full evaluation — top-1/3 accuracy, per-class F1, confusion matrix |
| 3 | `src/promote.py` | Promotion gate + auto-copy to server/models/ |
| 4 | `src/export_tflite.py` | Convert .keras → .tflite for in-app use |

## Promotion Gate

| Check | Threshold |
|---|---|
| Top-1 accuracy | ≥ 70% |
| Top-3 accuracy | ≥ 85% |
| Beats production | Must be higher than current production model |

Failed promotion? Add more training data and re-run.

## Model Versioning

```
models/
  versions/
    model_v1.keras        ← first training run
    model_v2.keras        ← second run (incremental on v1)
    model_v3.keras        ← current (auto-promoted to server)
    class_names_v3.json
  current/
    model_v3.keras        ← copy of latest promoted
    class_names.json
```

## After Promotion — Server Update

The pipeline automatically copies files to:
```
D:\project\eznutri\server\models\primary\   ← new model (port 8765)
D:\project\eznutri\server\models\backup\    ← previous model (port 8766)
D:\project\eznutri\server\models\tflite\    ← TFLite for Flutter
```

Restart servers to load new model:
```powershell
cd D:\project\eznutri\server
.\start_both.ps1
```

## Folder Structure

```
E:\eznutri-mlops\
  dataset\              ← Drop images here (never committed to git)
    {class_name}\
      img001.jpg
  models\
    versions\           ← All versioned .keras files (gitignored)
    current\            ← Latest promoted model
  mlflow_runs\          ← MLflow experiment data (gitignored)
  logs\                 ← Training + eval JSON logs
  scripts\
    run_pipeline.ps1    ← One-click full pipeline
  src\
    train.py            ← Incremental Keras training
    evaluate.py         ← Metrics + confusion matrix
    promote.py          ← Gate check + server deployment
    export_tflite.py    ← .keras → .tflite conversion
    utils.py            ← Shared helpers
  config.py             ← All paths + thresholds (edit here only)
  requirements.txt
  README.md
  .gitignore
```

## Manual Promotion (skip gate)

```powershell
python src/promote.py --force
```

## MLflow UI

```powershell
mlflow ui --port 5500 --backend-store-uri E:\eznutri-mlops\mlflow_runs
# Open: http://localhost:5500
```
