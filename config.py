"""
EzNutri MLOps — Central Configuration
All paths, thresholds, and hyperparameters in one place.
Never hardcode these values in src/ scripts.
"""

import os

# ── Root paths ────────────────────────────────────────────────────────────────
MLOPS_ROOT   = r"E:\eznutri-mlops"
DATASET_DIR  = os.path.join(MLOPS_ROOT, "dataset")
MODELS_DIR   = os.path.join(MLOPS_ROOT, "models", "versions")
CURRENT_DIR  = os.path.join(MLOPS_ROOT, "models", "current")
MLFLOW_DIR   = os.path.join(MLOPS_ROOT, "mlflow_runs")
LOGS_DIR     = os.path.join(MLOPS_ROOT, "logs")

# ── Server target paths (after MLOps promotion) ───────────────────────────────
SERVER_ROOT    = r"D:\project\eznutri\server\models"
SERVER_PRIMARY = os.path.join(SERVER_ROOT, "primary")
SERVER_BACKUP  = os.path.join(SERVER_ROOT, "backup")
SERVER_TFLITE  = os.path.join(SERVER_ROOT, "tflite")

# ── Model config ──────────────────────────────────────────────────────────────
IMAGE_SIZE   = 224          # EfficientNetV2S input size
BATCH_SIZE   = 32
TEST_SPLIT   = 0.20         # 20% held out for evaluation

# Training — Phase 1: warmup (freeze base, train head only)
WARMUP_EPOCHS = 5
WARMUP_LR     = 1e-3

# Training — Phase 2: fine-tune (unfreeze top layers)
FINETUNE_EPOCHS    = 15
FINETUNE_LR        = 1e-5
FINETUNE_UNFREEZE  = 20     # unfreeze last N layers of base model

# ── Promotion gate ────────────────────────────────────────────────────────────
MIN_ACCURACY    = 0.70      # new model must achieve >= 70% top-1 accuracy
MIN_TOP3        = 0.85      # new model must achieve >= 85% top-3 accuracy
MUST_BEAT_PROD  = True      # new model must beat current production accuracy

# Production record file (updated by promote.py on each promotion)
PRODUCTION_RECORD = os.path.join(LOGS_DIR, "production_record.json")

# ── MLflow ────────────────────────────────────────────────────────────────────
MLFLOW_PORT       = 5500
EXPERIMENT_NAME   = "eznutri-food-classifier"
MLFLOW_TRACKING   = f"file:///{MLFLOW_DIR}"

# ── TFLite export ─────────────────────────────────────────────────────────────
TFLITE_OPTIMIZATION = "float16"   # "float16" | "dynamic" | "none"

# ── Ensure critical dirs exist ────────────────────────────────────────────────
for _d in [DATASET_DIR, MODELS_DIR, CURRENT_DIR, MLFLOW_DIR, LOGS_DIR,
           SERVER_PRIMARY, SERVER_BACKUP, SERVER_TFLITE]:
    os.makedirs(_d, exist_ok=True)
