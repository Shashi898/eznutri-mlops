"""
EzNutri MLOps — Evaluation
============================
Loads the latest model_vN.keras, runs full evaluation on the held-out test split.
Outputs: accuracy, top-3 accuracy, per-class F1, confusion matrix PNG.

Usage:
  python src/evaluate.py [--version N]
"""

import argparse
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_DIR, MODELS_DIR, LOGS_DIR, IMAGE_SIZE, BATCH_SIZE, TEST_SPLIT,
    EXPERIMENT_NAME, MLFLOW_TRACKING,
)
from src.utils import (
    get_latest_model_path, get_class_names, save_json,
    timestamp, print_header, print_ok, print_warn, print_fail,
)

parser = argparse.ArgumentParser()
parser.add_argument("--version", type=int, default=None, help="Specific model version to evaluate")
parser.add_argument("--no-mlflow", action="store_true")
args = parser.parse_args()

USE_MLFLOW = not args.no_mlflow
if USE_MLFLOW:
    try:
        import mlflow
        mlflow.set_tracking_uri(MLFLOW_TRACKING)
        mlflow.set_experiment(EXPERIMENT_NAME)
    except ImportError:
        USE_MLFLOW = False

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

print_header("EzNutri MLOps — Evaluation")

# ── Find model ────────────────────────────────────────────────────────────────
if args.version:
    model_path = os.path.join(MODELS_DIR, f"model_v{args.version}.keras")
    if not os.path.exists(model_path):
        print_fail(f"model_v{args.version}.keras not found in {MODELS_DIR}")
        sys.exit(1)
else:
    model_path = get_latest_model_path(MODELS_DIR)
    if not model_path:
        print_fail(f"No model found in {MODELS_DIR}. Run train.py first.")
        sys.exit(1)

import re
ver_match = re.search(r"model_v(\d+)\.keras", model_path)
version   = int(ver_match.group(1)) if ver_match else 0
print_ok(f"Evaluating model_v{version}: {model_path}")

# ── Load model + data ─────────────────────────────────────────────────────────
model       = tf.keras.models.load_model(model_path)
class_names = get_class_names(DATASET_DIR)
num_classes = len(class_names)
print_ok(f"Classes ({num_classes}): {class_names}")

datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=TEST_SPLIT,
)
test_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    classes=class_names,
)
print_ok(f"Test samples: {test_gen.samples}")

# ── Run evaluation ────────────────────────────────────────────────────────────
print_header("Running Inference")
y_pred_probs = model.predict(test_gen, verbose=1)
y_pred       = np.argmax(y_pred_probs, axis=1)
y_true       = test_gen.classes

# Top-1 accuracy
top1_acc = float(np.mean(y_pred == y_true))

# Top-3 accuracy
top3_correct = 0
for i, probs in enumerate(y_pred_probs):
    top3_idx = np.argsort(probs)[-3:]
    if y_true[i] in top3_idx:
        top3_correct += 1
top3_acc = top3_correct / len(y_true)

print_ok(f"Top-1 accuracy : {top1_acc:.4f}")
print_ok(f"Top-3 accuracy : {top3_acc:.4f}")

# Per-class report
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
print("\nPer-class F1 scores:")
for cls, metrics in report.items():
    if isinstance(metrics, dict):
        print(f"  {cls:25s} f1={metrics['f1-score']:.3f}  support={int(metrics['support'])}")

# ── Confusion matrix ──────────────────────────────────────────────────────────
run_ts  = timestamp()
cm      = confusion_matrix(y_true, y_pred)
fig, ax = plt.subplots(figsize=(max(8, num_classes), max(6, num_classes - 2)))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("True")
ax.set_title(f"EzNutri model_v{version} — Confusion Matrix")
plt.tight_layout()
cm_path = os.path.join(LOGS_DIR, f"confusion_v{version}_{run_ts}.png")
plt.savefig(cm_path, dpi=120)
plt.close()
print_ok(f"Confusion matrix → {cm_path}")

# ── Save eval log ─────────────────────────────────────────────────────────────
eval_log = {
    "eval_timestamp":  run_ts,
    "model_version":   version,
    "model_path":      model_path,
    "test_samples":    int(test_gen.samples),
    "num_classes":     num_classes,
    "class_names":     class_names,
    "top1_accuracy":   top1_acc,
    "top3_accuracy":   top3_acc,
    "confusion_matrix_path": cm_path,
    "per_class_report": {
        k: v for k, v in report.items()
        if isinstance(v, dict)
    },
}
log_path = os.path.join(LOGS_DIR, f"eval_v{version}_{run_ts}.json")
save_json(log_path, eval_log)
print_ok(f"Eval log → {log_path}")

if USE_MLFLOW:
    with mlflow.start_run(run_name=f"eval_v{version}_{run_ts}"):
        mlflow.log_metrics({"top1_accuracy": top1_acc, "top3_accuracy": top3_acc})
        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(log_path)

print_header("Evaluation Complete")
print(f"  model_v{version}  top1={top1_acc:.4f}  top3={top3_acc:.4f}")
print(f"\n  Run: python src/promote.py  to check promotion gate")
