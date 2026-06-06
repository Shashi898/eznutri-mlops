"""
EzNutri MLOps — Incremental Training
=====================================
Scans dataset/ for class folders, loads the latest model_vN.keras and fine-tunes it.
If no previous model exists, builds fresh EfficientNetV2S from ImageNet weights.

Two-phase training:
  Phase 1 — Warmup: freeze base model, train classification head only (fast)
  Phase 2 — Fine-tune: unfreeze top N layers, train entire network at low LR

Outputs:
  models/versions/model_vN.keras    — versioned saved model
  models/versions/class_names.json  — class name list for this version
  logs/run_{timestamp}.json         — training metrics + metadata

Usage:
  python src/train.py [--no-mlflow]
"""

import argparse
import json
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_DIR, MODELS_DIR, LOGS_DIR, IMAGE_SIZE, BATCH_SIZE, TEST_SPLIT,
    WARMUP_EPOCHS, WARMUP_LR, FINETUNE_EPOCHS, FINETUNE_LR, FINETUNE_UNFREEZE,
    EXPERIMENT_NAME, MLFLOW_TRACKING,
)
from src.utils import (
    get_latest_model_path, get_next_version, get_class_names,
    save_json, timestamp, print_header, print_ok, print_warn, print_fail,
)

parser = argparse.ArgumentParser()
parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow logging")
args = parser.parse_args()

USE_MLFLOW = not args.no_mlflow
if USE_MLFLOW:
    try:
        import mlflow
        import mlflow.keras
        mlflow.set_tracking_uri(MLFLOW_TRACKING)
        mlflow.set_experiment(EXPERIMENT_NAME)
    except ImportError:
        print_warn("mlflow not installed — running without MLflow")
        USE_MLFLOW = False

import tensorflow as tf
import numpy as np

print_header("EzNutri MLOps — Training")

# ── Validate dataset ──────────────────────────────────────────────────────────
class_names = get_class_names(DATASET_DIR)
if len(class_names) < 2:
    print_fail(f"Need at least 2 class folders in {DATASET_DIR}. Found: {class_names}")
    sys.exit(1)

num_classes = len(class_names)
print_ok(f"Found {num_classes} classes: {class_names}")

# ── Build data generators ─────────────────────────────────────────────────────
print_header("Loading Dataset")

datagen = tf.keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0 / 255.0,
    validation_split=TEST_SPLIT,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.15,
    brightness_range=[0.8, 1.2],
    fill_mode="nearest",
)

train_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    classes=class_names,
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    classes=class_names,
)

print_ok(f"Train samples: {train_gen.samples}")
print_ok(f"Val   samples: {val_gen.samples}")

# ── Load or build model ───────────────────────────────────────────────────────
print_header("Model Setup")

latest_model = get_latest_model_path(MODELS_DIR)

if latest_model:
    print_ok(f"Loading existing model for incremental training: {os.path.basename(latest_model)}")
    model = tf.keras.models.load_model(latest_model)

    # Replace classifier head if number of classes changed
    if model.output_shape[-1] != num_classes:
        print_warn(f"Class count changed ({model.output_shape[-1]} → {num_classes}). Replacing head.")
        base   = model.layers[-3].output  # GlobalAveragePooling2D output
        x      = tf.keras.layers.Dropout(0.3)(base)
        output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
        model  = tf.keras.Model(inputs=model.input, outputs=output)

    # Freeze base for warmup
    for layer in model.layers[:-3]:
        layer.trainable = False
    is_incremental = True
else:
    print_ok("No existing model found — building fresh EfficientNetV2S from ImageNet")
    base = tf.keras.applications.EfficientNetV2S(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
        pooling="avg",
    )
    base.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    x      = base(inputs, training=False)
    x      = tf.keras.layers.Dropout(0.3)(x)
    output = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model  = tf.keras.Model(inputs=inputs, outputs=output)
    is_incremental = False

print_ok(f"Incremental: {is_incremental} | Trainable params: {model.count_params():,}")

# ── Training ──────────────────────────────────────────────────────────────────
run_ts      = timestamp()
next_ver    = get_next_version(MODELS_DIR)
output_path = os.path.join(MODELS_DIR, f"model_v{next_ver}.keras")
classes_out = os.path.join(MODELS_DIR, f"class_names_v{next_ver}.json")

callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
]

history_all: dict = {}

with (mlflow.start_run(run_name=f"train_v{next_ver}_{run_ts}") if USE_MLFLOW else __import__("contextlib").nullcontext()):
    if USE_MLFLOW:
        mlflow.log_params({
            "version": next_ver, "incremental": is_incremental,
            "num_classes": num_classes, "image_size": IMAGE_SIZE,
            "batch_size": BATCH_SIZE, "warmup_epochs": WARMUP_EPOCHS,
            "finetune_epochs": FINETUNE_EPOCHS,
        })

    # Phase 1 — Warmup
    print_header(f"Phase 1: Warmup ({WARMUP_EPOCHS} epochs, LR={WARMUP_LR})")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(WARMUP_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = model.fit(train_gen, validation_data=val_gen, epochs=WARMUP_EPOCHS, callbacks=callbacks)
    history_all["warmup"] = {k: [float(v) for v in vs] for k, vs in h1.history.items()}
    best_warmup_acc = max(h1.history.get("val_accuracy", [0]))
    print_ok(f"Warmup best val_accuracy: {best_warmup_acc:.4f}")

    # Phase 2 — Fine-tune
    print_header(f"Phase 2: Fine-tune (top {FINETUNE_UNFREEZE} layers, LR={FINETUNE_LR})")
    for layer in model.layers:
        layer.trainable = True
    # Re-freeze all but last N layers of base model
    base_layers = [l for l in model.layers if not isinstance(l, (
        tf.keras.layers.Dropout, tf.keras.layers.Dense, tf.keras.layers.InputLayer
    ))]
    for layer in base_layers[:-FINETUNE_UNFREEZE]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(FINETUNE_LR),
        loss="categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3_accuracy")],
    )
    h2 = model.fit(train_gen, validation_data=val_gen, epochs=FINETUNE_EPOCHS, callbacks=callbacks)
    history_all["finetune"] = {k: [float(v) for v in vs] for k, vs in h2.history.items()}

    final_acc  = max(h2.history.get("val_accuracy", [0]))
    final_top3 = max(h2.history.get("val_top3_accuracy", [0]))
    print_ok(f"Fine-tune best val_accuracy: {final_acc:.4f}")
    print_ok(f"Fine-tune best top3_accuracy: {final_top3:.4f}")

    # Save model + class names
    model.save(output_path)
    with open(classes_out, "w") as f:
        json.dump(class_names, f, indent=2)
    print_ok(f"Saved model → {output_path}")
    print_ok(f"Saved class names → {classes_out}")

    if USE_MLFLOW:
        mlflow.log_metrics({"val_accuracy": final_acc, "val_top3_accuracy": final_top3})
        mlflow.keras.log_model(model, artifact_path=f"model_v{next_ver}")

# ── Save run log ──────────────────────────────────────────────────────────────
run_log = {
    "run_timestamp":   run_ts,
    "model_version":   next_ver,
    "model_path":      output_path,
    "class_names":     class_names,
    "num_classes":     num_classes,
    "incremental":     is_incremental,
    "train_samples":   train_gen.samples,
    "val_samples":     val_gen.samples,
    "val_accuracy":    final_acc,
    "val_top3_accuracy": final_top3,
    "warmup_epochs":   WARMUP_EPOCHS,
    "finetune_epochs": FINETUNE_EPOCHS,
    "history":         history_all,
}
log_path = os.path.join(LOGS_DIR, f"run_{run_ts}.json")
save_json(log_path, run_log)
print_ok(f"Run log → {log_path}")

print_header("Training Complete")
print(f"  Model version : v{next_ver}")
print(f"  val_accuracy  : {final_acc:.4f}  (gate: >= {0.70})")
print(f"  val_top3      : {final_top3:.4f}  (gate: >= {0.85})")
print(f"\n  Run: python src/evaluate.py  →  then  python src/promote.py")
