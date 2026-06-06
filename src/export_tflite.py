"""
EzNutri MLOps — TFLite Export
================================
Converts a .keras model to optimised .tflite for in-app use (free users).
Applies float16 quantization to reduce size while preserving accuracy.

Output:
  server/models/tflite/model_vN.tflite
  server/models/tflite/class_names.json

Usage:
  python src/export_tflite.py [--version N]
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MODELS_DIR, SERVER_TFLITE, TFLITE_OPTIMIZATION,
)
from src.utils import (
    get_latest_model_path, print_header, print_ok, print_warn, print_fail,
    timestamp,
)

parser = argparse.ArgumentParser()
parser.add_argument("--version", type=int, default=None)
args = parser.parse_args()

print_header("EzNutri MLOps — TFLite Export")

import tensorflow as tf
import re

# ── Find model ────────────────────────────────────────────────────────────────
if args.version:
    model_path = os.path.join(MODELS_DIR, f"model_v{args.version}.keras")
else:
    model_path = get_latest_model_path(MODELS_DIR)

if not model_path or not os.path.exists(model_path):
    print_fail(f"Model not found: {model_path}")
    sys.exit(1)

ver_match = re.search(r"model_v(\d+)\.keras", model_path)
version   = int(ver_match.group(1)) if ver_match else 0
print_ok(f"Converting model_v{version}: {model_path}")

# ── Load and convert ──────────────────────────────────────────────────────────
model     = tf.keras.models.load_model(model_path)
converter = tf.lite.TFLiteConverter.from_keras_model(model)

if TFLITE_OPTIMIZATION == "float16":
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    print_ok("Optimization: float16 quantization")
elif TFLITE_OPTIMIZATION == "dynamic":
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    print_ok("Optimization: dynamic range quantization")
else:
    print_ok("Optimization: none (full float32)")

tflite_model = converter.convert()

# ── Save outputs ──────────────────────────────────────────────────────────────
os.makedirs(SERVER_TFLITE, exist_ok=True)

tflite_path = os.path.join(SERVER_TFLITE, f"model_v{version}.tflite")
with open(tflite_path, "wb") as f:
    f.write(tflite_model)

size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
print_ok(f"TFLite saved → {tflite_path}  ({size_mb:.1f} MB)")

# Copy class names
classes_src = os.path.join(MODELS_DIR, f"class_names_v{version}.json")
classes_dst = os.path.join(SERVER_TFLITE, "class_names.json")
if os.path.exists(classes_src):
    import shutil
    shutil.copy2(classes_src, classes_dst)
    print_ok(f"Class names → {classes_dst}")
else:
    print_warn("class_names.json not found for this version")

print_header("TFLite Export Complete")
print(f"  Output : {tflite_path}")
print(f"  Size   : {size_mb:.1f} MB")
print(f"\n  Next: copy the .tflite file into the Flutter app assets/ for free-user inference")
