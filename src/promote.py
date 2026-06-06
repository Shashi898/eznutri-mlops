"""
EzNutri MLOps — Promotion Gate
================================
Checks whether the latest evaluated model qualifies for production deployment.

Gate rules (from config.py):
  1. top1_accuracy >= MIN_ACCURACY (0.70)
  2. top3_accuracy >= MIN_TOP3 (0.85)
  3. If MUST_BEAT_PROD=True: must beat current production top1_accuracy

On promotion:
  1. Current server/models/primary/ → server/models/backup/ (old primary becomes backup)
  2. New model + class_names.json → server/models/primary/
  3. production_record.json updated
  4. Call export_tflite.py to generate TFLite version

Usage:
  python src/promote.py [--version N] [--force]
"""

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    MODELS_DIR, LOGS_DIR, CURRENT_DIR,
    SERVER_PRIMARY, SERVER_BACKUP, SERVER_TFLITE,
    MIN_ACCURACY, MIN_TOP3, MUST_BEAT_PROD, PRODUCTION_RECORD,
)
from src.utils import (
    get_latest_model_path, save_json, load_json, timestamp,
    print_header, print_ok, print_warn, print_fail,
)

parser = argparse.ArgumentParser()
parser.add_argument("--version", type=int, default=None, help="Specific version to promote")
parser.add_argument("--force",   action="store_true",    help="Skip gate checks and force promote")
args = parser.parse_args()

print_header("EzNutri MLOps — Promotion Gate")

# ── Find latest eval log ──────────────────────────────────────────────────────
if args.version:
    pattern  = os.path.join(LOGS_DIR, f"eval_v{args.version}_*.json")
else:
    pattern  = os.path.join(LOGS_DIR, "eval_v*.json")

eval_logs = sorted(glob.glob(pattern))
if not eval_logs:
    print_fail("No evaluation logs found. Run evaluate.py first.")
    sys.exit(1)

latest_eval = load_json(eval_logs[-1])
version     = latest_eval.get("model_version", 0)
top1        = latest_eval.get("top1_accuracy",  0.0)
top3        = latest_eval.get("top3_accuracy",  0.0)
model_path  = latest_eval.get("model_path", "")

print_ok(f"Candidate: model_v{version}")
print(f"  top1_accuracy : {top1:.4f}  (gate: >= {MIN_ACCURACY})")
print(f"  top3_accuracy : {top3:.4f}  (gate: >= {MIN_TOP3})")

# ── Read current production record ────────────────────────────────────────────
prod_record  = load_json(PRODUCTION_RECORD)
prod_top1    = prod_record.get("top1_accuracy", 0.0)
prod_version = prod_record.get("model_version", "none")
print(f"  Production    : model_v{prod_version}  top1={prod_top1:.4f}")

# ── Gate checks ───────────────────────────────────────────────────────────────
passed = True
reasons: list[str] = []

if not args.force:
    if top1 < MIN_ACCURACY:
        passed = False
        reasons.append(f"top1_accuracy {top1:.4f} < {MIN_ACCURACY} threshold")
    if top3 < MIN_TOP3:
        passed = False
        reasons.append(f"top3_accuracy {top3:.4f} < {MIN_TOP3} threshold")
    if MUST_BEAT_PROD and top1 <= prod_top1:
        passed = False
        reasons.append(f"top1 {top1:.4f} does not beat production {prod_top1:.4f}")

if not passed:
    print_header("PROMOTION REJECTED")
    for r in reasons:
        print_fail(r)
    print(f"\n  Model v{version} does NOT qualify for production.")
    print("  Continue collecting data and re-run the pipeline.")
    sys.exit(1)

print_ok("All gate checks passed ✓")
if args.force:
    print_warn("--force flag used — gate checks bypassed")

# ── Find model + class names ──────────────────────────────────────────────────
if not os.path.exists(model_path):
    print_fail(f"Model file not found: {model_path}")
    sys.exit(1)

classes_path = os.path.join(MODELS_DIR, f"class_names_v{version}.json")
if not os.path.exists(classes_path):
    # Try generic name
    classes_path = model_path.replace(".keras", "_class_names.json")
if not os.path.exists(classes_path):
    print_warn("class_names.json not found — server will use fallback class list")
    classes_path = None

# ── Promote ───────────────────────────────────────────────────────────────────
print_header("Promoting Model")

# Step 1: Current primary → backup
primary_model   = os.path.join(SERVER_PRIMARY, "model_v3.keras")   # always named v3 in primary
primary_classes = os.path.join(SERVER_PRIMARY, "class_names.json")
backup_model    = os.path.join(SERVER_BACKUP,  "model_v2.keras")
backup_classes  = os.path.join(SERVER_BACKUP,  "class_names.json")

if os.path.exists(primary_model):
    shutil.copy2(primary_model,   backup_model)
    print_ok(f"Moved primary → backup: {backup_model}")
if os.path.exists(primary_classes):
    shutil.copy2(primary_classes, backup_classes)
    print_ok(f"Moved primary classes → backup")

# Step 2: New model → primary
shutil.copy2(model_path, primary_model)
print_ok(f"Promoted model_v{version} → {primary_model}")
if classes_path:
    shutil.copy2(classes_path, primary_classes)
    print_ok(f"Promoted class names → {primary_classes}")

# Step 3: Copy to current/
current_model = os.path.join(CURRENT_DIR, f"model_v{version}.keras")
shutil.copy2(model_path, current_model)
if classes_path:
    shutil.copy2(classes_path, os.path.join(CURRENT_DIR, "class_names.json"))

# Step 4: Update production record
run_ts = timestamp()
new_record = {
    "model_version":    version,
    "top1_accuracy":    top1,
    "top3_accuracy":    top3,
    "promoted_at":      run_ts,
    "model_path":       primary_model,
    "previous_version": prod_version,
    "previous_top1":    prod_top1,
}
save_json(PRODUCTION_RECORD, new_record)
print_ok(f"Production record updated → {PRODUCTION_RECORD}")

# Step 5: Export TFLite
print_header("Exporting TFLite")
tflite_result = subprocess.run(
    [sys.executable, "src/export_tflite.py", "--version", str(version)],
    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
)
if tflite_result.returncode != 0:
    print_warn("TFLite export failed — server model promoted, but in-app TFLite not updated")
else:
    print_ok("TFLite export complete")

print_header("Promotion Complete ✓")
print(f"  model_v{version} is now in production")
print(f"  Primary : {primary_model}")
print(f"  Backup  : {backup_model}  (previous production)")
print(f"\n  Restart server to load new model:")
print(f"    cd D:\\project\\eznutri\\server && .\\start_both.ps1")
