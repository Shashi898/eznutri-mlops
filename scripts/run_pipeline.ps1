# EzNutri MLOps — One-Click Full Pipeline
# Usage: cd E:\eznutri-mlops && .\scripts\run_pipeline.ps1

param (
    [switch]$NoMlflow,
    [switch]$ForcePromote,
    [int]$Version = 0
)

$root = "E:\eznutri-mlops"
Set-Location $root

$python = "python"

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  EzNutri MLOps Pipeline" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Validate dataset exists
$datasetDir = "$root\dataset"
$classes = Get-ChildItem $datasetDir -Directory -ErrorAction SilentlyContinue
if ($null -eq $classes -or $classes.Count -lt 2) {
    Write-Host "ERROR: Need at least 2 class folders in $datasetDir" -ForegroundColor Red
    Write-Host "Create folders like: $datasetDir\biryani\  $datasetDir\dal\  etc." -ForegroundColor Yellow
    exit 1
}
Write-Host "  Dataset: $($classes.Count) classes found" -ForegroundColor Green

# Step 1: Train
Write-Host ""
Write-Host "Step 1/4: Training..." -ForegroundColor Yellow
$mlflowFlag = if ($NoMlflow) { "--no-mlflow" } else { "" }
& $python src/train.py $mlflowFlag
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAILED: Training failed" -ForegroundColor Red
    exit 1
}
Write-Host "  Training complete" -ForegroundColor Green

# Step 2: Evaluate
Write-Host ""
Write-Host "Step 2/4: Evaluating..." -ForegroundColor Yellow
& $python src/evaluate.py $mlflowFlag
if ($LASTEXITCODE -ne 0) {
    Write-Host "FAILED: Evaluation failed" -ForegroundColor Red
    exit 1
}
Write-Host "  Evaluation complete" -ForegroundColor Green

# Step 3: Promotion gate
Write-Host ""
Write-Host "Step 3/4: Running promotion gate..." -ForegroundColor Yellow
$forceFlag = if ($ForcePromote) { "--force" } else { "" }
& $python src/promote.py $forceFlag
if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "  Model did not pass promotion gate." -ForegroundColor Yellow
    Write-Host "  Add more training data and re-run the pipeline." -ForegroundColor Yellow
    Write-Host "  See logs\ for details." -ForegroundColor White
    exit 1
}
Write-Host "  Promotion gate passed" -ForegroundColor Green

# Step 4: TFLite export (called by promote.py automatically, this is confirmation)
Write-Host ""
Write-Host "Step 4/4: TFLite export..." -ForegroundColor Yellow
& $python src/export_tflite.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "  TFLite export failed (non-critical)" -ForegroundColor Yellow
} else {
    Write-Host "  TFLite export complete" -ForegroundColor Green
}

Write-Host ""
Write-Host "========================================" -ForegroundColor Green
Write-Host "  Pipeline Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Green
Write-Host ""
Write-Host "  New model is now in:" -ForegroundColor White
Write-Host "    D:\project\eznutri\server\models\primary\" -ForegroundColor Cyan
Write-Host "    D:\project\eznutri\server\models\tflite\" -ForegroundColor Cyan
Write-Host ""
Write-Host "  Restart backend servers to load new model:" -ForegroundColor White
Write-Host "    cd D:\project\eznutri\server && .\start_both.ps1" -ForegroundColor Yellow
Write-Host ""
Write-Host "  View MLflow results:" -ForegroundColor White
Write-Host "    mlflow ui --port 5500 --backend-store-uri E:\eznutri-mlops\mlflow_runs" -ForegroundColor Yellow
Write-Host ""
