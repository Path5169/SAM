<#
.SYNOPSIS
    SAM Local QLoRA Fine-Tuning Pipeline Master Launcher.
.DESCRIPTION
    Automates and standardizes execution of the 100% local SAM language model
    fine-tuning workflow on Windows 11 with an NVIDIA RTX 4050 Laptop GPU (6GB VRAM).
.PARAMETER Step
    Pipeline step to execute: 'all', 'check', 'build_data', 'validate_data',
    'eval_baseline', 'train', 'eval_adapter', 'compare', 'integrate'.
.EXAMPLE
    .\run_pipeline.ps1 -Step check
    .\run_pipeline.ps1 -Step train -MaxSteps 60
    .\run_pipeline.ps1 -Step all
#>
param(
    [ValidateSet('all', 'check', 'build_data', 'validate_data', 'eval_baseline', 'train', 'eval_adapter', 'compare', 'integrate')]
    [string]$Step = 'all',
    [int]$MaxSteps = 60,
    [switch]$Resume
)

$ErrorActionPreference = 'Stop'
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPython = Join-Path $ScriptDir ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Error "Virtual environment not found at: $VenvPython`nPlease ensure Phase 1 isolated venv is created."
    exit 1
}

# Ensure Hugging Face symlink warnings are suppressed on Windows
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Run-Step([string]$Name, [string]$Command) {
    Write-Host "`n========================================================" -ForegroundColor Cyan
    Write-Host " [SAM PIPELINE] $Name" -ForegroundColor Cyan
    Write-Host " Command: $Command" -ForegroundColor DarkGray
    Write-Host "========================================================`n" -ForegroundColor Cyan
    Invoke-Expression $Command
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Step '$Name' failed with exit code $LASTEXITCODE"
        exit $LASTEXITCODE
    }
}

Write-Host "********************************************************" -ForegroundColor Green
Write-Host " SAM LOCAL QLoRA FINE-TUNING PIPELINE" -ForegroundColor Green
Write-Host " Hardware: NVIDIA RTX 4050 Laptop GPU (6GB VRAM) | Windows 11" -ForegroundColor Green
Write-Host " Target Step: $Step" -ForegroundColor Green
Write-Host "********************************************************" -ForegroundColor Green

if ($Step -eq 'check' -or $Step -eq 'all') {
    Run-Step "1. Environment & Hardware Pre-flight" "& '$VenvPython' '$ScriptDir\scripts\check_environment.py'"
}

if ($Step -eq 'build_data') {
    Run-Step "2. Dataset Construction" "& '$VenvPython' '$ScriptDir\scripts\build_dataset.py'"
}

if ($Step -eq 'validate_data' -or $Step -eq 'all') {
    Run-Step "3. Dataset Validation & Provenance Check" "& '$VenvPython' '$ScriptDir\scripts\validate_dataset.py'"
}

if ($Step -eq 'eval_baseline') {
    Run-Step "4. Deterministic Baseline Model Evaluation" "& '$VenvPython' '$ScriptDir\scripts\evaluate_model.py' --backend ollama --model qwen2.5:7b --test_file '$ScriptDir\data\evaluation_suite.jsonl' --output_file '$ScriptDir\reports\baseline_evaluation_results.json' --max_samples 20"
}

if ($Step -eq 'train' -or $Step -eq 'all') {
    $TrainCmd = "& '$VenvPython' '$ScriptDir\scripts\train_qlora.py' --config '$ScriptDir\configs\qlora_pilot_config.json' --max_steps $MaxSteps"
    if ($Resume) { $TrainCmd += " --resume" }
    Run-Step "5. Local QLoRA Training Loop" $TrainCmd
}

if ($Step -eq 'eval_adapter' -or $Step -eq 'all') {
    Run-Step "6. Fine-Tuned Adapter Deterministic Evaluation" "& '$VenvPython' '$ScriptDir\scripts\evaluate_model.py' --backend peft_hf --model Qwen/Qwen2.5-7B-Instruct --adapter '$ScriptDir\adapters\sam_qlora_7b' --test_file '$ScriptDir\data\evaluation_suite.jsonl' --output_file '$ScriptDir\reports\fine_tuned_evaluation_results.json' --max_samples 20"
}

if ($Step -eq 'compare' -or $Step -eq 'all') {
    Run-Step "7. Baseline vs. Fine-Tuned Comparison Report" "& '$VenvPython' '$ScriptDir\scripts\compare_results.py' --baseline '$ScriptDir\reports\baseline_evaluation_results.json' --finetuned '$ScriptDir\reports\fine_tuned_evaluation_results.json' --output '$ScriptDir\reports\base_versus_adapter_comparison.md'"
}

if ($Step -eq 'integrate' -or $Step -eq 'all') {
    Run-Step "8. SAM Model Gateway Integration Verification" "& '$VenvPython' '$ScriptDir\scripts\test_gateway_integration.py'"
}

Write-Host "`n Pipeline execution finished successfully!`n" -ForegroundColor Green
