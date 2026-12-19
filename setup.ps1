<#
.SYNOPSIS
    One-time setup on Windows: Python 3.11 venv, CPU-only PyTorch, pinned dependencies, sample index.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\setup.ps1
    powershell -ExecutionPolicy Bypass -File .\setup.ps1 -SkipIngest
#>
param(
    [switch]$SkipIngest  # skip indexing the sample documents (and the ~100 MB model download)
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'

function Invoke-Step([string]$Message, [scriptblock]$Action) {
    Write-Host "`n==> $Message" -ForegroundColor Cyan
    & $Action
    if ($LASTEXITCODE -ne 0) { throw "Step failed: $Message (exit code $LASTEXITCODE)" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "uv is required (it also installs Python 3.11 for you). Install it with:" -ForegroundColor Yellow
    Write-Host "    winget install --id astral-sh.uv -e"
    Write-Host "then open a new terminal and run this script again."
    exit 1
}

Invoke-Step 'Creating .venv with Python 3.11 (downloaded by uv if missing)' {
    uv venv .venv --python 3.11 --allow-existing
}
Invoke-Step 'Installing CPU-only PyTorch (~200 MB)' {
    uv pip install --python .venv torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
}
Invoke-Step 'Installing pinned dependencies from requirements.lock' {
    uv pip install --python .venv -r requirements.lock
}

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "`nCreated .env from .env.example (no API key needed; edit it to enable an LLM)."
}

if (-not $SkipIngest) {
    Invoke-Step 'Indexing sample documents (first run downloads two small models)' {
        .\.venv\Scripts\python.exe scripts\ingest_documents.py
    }
}

Write-Host "`nSetup complete. Start the app with:" -ForegroundColor Green
Write-Host "    powershell -ExecutionPolicy Bypass -File .\run.ps1"
