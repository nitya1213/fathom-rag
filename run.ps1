<#
.SYNOPSIS
    Starts the FastAPI backend (port 8000) and the Streamlit UI (port 8501). Ctrl+C stops both.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File .\run.ps1
    powershell -ExecutionPolicy Bypass -File .\run.ps1 -ApiOnly
#>
param(
    [switch]$ApiOnly,
    [switch]$NoBrowser,
    [int]$ApiPort = 8000,
    [int]$UiPort = 8501
)

$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = '1'
# 127.0.0.1, not localhost: Windows resolves localhost to ::1 first and uvicorn listens on IPv4 only.
$apiUrl = "http://127.0.0.1:$ApiPort"
$env:API_BASE_URL = $apiUrl
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'

if (-not (Test-Path $python)) {
    Write-Host 'No .venv found. Run setup first:  powershell -ExecutionPolicy Bypass -File .\setup.ps1' -ForegroundColor Yellow
    exit 1
}
if (Get-NetTCPConnection -LocalPort $ApiPort -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Port $ApiPort is already in use (is the API already running?)." -ForegroundColor Yellow
    exit 1
}

New-Item -ItemType Directory -Force logs | Out-Null
Write-Host "Starting API on $apiUrl (log: logs\api.log) ..."
$api = Start-Process $python -ArgumentList '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1', '--port', $ApiPort `
    -RedirectStandardOutput logs\api.log -RedirectStandardError logs\api.err.log -NoNewWindow -PassThru

try {
    # Model warm-up takes a few seconds on first start.
    $ready = $false
    for ($i = 0; $i -lt 90 -and -not $api.HasExited; $i++) {
        try { Invoke-RestMethod "$apiUrl/health" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if (-not $ready) {
        Write-Host 'API did not start. Last log lines:' -ForegroundColor Red
        Get-Content logs\api.err.log -Tail 20
        exit 1
    }
    Write-Host "API ready  -> $apiUrl/docs" -ForegroundColor Green

    if ($ApiOnly) {
        Write-Host 'Press Ctrl+C to stop.'
        Wait-Process -Id $api.Id
    } else {
        $ui = Start-Process $python -ArgumentList '-m', 'streamlit', 'run', 'frontend\streamlit_app.py', `
            '--server.port', $UiPort -NoNewWindow -PassThru
        $uiUrl = "http://127.0.0.1:$UiPort"
        for ($i = 0; $i -lt 60 -and -not $ui.HasExited; $i++) {
            try { Invoke-WebRequest "$uiUrl/_stcore/health" -UseBasicParsing -TimeoutSec 2 | Out-Null; break }
            catch { Start-Sleep -Seconds 1 }
        }
        Write-Host "UI ready   -> $uiUrl   (Ctrl+C stops both)" -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $uiUrl }
        Wait-Process -Id $ui.Id
    }
} finally {
    foreach ($proc in @($api, $ui)) {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    }
}
