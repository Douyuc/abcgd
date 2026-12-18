<#
.SYNOPSIS
    Launch two strictly independent Windows OS processes for Guandan competition (Route A: DanKS V3 PyTorch).

.USAGE
    .\scripts\start_danks_two_instances.ps1 -ModelPath "checkpoints\top10_selector_v3_online.pt"
    .\scripts\start_danks_two_instances.ps1 -ModelPath "danks:D:\DanKS-Train\checkpoints\top10_selector_v3_online.pt" -Device "cuda:0"
#>
param(
    [string]$ModelPath = "checkpoints\top10_selector_v3_online.pt",
    [string]$Device = "cuda",
    [int]$PortA = 8001,
    [int]$PortB = 8000
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

$CleanModelPath = $ModelPath -replace '^danks:', ''
if (-not (Test-Path $CleanModelPath)) {
    throw "DanKS checkpoint not found: $CleanModelPath"
}

$PythonExe = (Get-Command python).Source
$env:DANKS_DEVICE = $Device

Write-Host "Starting two independent DanKS V3 processes (Device=$Device, Model=$ModelPath)..." -ForegroundColor Cyan

$ProcA = Start-Process -FilePath $PythonExe -PassThru -WindowStyle Minimized `
    -ArgumentList "scripts\run_instance.py", "--port", "$PortA", "--name", "guandan-a", "--model", "danks:$CleanModelPath"

$ProcB = Start-Process -FilePath $PythonExe -PassThru -WindowStyle Minimized `
    -ArgumentList "scripts\run_instance.py", "--port", "$PortB", "--name", "guandan-b", "--model", "danks:$CleanModelPath"

Write-Host "Launched Instance A PID=$($ProcA.Id) on :$PortA | Instance B PID=$($ProcB.Id) on :$PortB"
Start-Sleep -Seconds 4

foreach ($p in @($PortB, $PortA)) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$p/health" -TimeoutSec 5
        Write-Host ("Port {0} Health: {1}" -f $p, ($resp | ConvertTo-Json -Compress)) -ForegroundColor Green
    }
    catch {
        Write-Warning "Port $p health check failed: $_"
    }
}

Write-Host ""
Write-Host "To stop both instances later: Stop-Process -Id $($ProcA.Id), $($ProcB.Id)" -ForegroundColor Yellow
