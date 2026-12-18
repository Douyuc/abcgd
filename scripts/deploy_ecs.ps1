<#
.SYNOPSIS
    Deploy guandan-ai (including trained q_net_best.json) directly from Windows to Alibaba Cloud ECS.

.USAGE
    .\scripts\deploy_ecs.ps1
    .\scripts\deploy_ecs.ps1 -KeyPath "C:\Users\YourName\.ssh\guandan_ecs.pem"
    .\scripts\deploy_ecs.ps1 -SkipTests
#>
param(
    [string]$EcsHost = "root@101.201.238.219",
    [string]$EcsDir  = "/opt/guandan-ai",
    [string]$KeyPath = $(if ($env:ECS_KEY_PATH) { $env:ECS_KEY_PATH } else { "$env:USERPROFILE\.ssh\guandan_ecs.pem" }),
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RootDir

if (-not (Test-Path "guandan_ai\models\q_net_best.json")) {
    throw "Model file not found: guandan_ai\models\q_net_best.json"
}

if (-not (Test-Path $KeyPath)) {
    throw "SSH key not found at: $KeyPath`nCopy your .pem key there (or pass -KeyPath 'C:\path\to\key.pem')."
}

if (-not $SkipTests) {
    Write-Host "=== [1/3] Running Local Unit Tests ===" -ForegroundColor Cyan
    python -m unittest discover -s tests
    if ($LASTEXITCODE -ne 0) { throw "Local unit tests failed!" }
}

$TarLocal = Join-Path $env:TEMP ("guandan-ai-" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".tar.gz")

try {
    Write-Host ""
    Write-Host "=== [2/3] Packing & Uploading to $EcsHost ===" -ForegroundColor Cyan
    tar -czf $TarLocal `
        --exclude="__pycache__" `
        --exclude="*.pyc" `
        --exclude=".DS_Store" `
        --exclude="guandan_ai/models/q_net_bc*.json" `
        --exclude="guandan_ai/models/q_net_mlp*.json" `
        guandan_ai scripts tests
    if ($LASTEXITCODE -ne 0) { throw "tar failed!" }

    scp -i $KeyPath -o StrictHostKeyChecking=accept-new $TarLocal "${EcsHost}:/tmp/guandan-ai.tar.gz"
    if ($LASTEXITCODE -ne 0) { throw "scp upload failed!" }

    Write-Host ""
    Write-Host "=== [3/3] Remote Extract, Unit Test, Restart & Health Check ===" -ForegroundColor Cyan
    $RemoteCmd = "set -euo pipefail; mkdir -p $EcsDir; tar -xzf /tmp/guandan-ai.tar.gz -C $EcsDir; rm -f /tmp/guandan-ai.tar.gz; cd $EcsDir; python3 -m unittest discover -s tests; systemctl restart guandan-a guandan-b; sleep 1; echo -n 'Port 8000 (guandan-b): '; curl -fsS http://127.0.0.1:8000/health; echo ''; echo -n 'Port 8001 (guandan-a): '; curl -fsS http://127.0.0.1:8001/health; echo ''"
    ssh -i $KeyPath -o StrictHostKeyChecking=accept-new $EcsHost $RemoteCmd
    if ($LASTEXITCODE -ne 0) { throw "Remote deployment or health check failed!" }

    Write-Host ""
    Write-Host "ALL DONE! Live ECS updated and healthy." -ForegroundColor Green
}
finally {
    if (Test-Path $TarLocal) {
        Remove-Item -Force $TarLocal -ErrorAction SilentlyContinue
    }
}
