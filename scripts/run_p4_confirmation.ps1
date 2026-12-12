[CmdletBinding()]
param(
    [ValidateRange(1, 2)]
    [int]$MaxParallelTrain = 2,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python -m tools.report_p4_development --verify
    if ($LASTEXITCODE -ne 0) { throw "P4 Development freeze verification failed." }
    $freeze = Get-Content artifacts/results/p4_development_freeze_v1.json -Raw | ConvertFrom-Json
    $arguments = @{
        Stage = "confirmation"
        Variant = [string]$freeze.selected_variant
        MaxParallelTrain = $MaxParallelTrain
    }
    if ($Force) {
        & scripts/run_p4_causal_ablation.ps1 @arguments -Force
    } else {
        & scripts/run_p4_causal_ablation.ps1 @arguments
    }
}
finally {
    Pop-Location
}
