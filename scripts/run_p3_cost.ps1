[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [ValidateSet("all", "ce", "aopl", "mvapl", "arpl")]
    [string]$Method = "all",
    [ValidateRange(100, 200)]
    [int]$OptimizerSteps = 200,
    [int]$Seed = 42,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    if ($Seed -ne 42) {
        throw "Frozen P3 protocol requires Seed=42."
    }
    if ($OptimizerSteps -ne 200) {
        throw "Frozen P3 protocol requires exactly 200 optimizer updates."
    }
    python -m rfexp.environment --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Frozen environment check failed." }
    python -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

    $datasets = if ($Dataset -eq "all") {
        @("drone", "robyns", "wisig")
    } else {
        @($Dataset)
    }
    $methods = if ($Method -eq "all") {
        @("ce", "aopl", "mvapl", "arpl")
    } else {
        @($Method)
    }
    foreach ($datasetName in $datasets) {
        foreach ($methodName in $methods) {
            $trainArguments = @(
                "-m", "rfexp.train",
                "--config", "configs/experiment_v1.yaml",
                "--dataset", $datasetName,
                "--method", $methodName,
                "--seed", $Seed,
                "--probe",
                "--probe-name", "p3_cost_v1",
                "--max-optimizer-steps", $OptimizerSteps,
                "--profile-timing"
            )
            if ($Force) { $trainArguments += "--force" }
            python @trainArguments
            if ($LASTEXITCODE -ne 0) {
                throw "P3 training cost probe failed: $datasetName/$methodName"
            }
            python -m rfexp.cost_benchmark --config configs/experiment_v1.yaml --dataset $datasetName --method $methodName --seed $Seed --probe-name p3_cost_v1
            if ($LASTEXITCODE -ne 0) {
                throw "P3 encoder/scorer benchmark failed: $datasetName/$methodName"
            }
        }
    }
    if ($Dataset -eq "all" -and $Method -eq "all") {
        python tools/collect_p3_cost.py --probe-name p3_cost_v1 --seed $Seed --expected-updates $OptimizerSteps
        if ($LASTEXITCODE -ne 0) { throw "P3 cost collection failed." }
        python tools/report_p3_cost.py
        if ($LASTEXITCODE -ne 0) { throw "P3 cost report failed." }
        python tools/report_p3_materials.py
        if ($LASTEXITCODE -ne 0) { throw "P3 materials report refresh failed." }
        python tools/freeze_p3.py --force
        if ($LASTEXITCODE -ne 0) { throw "P3 freeze failed." }
        python tools/update_project_checksums.py
        if ($LASTEXITCODE -ne 0) { throw "Project checksum update failed." }
    } else {
        Write-Output "[p3-cost] Partial matrix complete; collection waits for Dataset=all and Method=all."
    }
}
finally {
    Pop-Location
}
