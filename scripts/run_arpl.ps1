[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [int[]]$Seeds = @(42, 2024, 3407),
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python -m rfexp.environment --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m unittest discover -s tests -p test_rfexp.py -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }
    $ioProbePath = Join-Path "artifacts" "probe_results\drone_performance_probe_v1.json"
    if ($Dataset -in @("all", "drone") -and -not (Test-Path $ioProbePath)) {
        throw "Missing Drone performance probe. Run scripts/probe_drone_performance.ps1 first."
    }
    if ($Dataset -in @("all", "drone")) {
        $ioProbe = Get-Content $ioProbePath -Raw | ConvertFrom-Json
        if ($ioProbe.status -ne "PASS") {
            throw "Drone performance probe is not a formal PASS."
        }
    }
    $datasets = if ($Dataset -eq "all") { @("robyns", "wisig", "drone") } else { @($Dataset) }
    foreach ($datasetName in $datasets) {
        foreach ($seedValue in $Seeds) {
            $arguments = @("-m", "rfexp.train", "--config", "configs/experiment_v1.yaml", "--dataset", $datasetName, "--method", "arpl", "--seed", $seedValue)
            if ($Force) { $arguments += "--force" }
            python @arguments
            if ($LASTEXITCODE -ne 0) { throw "ARPL training failed: $datasetName/seed=$seedValue" }
            python -m rfexp.evaluate --config configs/experiment_v1.yaml --dataset $datasetName --method arpl --seed $seedValue
            if ($LASTEXITCODE -ne 0) { throw "ARPL evaluation failed: $datasetName/seed=$seedValue" }
        }
    }
    python -m rfexp.validate_run --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Run-contract validation failed." }
    python -m rfexp.collect --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Result collection failed." }
}
finally {
    Pop-Location
}
