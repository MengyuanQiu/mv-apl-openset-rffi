[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [ValidateSet("all", "ce", "aopl", "mvapl")]
    [string]$Method = "all",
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
    $datasets = if ($Dataset -eq "all") { @("robyns", "wisig", "drone") } else { @($Dataset) }
    $methods = if ($Method -eq "all") { @("ce", "aopl", "mvapl") } else { @($Method) }
    foreach ($datasetName in $datasets) {
        foreach ($methodName in $methods) {
            foreach ($seedValue in $Seeds) {
                $arguments = @("-m", "rfexp.train", "--config", "configs/experiment_v1.yaml", "--dataset", $datasetName, "--method", $methodName, "--seed", $seedValue)
                if ($Force) { $arguments += "--force" }
                python @arguments
                if ($LASTEXITCODE -ne 0) { throw "Formal training failed: $datasetName/$methodName/seed=$seedValue" }
            }
        }
    }
}
finally {
    Pop-Location
}
