[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [ValidateSet("all", "ce", "aopl", "mvapl")]
    [string]$Method = "all",
    [int[]]$Seeds = @(42, 2024, 3407),
    [switch]$Cpu
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $datasets = if ($Dataset -eq "all") { @("robyns", "wisig", "drone") } else { @($Dataset) }
    $methods = if ($Method -eq "all") { @("ce", "aopl", "mvapl") } else { @($Method) }
    foreach ($datasetName in $datasets) {
        foreach ($methodName in $methods) {
            foreach ($seedValue in $Seeds) {
                $arguments = @("-m", "rfexp.evaluate", "--config", "configs/experiment_v1.yaml", "--dataset", $datasetName, "--method", $methodName, "--seed", $seedValue)
                if ($Cpu) { $arguments += "--cpu" }
                python @arguments
                if ($LASTEXITCODE -ne 0) { throw "Formal evaluation failed: $datasetName/$methodName/seed=$seedValue" }
            }
        }
    }
    python -m rfexp.validate_run --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Formal run-contract validation failed." }
    python -m rfexp.collect --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Formal result collection failed." }
}
finally {
    Pop-Location
}
