[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [int]$GroupsPerPartitionDomain = 1,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python scripts/check_python.py
    if ($LASTEXITCODE -ne 0) { throw "Python compatibility check failed." }

    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

    $prepareArgs = @(
        "-m", "rfbench.cli", "prepare", $Dataset,
        "--config", "configs/prepare_v1.yaml",
        "--smoke-groups-per-cell", $GroupsPerPartitionDomain
    )
    if ($Force) { $prepareArgs += "--force" }
    python @prepareArgs
    if ($LASTEXITCODE -ne 0) { throw "Smoke conversion failed." }

    python -m rfbench.cli validate $Dataset --config configs/prepare_v1.yaml --smoke
    if ($LASTEXITCODE -ne 0) { throw "Smoke HDF5 validation failed." }
}
finally {
    Pop-Location
}
