[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python scripts/check_python.py
    if ($LASTEXITCODE -ne 0) { throw "Python compatibility check failed." }

    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

    $prepareArgs = @("-m", "rfbench.cli", "prepare", $Dataset, "--config", "configs/prepare_v1.yaml")
    if ($Force) { $prepareArgs += "--force" }
    python @prepareArgs
    if ($LASTEXITCODE -ne 0) { throw "Dataset conversion failed." }

    python -m rfbench.cli validate $Dataset --config configs/prepare_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "HDF5 validation failed." }
}
finally {
    Pop-Location
}
