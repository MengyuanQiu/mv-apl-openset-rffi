[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [ValidateSet("ce", "aopl", "mvapl", "arpl")]
    [string]$Method = "mvapl",
    [int]$OptimizerSteps = 10,
    [int]$NumWorkers = -1,
    [int]$H5CacheMiB = -1,
    [string]$ProbeName = "",
    [switch]$ProfileTiming,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python -m rfexp.environment --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m unittest discover -s tests -p test_rfexp.py -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }
    $datasets = if ($Dataset -eq "all") { @("drone", "robyns", "wisig") } else { @($Dataset) }
    foreach ($datasetName in $datasets) {
        $arguments = @("-m", "rfexp.train", "--config", "configs/experiment_v1.yaml", "--dataset", $datasetName, "--method", $Method, "--seed", "42", "--probe", "--max-optimizer-steps", $OptimizerSteps)
        if ($NumWorkers -ge 0) { $arguments += @("--num-workers", $NumWorkers) }
        if ($H5CacheMiB -gt 0) { $arguments += @("--h5-cache-mib", $H5CacheMiB) }
        if ($ProbeName) { $arguments += @("--probe-name", $ProbeName) }
        if ($ProfileTiming) { $arguments += "--profile-timing" }
        if ($Force) { $arguments += "--force" }
        python @arguments
        if ($LASTEXITCODE -ne 0) { throw "Resource probe failed: $datasetName/$Method" }
    }
}
finally {
    Pop-Location
}
