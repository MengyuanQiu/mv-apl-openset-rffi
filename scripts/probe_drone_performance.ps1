[CmdletBinding()]
param(
    [ValidateSet("ce", "aopl", "mvapl", "arpl")]
    [string]$Method = "mvapl",
    [ValidateRange(10, 500)]
    [int]$OptimizerSteps = 100,
    [switch]$AllowEnvironmentMismatch,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $environmentArguments = @("-m", "rfexp.environment", "--config", "configs/experiment_v1.yaml")
    if ($AllowEnvironmentMismatch) { $environmentArguments += "--allow-mismatch" }
    python @environmentArguments
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m unittest discover -s tests -p test_rfexp.py -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }

    $variants = @(
        @{ name = "drone_w0_c1"; workers = 0; cache = 1 },
        @{ name = "drone_w0_c256"; workers = 0; cache = 256 },
        @{ name = "drone_w2_c256"; workers = 2; cache = 256 },
        @{ name = "drone_w4_c256"; workers = 4; cache = 256 }
    )
    foreach ($variant in $variants) {
        $arguments = @(
            "-m", "rfexp.train",
            "--config", "configs/experiment_v1.yaml",
            "--dataset", "drone",
            "--method", $Method,
            "--seed", "42",
            "--probe",
            "--probe-name", $variant.name,
            "--max-optimizer-steps", $OptimizerSteps,
            "--num-workers", $variant.workers,
            "--h5-cache-mib", $variant.cache,
            "--profile-timing"
        )
        if ($Force) { $arguments += "--force" }
        if ($AllowEnvironmentMismatch) { $arguments += "--allow-environment-mismatch" }
        python @arguments
        if ($LASTEXITCODE -ne 0) {
            throw "Drone performance probe failed: $($variant.name)"
        }
    }
    $summaryArguments = @(
        "-m", "tools.summarize_drone_performance",
        "--method", $Method
    )
    if (-not $AllowEnvironmentMismatch) { $summaryArguments += "--formal" }
    python @summaryArguments
    if ($LASTEXITCODE -ne 0) { throw "Drone performance probe summary failed." }
}
finally {
    Pop-Location
}
