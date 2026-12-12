[CmdletBinding()]
param(
    [switch]$Cpu,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python scripts/check_python.py
    if ($LASTEXITCODE -ne 0) { throw "Python compatibility check failed." }
    python -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

    $cases = @(
        @{ dataset = "drone"; method = "ce" },
        @{ dataset = "robyns"; method = "aopl" },
        @{ dataset = "wisig"; method = "mvapl" },
        @{ dataset = "wisig"; method = "arpl" }
    )
    foreach ($case in $cases) {
        $trainArgs = @("-m", "rfexp.train", "--config", "configs/experiment_v1.yaml", "--dataset", $case.dataset, "--method", $case.method, "--seed", "42", "--smoke")
        $evalArgs = @("-m", "rfexp.evaluate", "--config", "configs/experiment_v1.yaml", "--dataset", $case.dataset, "--method", $case.method, "--seed", "42", "--smoke")
        if ($Cpu) { $trainArgs += "--cpu"; $evalArgs += "--cpu" }
        if ($Force) { $trainArgs += "--force" }
        python @trainArgs
        if ($LASTEXITCODE -ne 0) { throw "Smoke training failed: $($case.dataset)/$($case.method)" }
        python @evalArgs
        if ($LASTEXITCODE -ne 0) { throw "Smoke evaluation failed: $($case.dataset)/$($case.method)" }
    }
    python -m rfexp.validate_run --config configs/experiment_v1.yaml --smoke
    if ($LASTEXITCODE -ne 0) { throw "Smoke run-contract validation failed." }
    python -m rfexp.collect --config configs/experiment_v1.yaml --smoke
    if ($LASTEXITCODE -ne 0) { throw "Smoke result collection failed." }
}
finally {
    Pop-Location
}
