[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [ValidateRange(10000, 1000000)]
    [int]$BootstrapReplicates = 10000,
    [ValidateRange(16, 1024)]
    [int]$BootstrapChunkSize = 128,
    [switch]$SkipP1,
    [switch]$SkipP2
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python scripts/check_python.py
    if ($LASTEXITCODE -ne 0) { throw "Python compatibility check failed." }

    python -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }

    if (-not $SkipP1) {
        python tools/run_p1_bootstrap.py --dataset $Dataset --replicates $BootstrapReplicates --chunk-size $BootstrapChunkSize
        if ($LASTEXITCODE -ne 0) { throw "P1 paired bootstrap failed." }
    }
    if (-not $SkipP2) {
        python tools/run_p2_threshold_sensitivity.py --dataset $Dataset --tolerance 0.001
        if ($LASTEXITCODE -ne 0) { throw "P2 threshold sensitivity failed." }
    }
    if ($Dataset -eq "all" -and -not $SkipP1 -and -not $SkipP2) {
        python tools/report_phase_c.py
        if ($LASTEXITCODE -ne 0) { throw "Phase C report generation failed." }
        python tools/freeze_phase_c.py --force
        if ($LASTEXITCODE -ne 0) { throw "Phase C freeze failed." }
        python tools/update_project_checksums.py
        if ($LASTEXITCODE -ne 0) { throw "Project checksum update failed." }
    }
}
finally {
    Pop-Location
}
