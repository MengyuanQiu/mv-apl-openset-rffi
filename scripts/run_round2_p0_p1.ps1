param(
    [int]$Replicates = 10000,
    [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $ProjectRoot
try {
    if (-not $SkipTests) {
        python -m unittest tests.test_round2 -v
        if ($LASTEXITCODE -ne 0) { throw "Round-2 P0/P1 unit tests failed." }
    }

    python tools\build_round2_chronology.py
    if ($LASTEXITCODE -ne 0) { throw "Round-2 P0 chronology audit failed." }

    python tools\run_round2_core_bootstrap.py --replicates $Replicates
    if ($LASTEXITCODE -ne 0) { throw "Round-2 P1 paired bootstrap failed." }

    Write-Host "Round-2 P0/P1 complete."
}
finally {
    Pop-Location
}
