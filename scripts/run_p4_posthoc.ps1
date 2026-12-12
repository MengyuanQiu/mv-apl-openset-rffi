param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))

python -m unittest discover -s tests -p "test_p4.py" -v
if ($LASTEXITCODE -ne 0) { throw "P4 unit tests failed." }

$arguments = @(
    "-m", "tools.run_p4_posthoc_geometry",
    "--config", "configs/p4_mvapl_diagnosis_v1.yaml"
)
if ($Force) { $arguments += "--force" }

python @arguments
if ($LASTEXITCODE -ne 0) { throw "P4 posthoc geometry diagnostic failed." }

python -m tools.report_p4_diagnosis --config configs/p4_mvapl_diagnosis_v1.yaml
if ($LASTEXITCODE -ne 0) { throw "P4 diagnosis report failed." }

Write-Host "[p4] posthoc geometry diagnostics complete"
Write-Host "[p4] result: artifacts/results/p4_posthoc_geometry_detail_v1.csv"
Write-Host "[p4] manifest: artifacts/results/p4_posthoc_geometry_manifest_v1.json"
Write-Host "[p4] report: p4_mvapl_failure_diagnosis_v1.md"
