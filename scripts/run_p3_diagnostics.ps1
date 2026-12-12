[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    python scripts/check_python.py
    if ($LASTEXITCODE -ne 0) { throw "Python compatibility check failed." }
    python -m unittest discover -s tests -p "test_*.py" -v
    if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }
    python tools/analyze_p3_failure_modes.py
    if ($LASTEXITCODE -ne 0) { throw "P3 failure-mode analysis failed." }
    python tools/run_p3_target_enrollment_diagnostic.py
    if ($LASTEXITCODE -ne 0) { throw "P3 target-enrollment diagnostic failed." }
    python tools/report_p3_materials.py
    if ($LASTEXITCODE -ne 0) { throw "P3 materials report failed." }
    python tools/update_project_checksums.py
    if ($LASTEXITCODE -ne 0) { throw "Project checksum update failed." }
}
finally {
    Pop-Location
}
