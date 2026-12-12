param(
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
if ($Smoke) {
    python tools/run_round3_t07_e2e_profiling.py --smoke
} else {
    python tools/run_round3_t07_e2e_profiling.py
}
