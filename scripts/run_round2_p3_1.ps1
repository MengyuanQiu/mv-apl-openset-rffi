param(
    [ValidateSet("all", "CE", "MVAPL")]
    [string]$Encoder = "all",
    [string]$Split = "",
    [string]$Seed = "",
    [string]$Heldout = "",
    [int]$BatchSize = 128,
    [int]$NumWorkers = 0,
    [int]$Limit = 0,
    [switch]$Cpu,
    [switch]$Force,
    [switch]$Freeze,
    [switch]$AllowPartial
)
$ErrorActionPreference = "Stop"
Set-Location (Resolve-Path (Join-Path $PSScriptRoot ".."))
$arguments = @("-m", "tools.run_round2_p3_scorer_decomposition")
if ($Freeze) {
    $arguments += "--freeze"
}
else {
    if ($Encoder -ne "all") { $arguments += @("--encoders", $Encoder) }
    if ($Split) { $arguments += @("--splits", $Split) }
    if ($Seed) { $arguments += @("--seeds", $Seed) }
    if ($Heldout) { $arguments += @("--heldouts", $Heldout) }
    $arguments += @("--batch-size", "$BatchSize", "--num-workers", "$NumWorkers")
    if ($Limit -gt 0) { $arguments += @("--limit", "$Limit") }
    if ($Cpu) { $arguments += "--cpu" }
    if ($Force) { $arguments += "--force" }
    if ($AllowPartial -or $Limit -gt 0 -or $Encoder -ne "all" -or $Split -or $Seed -or $Heldout) {
        $arguments += "--allow-partial"
    }
}
& python @arguments
if ($LASTEXITCODE -ne 0) {
    throw "Round-2 P3.1 scorer decomposition failed."
}
