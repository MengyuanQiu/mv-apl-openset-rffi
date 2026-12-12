[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Split,
    [Parameter(Mandatory = $true)][string]$Heldout,
    [Parameter(Mandatory = $true)][int]$Seed,
    [Parameter(Mandatory = $true)][string]$ExitCodePath,
    [string]$OutputRoot = "",
    [int]$ProbeSteps = 0,
    [switch]$Cpu,
    [switch]$Force
)
$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $projectRoot
$exitCode = 1
try {
    $arguments = @(
        "-m", "tools.run_round2_p3_arpl_style", "--train",
        "--split-id", $Split, "--heldout-view", $Heldout, "--seed", "$Seed"
    )
    if ($OutputRoot) { $arguments += @("--output-root", $OutputRoot) }
    if ($ProbeSteps -gt 0) { $arguments += @("--probe-steps", "$ProbeSteps") }
    if ($Cpu) { $arguments += "--cpu" }
    if ($Force) { $arguments += "--force" }
    & python @arguments
    if ($LASTEXITCODE -ne 0) { throw "P3.2 training failed." }
    $root = if ($OutputRoot) { $OutputRoot } else { "artifacts\round2_p3_arpl_style\runs" }
    $checkpoint = Join-Path $root "split_$Split\heldout_$Heldout\seed_$($Seed.ToString('000'))\final_model.pt"
    $evalArguments = @("-m", "tools.run_round2_p3_arpl_style", "--eval", "--checkpoint", $checkpoint)
    if ($ProbeSteps -gt 0) { $evalArguments += "--probe" }
    if ($Cpu) { $evalArguments += "--cpu" }
    if ($Force) { $evalArguments += "--force" }
    & python @evalArguments
    if ($LASTEXITCODE -ne 0) { throw "P3.2 evaluation failed." }
    $exitCode = 0
}
catch {
    Write-Error $_
    $exitCode = 1
}
finally {
    $parent = Split-Path -Parent $ExitCodePath
    if ($parent) { New-Item -ItemType Directory -Force -Path $parent | Out-Null }
    Set-Content -LiteralPath $ExitCodePath -Value "$exitCode" -Encoding Ascii
}
exit $exitCode
