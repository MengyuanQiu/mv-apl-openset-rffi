[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet("drone", "robyns", "wisig")]
    [string]$Dataset,
    [Parameter(Mandatory = $true)]
    [ValidateSet("ce", "aopl", "mvapl", "arpl")]
    [string]$Method,
    [Parameter(Mandatory = $true)]
    [int]$Seed,
    [Parameter(Mandatory = $true)]
    [string]$ExitCodePath,
    [string]$Config = "configs/experiment_v1.yaml",
    [switch]$Probe,
    [string]$ProbeName = "",
    [int]$OptimizerSteps = 0,
    [int]$NumWorkers = -1,
    [int]$H5CacheMiB = -1,
    [switch]$ProfileTiming,
    [switch]$AllowEnvironmentMismatch,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$childExitCode = 1
try {
    if ([System.IO.Path]::IsPathRooted($ExitCodePath)) {
        throw "ExitCodePath must be project-relative."
    }
    $arguments = @(
        "-m", "rfexp.train",
        "--config", $Config,
        "--dataset", $Dataset,
        "--method", $Method,
        "--seed", $Seed
    )
    if ($Probe) { $arguments += "--probe" }
    if ($ProbeName) { $arguments += @("--probe-name", $ProbeName) }
    if ($OptimizerSteps -gt 0) {
        $arguments += @("--max-optimizer-steps", $OptimizerSteps)
    }
    if ($NumWorkers -ge 0) { $arguments += @("--num-workers", $NumWorkers) }
    if ($H5CacheMiB -gt 0) { $arguments += @("--h5-cache-mib", $H5CacheMiB) }
    if ($ProfileTiming) { $arguments += "--profile-timing" }
    if ($AllowEnvironmentMismatch) {
        $arguments += "--allow-environment-mismatch"
    }
    if ($Force) { $arguments += "--force" }

    python @arguments
    if ($null -eq $LASTEXITCODE) {
        $childExitCode = 1
    } else {
        $childExitCode = [int]$LASTEXITCODE
    }
}
catch {
    [Console]::Error.WriteLine($_.Exception.ToString())
    $childExitCode = 1
}
finally {
    $exitCodeDirectory = Split-Path -Parent $ExitCodePath
    if ($exitCodeDirectory) {
        New-Item -ItemType Directory -Force -Path $exitCodeDirectory | Out-Null
    }
    $temporaryExitCodePath = "$ExitCodePath.partial.$PID"
    Set-Content -LiteralPath $temporaryExitCodePath -Value $childExitCode -Encoding Ascii
    Move-Item -LiteralPath $temporaryExitCodePath -Destination $ExitCodePath -Force
}
exit $childExitCode
