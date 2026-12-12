[CmdletBinding()]
param(
    [ValidateSet("ce", "aopl", "mvapl", "arpl")]
    [string]$Method = "arpl",
    [ValidateRange(20, 500)]
    [int]$OptimizerSteps = 100,
    [switch]$AllowEnvironmentMismatch,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
$children = @()
try {
    $environmentArguments = @("-m", "rfexp.environment", "--config", "configs/experiment_v1.yaml")
    if ($AllowEnvironmentMismatch) { $environmentArguments += "--allow-mismatch" }
    python @environmentArguments
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m unittest discover -s tests -p test_rfexp.py -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }

    $logRoot = Join-Path "artifacts" "probe_logs"
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
    $singleStarted = Get-Date
    foreach ($item in @(
        @{ dataset = "drone"; tag = "parallel_single_drone"; workers = 4; cache = 256 },
        @{ dataset = "wisig"; tag = "parallel_single_wisig"; workers = 1; cache = 32 }
    )) {
        $arguments = @(
            "-m", "rfexp.train", "--config", "configs/experiment_v1.yaml",
            "--dataset", $item.dataset, "--method", $Method, "--seed", "42",
            "--probe", "--probe-name", $item.tag,
            "--max-optimizer-steps", $OptimizerSteps,
            "--num-workers", $item.workers, "--h5-cache-mib", $item.cache,
            "--profile-timing"
        )
        if ($Force) { $arguments += "--force" }
        if ($AllowEnvironmentMismatch) { $arguments += "--allow-environment-mismatch" }
        python @arguments
        if ($LASTEXITCODE -ne 0) { throw "Single-process probe failed: $($item.dataset)" }
    }
    $singleWall = ((Get-Date) - $singleStarted).TotalSeconds

    $dualStarted = Get-Date
    foreach ($item in @(
        @{ dataset = "drone"; workers = 4; cache = 256 },
        @{ dataset = "wisig"; workers = 1; cache = 32 }
    )) {
        $stdout = Join-Path $logRoot "parallel_dual_$($item.dataset)_stdout.log"
        $stderr = Join-Path $logRoot "parallel_dual_$($item.dataset)_stderr.log"
        $exitCodePath = Join-Path $logRoot "parallel_dual_$($item.dataset).exitcode"
        if (Test-Path $exitCodePath) {
            Remove-Item -LiteralPath $exitCodePath -Force
        }
        $arguments = @(
            "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", "scripts/invoke_training_child.ps1",
            "-Dataset", $item.dataset, "-Method", $Method, "-Seed", "42",
            "-ExitCodePath", $exitCodePath,
            "-Probe", "-ProbeName", "parallel_dual",
            "-OptimizerSteps", $OptimizerSteps,
            "-NumWorkers", $item.workers, "-H5CacheMiB", $item.cache,
            "-ProfileTiming"
        )
        if ($Force) { $arguments += "-Force" }
        if ($AllowEnvironmentMismatch) { $arguments += "-AllowEnvironmentMismatch" }
        $startParameters = @{
            FilePath = "powershell.exe"
            ArgumentList = $arguments
            RedirectStandardOutput = $stdout
            RedirectStandardError = $stderr
            WindowStyle = "Hidden"
            PassThru = $true
        }
        $process = Start-Process @startParameters
        $children += [pscustomobject]@{
            Process = $process
            Dataset = $item.dataset
            Stdout = $stdout
            Stderr = $stderr
            ExitCodePath = $exitCodePath
        }
    }
    $childFailures = @()
    foreach ($child in $children) {
        $child.Process.WaitForExit()
        $child.Process.Refresh()
        $exitCode = $null
        if (Test-Path $child.ExitCodePath) {
            $rawExitCode = (Get-Content -LiteralPath $child.ExitCodePath -Raw).Trim()
            if ($rawExitCode -match "^-?\d+$") {
                $exitCode = [int]$rawExitCode
            }
        }
        $displayExitCode = if ($null -eq $exitCode) { "MISSING" } else { $exitCode }
        Write-Output "[parallel-probe] $($child.Dataset) exit_code=$displayExitCode"
        if ($null -eq $exitCode -or $exitCode -ne 0) {
            $stderrTail = @(Get-Content $child.Stderr -Tail 40 -ErrorAction SilentlyContinue)
            $stdoutTail = @(Get-Content $child.Stdout -Tail 20 -ErrorAction SilentlyContinue)
            $childFailures += [pscustomobject]@{
                Dataset = $child.Dataset
                ExitCode = $exitCode
                Stderr = ($stderrTail -join [Environment]::NewLine)
                Stdout = ($stdoutTail -join [Environment]::NewLine)
            }
        }
    }
    if ($childFailures.Count -gt 0) {
        $failureText = @($childFailures | ForEach-Object {
            "dataset=$($_.Dataset) exit_code=$($_.ExitCode)`nSTDERR:`n$($_.Stderr)`nSTDOUT:`n$($_.Stdout)"
        }) -join [Environment]::NewLine
        throw "Dual-process probe failed:`n$failureText"
    }
    $dualWall = ((Get-Date) - $dualStarted).TotalSeconds
    $summaryArguments = @(
        "-m", "tools.summarize_parallel_probe",
        "--method", $Method,
        "--single-wall-seconds", $singleWall,
        "--dual-wall-seconds", $dualWall
    )
    if (-not $AllowEnvironmentMismatch) { $summaryArguments += "--formal" }
    python @summaryArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Parallel probe did not meet the frozen acceptance thresholds."
    }
}
finally {
    foreach ($child in $children) {
        if (-not $child.Process.HasExited) {
            Stop-Process -Id $child.Process.Id -Force
        }
    }
    Pop-Location
}
