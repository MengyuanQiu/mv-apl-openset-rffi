[CmdletBinding()]
param(
    [ValidateSet("all", "drone", "robyns", "wisig")]
    [string]$Dataset = "all",
    [int[]]$Seeds = @(42, 2024, 3407),
    [ValidateRange(1, 2)]
    [int]$MaxParallelTrain = 2,
    [switch]$AllowTwoDrone,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
$active = [System.Collections.ArrayList]::new()
try {
    python -m rfexp.environment --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m unittest discover -s tests -p test_rfexp.py -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }
    $ioProbePath = Join-Path "artifacts" "probe_results\drone_performance_probe_v1.json"
    $parallelProbePath = Join-Path "artifacts" "probe_results\parallel_training_probe_v1.json"
    if (-not (Test-Path $ioProbePath)) {
        throw "Missing Drone performance probe. Run scripts/probe_drone_performance.ps1 first."
    }
    if (-not (Test-Path $parallelProbePath)) {
        throw "Missing parallel probe. Run scripts/probe_parallel_training.ps1 first."
    }
    $ioProbe = Get-Content $ioProbePath -Raw | ConvertFrom-Json
    if ($ioProbe.status -ne "PASS") {
        throw "Drone performance probe is not a formal PASS."
    }
    $parallelProbe = Get-Content $parallelProbePath -Raw | ConvertFrom-Json
    if ($parallelProbe.status -ne "PASS") {
        throw "Parallel training probe is not PASS."
    }

    $selectedDatasets = if ($Dataset -eq "all") {
        @("drone", "wisig", "robyns")
    } else {
        @($Dataset)
    }
    $pending = [System.Collections.ArrayList]::new()
    $runId = 0
    foreach ($seedValue in $Seeds) {
        foreach ($datasetName in $selectedDatasets) {
            [void]$pending.Add([pscustomobject]@{
                Id = $runId
                Dataset = $datasetName
                Seed = [int]$seedValue
            })
            $runId += 1
        }
    }
    $allRuns = @($pending)
    $logRoot = Join-Path "artifacts" "logs\arpl_parallel"
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

    while ($pending.Count -gt 0 -or $active.Count -gt 0) {
        while ($active.Count -lt $MaxParallelTrain -and $pending.Count -gt 0) {
            $droneActive = @($active | Where-Object { $_.Item.Dataset -eq "drone" }).Count -gt 0
            $eligibleIndex = -1
            for ($index = 0; $index -lt $pending.Count; $index++) {
                if (
                    $AllowTwoDrone -or
                    $pending[$index].Dataset -ne "drone" -or
                    -not $droneActive
                ) {
                    $eligibleIndex = $index
                    break
                }
            }
            if ($eligibleIndex -lt 0) { break }
            $item = $pending[$eligibleIndex]
            $pending.RemoveAt($eligibleIndex)
            $stdout = Join-Path $logRoot "$($item.Dataset)_seed_$($item.Seed)_stdout.log"
            $stderr = Join-Path $logRoot "$($item.Dataset)_seed_$($item.Seed)_stderr.log"
            $exitCodePath = Join-Path $logRoot "$($item.Dataset)_seed_$($item.Seed).exitcode"
            if (Test-Path $exitCodePath) {
                Remove-Item -LiteralPath $exitCodePath -Force
            }
            $arguments = @(
                "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", "scripts/invoke_training_child.ps1",
                "-Dataset", $item.Dataset, "-Method", "arpl", "-Seed", $item.Seed,
                "-ExitCodePath", $exitCodePath
            )
            if ($Force) { $arguments += "-Force" }
            $startParameters = @{
                FilePath = "powershell.exe"
                ArgumentList = $arguments
                RedirectStandardOutput = $stdout
                RedirectStandardError = $stderr
                WindowStyle = "Hidden"
                PassThru = $true
            }
            $process = Start-Process @startParameters
            [void]$active.Add([pscustomobject]@{
                Process = $process
                Item = $item
                Stdout = $stdout
                Stderr = $stderr
                ExitCodePath = $exitCodePath
            })
            Write-Output "[parallel] started $($item.Dataset)/arpl/seed=$($item.Seed) pid=$($process.Id)"
        }

        if ($active.Count -gt 0) {
            Start-Sleep -Milliseconds 500
        }
        for ($index = $active.Count - 1; $index -ge 0; $index--) {
            $entry = $active[$index]
            if ($entry.Process.HasExited) {
                $entry.Process.WaitForExit()
                $entry.Process.Refresh()
                $exitCode = $null
                if (Test-Path $entry.ExitCodePath) {
                    $rawExitCode = (Get-Content -LiteralPath $entry.ExitCodePath -Raw).Trim()
                    if ($rawExitCode -match "^-?\d+$") {
                        $exitCode = [int]$rawExitCode
                    }
                }
                $active.RemoveAt($index)
                if ($null -eq $exitCode -or $exitCode -ne 0) {
                    $displayExitCode = if ($null -eq $exitCode) { "MISSING" } else { $exitCode }
                    $stderrTail = @(Get-Content $entry.Stderr -Tail 40 -ErrorAction SilentlyContinue)
                    $stdoutTail = @(Get-Content $entry.Stdout -Tail 20 -ErrorAction SilentlyContinue)
                    $stderrDetail = $stderrTail -join [Environment]::NewLine
                    $stdoutDetail = $stdoutTail -join [Environment]::NewLine
                    throw "ARPL training failed: $($entry.Item.Dataset)/seed=$($entry.Item.Seed) exit_code=$displayExitCode`nSTDERR:`n$stderrDetail`nSTDOUT:`n$stdoutDetail"
                }
                Write-Output "[parallel] completed $($entry.Item.Dataset)/arpl/seed=$($entry.Item.Seed)"
            }
        }
    }

    foreach ($item in $allRuns) {
        python -m rfexp.evaluate --config configs/experiment_v1.yaml --dataset $item.Dataset --method arpl --seed $item.Seed
        if ($LASTEXITCODE -ne 0) {
            throw "ARPL evaluation failed: $($item.Dataset)/seed=$($item.Seed)"
        }
    }
    python -m rfexp.validate_run --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Run-contract validation failed." }
    python -m rfexp.collect --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Result collection failed." }
}
finally {
    foreach ($entry in @($active)) {
        if (-not $entry.Process.HasExited) {
            Stop-Process -Id $entry.Process.Id -Force
        }
    }
    Pop-Location
}
