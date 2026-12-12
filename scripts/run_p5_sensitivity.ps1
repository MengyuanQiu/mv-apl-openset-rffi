[CmdletBinding()]
param(
    [ValidateSet("screen", "replication")]
    [string]$Stage = "screen",
    [ValidateRange(1, 2)]
    [int]$MaxParallelTrain = 2,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
$active = [System.Collections.ArrayList]::new()
try {
    python -m rfexp.environment --config configs/experiment_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "Frozen training environment check failed." }
    python -m tools.build_p5_config
    if ($LASTEXITCODE -ne 0) { throw "P5 config build failed." }
    python -m unittest discover -s tests -p "test_rfexp.py" -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }
    python -m unittest discover -s tests -p "test_p5.py" -v
    if ($LASTEXITCODE -ne 0) { throw "P5 preflight failed." }

    if ($Stage -eq "replication") {
        $screenPath = Join-Path "artifacts" "results\p5_ce_aug_screen_analysis_v1.json"
        if (-not (Test-Path $screenPath)) {
            throw "Missing P5 screen analysis."
        }
        $screen = Get-Content $screenPath -Raw | ConvertFrom-Json
        if (-not $screen.proceed_to_replication) {
            throw "P5 screen did not pass; replication is prohibited by the frozen stop rule."
        }
    }

    $seeds = if ($Stage -eq "screen") { @(42) } else { @(2024, 3407) }
    $pending = [System.Collections.ArrayList]::new()
    $runId = 0
    foreach ($seedValue in $seeds) {
        foreach ($datasetName in @("drone", "robyns", "wisig")) {
            [void]$pending.Add([pscustomobject]@{
                Id = $runId
                Dataset = $datasetName
                Seed = [int]$seedValue
            })
            $runId += 1
        }
    }
    $allRuns = @($pending)
    $logRoot = Join-Path "artifacts" "logs\p5_$Stage"
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

    while ($pending.Count -gt 0 -or $active.Count -gt 0) {
        while ($active.Count -lt $MaxParallelTrain -and $pending.Count -gt 0) {
            $droneActive = @($active | Where-Object { $_.Item.Dataset -eq "drone" }).Count -gt 0
            $eligibleIndex = -1
            for ($candidateIndex = 0; $candidateIndex -lt $pending.Count; $candidateIndex++) {
                if ($pending[$candidateIndex].Dataset -ne "drone" -or -not $droneActive) {
                    $eligibleIndex = $candidateIndex
                    break
                }
            }
            if ($eligibleIndex -lt 0) { break }
            $item = $pending[$eligibleIndex]
            $pending.RemoveAt($eligibleIndex)
            $stem = "ce_aug_weight_025_$($item.Dataset)_seed_$($item.Seed)"
            $stdout = Join-Path $logRoot "$stem.stdout.log"
            $stderr = Join-Path $logRoot "$stem.stderr.log"
            $exitCodePath = Join-Path $logRoot "$stem.exitcode"
            if (Test-Path $exitCodePath) {
                Remove-Item -LiteralPath $exitCodePath -Force
            }
            $arguments = @(
                "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", "scripts/invoke_training_child.ps1",
                "-Dataset", $item.Dataset,
                "-Method", "mvapl",
                "-Seed", $item.Seed,
                "-Config", "configs/generated/p5_mvapl_ce_aug_weight_025_v1.yaml",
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
            Write-Output "[p5-$Stage] started $stem pid=$($process.Id)"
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
                    $stderrDetail = @(Get-Content $entry.Stderr -Tail 40 -ErrorAction SilentlyContinue) -join [Environment]::NewLine
                    $stdoutDetail = @(Get-Content $entry.Stdout -Tail 20 -ErrorAction SilentlyContinue) -join [Environment]::NewLine
                    $failure = @(
                        "P5 training failed: $($entry.Item.Dataset)/seed=$($entry.Item.Seed) exit_code=$displayExitCode",
                        "STDERR:",
                        $stderrDetail,
                        "STDOUT:",
                        $stdoutDetail
                    )
                    throw ($failure -join [Environment]::NewLine)
                }
                Write-Output "[p5-$Stage] completed $($entry.Item.Dataset)/seed=$($entry.Item.Seed)"
            }
        }
    }

    foreach ($item in $allRuns) {
        $evaluationArguments = @(
            "-m", "rfexp.evaluate",
            "--config", "configs/generated/p5_mvapl_ce_aug_weight_025_v1.yaml",
            "--dataset", $item.Dataset,
            "--method", "mvapl",
            "--seed", $item.Seed,
            "--scorers", "cosine,mahalanobis"
        )
        python @evaluationArguments
        if ($LASTEXITCODE -ne 0) {
            throw "P5 evaluation failed: $($item.Dataset)/seed=$($item.Seed)"
        }
    }

    python -m tools.analyze_p5_sensitivity --stage $Stage
    if ($LASTEXITCODE -ne 0) { throw "P5 sensitivity analysis failed." }
    $analysisPath = Join-Path "artifacts" "results\p5_ce_aug_$($Stage)_analysis_v1.json"
    $analysis = Get-Content $analysisPath -Raw | ConvertFrom-Json
    Write-Output "[p5-$Stage] complete: $($allRuns.Count) new runs"
    if ($analysis.stop_weight_search) {
        Write-Output "[p5-$Stage] STOP: midpoint failed at least one frozen guardrail. Do not add weights."
    } elseif ($Stage -eq "screen") {
        Write-Output "[p5-screen] PASS: replication is authorized."
    } else {
        Write-Output "[p5-replication] PASS: Liverpool validation is required before method changes."
    }
}
finally {
    foreach ($entry in @($active)) {
        if (-not $entry.Process.HasExited) {
            Stop-Process -Id $entry.Process.Id -Force
        }
    }
    Pop-Location
}
