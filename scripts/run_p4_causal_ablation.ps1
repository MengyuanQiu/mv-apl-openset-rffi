[CmdletBinding()]
param(
    [ValidateSet("development", "confirmation")]
    [string]$Stage = "development",
    [ValidateSet(
        "",
        "no_weighted_contrastive",
        "no_prototype_margin",
        "no_consistency",
        "no_augmented_ce",
        "identity_augmentation"
    )]
    [string]$Variant = "",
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
    python -m unittest discover -s tests -p "test_rfexp.py" -v
    if ($LASTEXITCODE -ne 0) { throw "RFExp CUDA/AMP preflight failed." }
    python -m unittest discover -s tests -p "test_p4.py" -v
    if ($LASTEXITCODE -ne 0) { throw "P4 preflight failed." }
    python -m tools.build_p4_ablation_configs --matrix configs/p4_mvapl_diagnosis_v1.yaml
    if ($LASTEXITCODE -ne 0) { throw "P4 ablation config build failed." }

    $developmentVariants = @(
        "no_weighted_contrastive",
        "no_prototype_margin",
        "no_consistency",
        "no_augmented_ce",
        "identity_augmentation"
    )
    if ($Stage -eq "confirmation" -and -not $Variant) {
        throw "-Variant is required for confirmation; choose it only after development results are analyzed."
    }
    if ($Stage -eq "confirmation") {
        $freezePath = Join-Path "artifacts" "results\p4_development_freeze_v1.json"
        if (-not (Test-Path $freezePath)) {
            throw "Missing P4 Development freeze. Run tools/report_p4_development.py first."
        }
        $developmentFreeze = Get-Content $freezePath -Raw | ConvertFrom-Json
        if ($developmentFreeze.status -ne "frozen") {
            throw "P4 Development freeze status is not frozen."
        }
        if ($developmentFreeze.selected_variant -ne $Variant) {
            throw "Requested variant differs from the frozen Development candidate."
        }
    }

    $pending = [System.Collections.ArrayList]::new()
    $runId = 0
    if ($Stage -eq "development") {
        foreach ($variantName in $developmentVariants) {
            [void]$pending.Add([pscustomobject]@{
                Id = $runId
                Variant = $variantName
                Config = "configs/generated/p4_mvapl_$($variantName)_v1.yaml"
                Dataset = "robyns"
                Seed = 42
            })
            $runId += 1
        }
    } else {
        foreach ($seedValue in @(42, 2024, 3407)) {
            foreach ($datasetName in @("drone", "robyns", "wisig")) {
                if ($seedValue -eq 42 -and $datasetName -eq "robyns") {
                    continue
                }
                [void]$pending.Add([pscustomobject]@{
                    Id = $runId
                    Variant = $Variant
                    Config = "configs/generated/p4_mvapl_$($Variant)_v1.yaml"
                    Dataset = $datasetName
                    Seed = [int]$seedValue
                })
                $runId += 1
            }
        }
    }
    $allRuns = @($pending)
    $logRoot = Join-Path "artifacts" "logs\p4_causal_$Stage"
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
            $stem = "$($item.Variant)_$($item.Dataset)_seed_$($item.Seed)"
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
                "-Config", $item.Config,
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
            Write-Output "[p4-$Stage] started $stem pid=$($process.Id)"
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
                    $failureLines = @(
                        "P4 training failed: $($entry.Item.Variant)/$($entry.Item.Dataset)/seed=$($entry.Item.Seed) exit_code=$displayExitCode",
                        "STDERR:",
                        $stderrDetail,
                        "STDOUT:",
                        $stdoutDetail
                    )
                    throw ($failureLines -join [Environment]::NewLine)
                }
                Write-Output "[p4-$Stage] completed $($entry.Item.Variant)/$($entry.Item.Dataset)/seed=$($entry.Item.Seed)"
            }
        }
    }

    foreach ($item in $allRuns) {
        $evaluationArguments = @(
            "-m", "rfexp.evaluate",
            "--config", $item.Config,
            "--dataset", $item.Dataset,
            "--method", "mvapl",
            "--seed", $item.Seed,
            "--scorers", "cosine,mahalanobis"
        )
        python @evaluationArguments
        if ($LASTEXITCODE -ne 0) {
            throw "P4 evaluation failed: $($item.Variant)/$($item.Dataset)/seed=$($item.Seed)"
        }
    }

    $analysisArguments = @(
        "-m", "tools.analyze_p4_causal_ablation",
        "--matrix", "configs/p4_mvapl_diagnosis_v1.yaml",
        "--stage", $Stage
    )
    if ($Stage -eq "confirmation") {
        $analysisArguments += @("--variant", $Variant)
    }
    python @analysisArguments
    if ($LASTEXITCODE -ne 0) { throw "P4 causal analysis failed." }
    if ($Stage -eq "development") {
        python -m tools.report_p4_development
        if ($LASTEXITCODE -ne 0) { throw "P4 Development freeze failed." }
    }

    Write-Output "[p4-$Stage] training and evaluation complete: $($allRuns.Count) runs"
    if ($Stage -eq "development") {
        Write-Output "[p4-development] Do not launch confirmation before development analysis freezes one variant."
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
