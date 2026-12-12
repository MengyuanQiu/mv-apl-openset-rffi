[CmdletBinding()]
param(
    [ValidateRange(1, 2)]
    [int]$MaxParallelTrain = 2,
    [switch]$SkipCompleted,
    [switch]$Cpu,
    [switch]$Smoke
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $projectRoot
$active = [System.Collections.ArrayList]::new()
try {
    $p2Manifest = "configs\generated\round2_p2\round2_p2_manifest_v1.json"
    if (Test-Path $p2Manifest) {
        python tools\build_round2_p2_matrix.py --verify
        if ($LASTEXITCODE -ne 0) { throw "P2 frozen-matrix verification failed." }
    } else {
        python tools\build_round2_p2_matrix.py
        if ($LASTEXITCODE -ne 0) { throw "P2 matrix generation failed." }
    }
    python -m unittest tests.test_round2 -v
    if ($LASTEXITCODE -ne 0) { throw "Round-2 preflight tests failed." }
    $referencePackage = Resolve-Path "..\DZZ\dataset\radar_rffi_sim\src\lora_multiview_train.py"
    if (-not $referencePackage) { throw "Missing sibling DZZ primary trainer." }

    if ($Smoke) {
        $smokeDevice = if ($Cpu) { "cpu" } else { "gpu" }
        $config = "configs\generated\round2_p2\smoke_round2_p2_$smokeDevice.yaml"
        $runDir = "artifacts\round2_p2_runs\round2_p2_smoke_$($smokeDevice)_v1\A5_mv_aug_positive_weighted\split_s0\heldout_A\seed_042"
        $exitCodePath = "artifacts\logs\round2_p2_smoke\smoke_$smokeDevice.exitcode"
        & .\scripts\invoke_round2_p2_child.ps1 `
            -Config $config `
            -HeldoutView A `
            -RunDir $runDir `
            -ExitCodePath $exitCodePath `
            -Cpu:$Cpu
        if ($LASTEXITCODE -ne 0) { throw "P2 smoke run failed." }
        Write-Host "[round2-p2] smoke PASS"
        return
    }

    $matrixPath = "configs\generated\round2_p2\round2_p2_matrix_v1.csv"
    $pending = [System.Collections.ArrayList]::new()
    foreach ($row in @(Import-Csv $matrixPath)) {
        $checkpoint = Join-Path $row.run_dir "final_model.pt"
        $evalCsv = Join-Path $row.run_dir "eval_final\lora_multiview_eval.csv"
        $oscrJson = Join-Path $row.run_dir "eval_final\round2_oscr.json"
        if ($SkipCompleted -and (Test-Path $checkpoint) -and (Test-Path $evalCsv) -and (Test-Path $oscrJson)) {
            Write-Host "[round2-p2] skip completed $($row.variant_id)/heldout=$($row.heldout_view)"
        } else {
            [void]$pending.Add($row)
        }
    }
    $logRoot = "artifacts\logs\round2_p2"
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

    while ($pending.Count -gt 0 -or $active.Count -gt 0) {
        while ($active.Count -lt $MaxParallelTrain -and $pending.Count -gt 0) {
            $item = $pending[0]
            $pending.RemoveAt(0)
            $tag = "$($item.variant_id)_heldout_$($item.heldout_view)"
            $stdout = Join-Path $logRoot "$tag.stdout.log"
            $stderr = Join-Path $logRoot "$tag.stderr.log"
            $exitCodePath = Join-Path $logRoot "$tag.exitcode"
            if (Test-Path $exitCodePath) {
                Remove-Item -LiteralPath $exitCodePath -Force
            }
            $arguments = @(
                "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", "scripts\invoke_round2_p2_child.ps1",
                "-Config", $item.config_path,
                "-HeldoutView", $item.heldout_view,
                "-RunDir", $item.run_dir,
                "-ExitCodePath", $exitCodePath
            )
            if ($Cpu) { $arguments += "-Cpu" }
            $process = Start-Process `
                -FilePath "powershell.exe" `
                -ArgumentList $arguments `
                -RedirectStandardOutput $stdout `
                -RedirectStandardError $stderr `
                -WindowStyle Hidden `
                -PassThru
            [void]$active.Add([pscustomobject]@{
                Process = $process
                Item = $item
                Stdout = $stdout
                Stderr = $stderr
                ExitCodePath = $exitCodePath
            })
            Write-Host "[round2-p2] started $tag pid=$($process.Id)"
        }

        if ($active.Count -gt 0) { Start-Sleep -Milliseconds 1000 }
        for ($index = $active.Count - 1; $index -ge 0; $index--) {
            $entry = $active[$index]
            if ($entry.Process.HasExited) {
                $entry.Process.WaitForExit()
                $entry.Process.Refresh()
                $exitCode = $null
                if (Test-Path $entry.ExitCodePath) {
                    $rawExitCode = (Get-Content -LiteralPath $entry.ExitCodePath -Raw).Trim()
                    if ($rawExitCode -match "^-?\d+$") { $exitCode = [int]$rawExitCode }
                }
                $active.RemoveAt($index)
                if ($null -eq $exitCode -or $exitCode -ne 0) {
                    $displayExitCode = if ($null -eq $exitCode) { "MISSING" } else { $exitCode }
                    $stderrTail = @(Get-Content $entry.Stderr -Tail 50 -ErrorAction SilentlyContinue)
                    $stdoutTail = @(Get-Content $entry.Stdout -Tail 30 -ErrorAction SilentlyContinue)
                    throw "P2 run failed: $($entry.Item.variant_id)/heldout=$($entry.Item.heldout_view) exit_code=$displayExitCode`nSTDERR:`n$($stderrTail -join [Environment]::NewLine)`nSTDOUT:`n$($stdoutTail -join [Environment]::NewLine)"
                }
                Write-Host "[round2-p2] completed $($entry.Item.variant_id)/heldout=$($entry.Item.heldout_view)"
            }
        }
    }

    python tools\collect_round2_p2.py
    if ($LASTEXITCODE -ne 0) { throw "P2 result collection failed." }
    Write-Host "[round2-p2] formal matrix PASS (90/90)"
}
finally {
    foreach ($entry in @($active)) {
        if (-not $entry.Process.HasExited) {
            Stop-Process -Id $entry.Process.Id -Force
        }
    }
    Pop-Location
}
