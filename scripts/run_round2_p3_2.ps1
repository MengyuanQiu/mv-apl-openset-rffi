[CmdletBinding()]
param(
    [ValidateRange(1, 2)][int]$MaxParallelTrain = 2,
    [ValidateSet("all", "s0", "s1", "s2")][string]$Split = "all",
    [ValidateSet("all", "A", "B", "C", "D", "E", "F")][string]$Heldout = "all",
    [ValidateSet("all", "42", "2024", "3407")][string]$Seed = "all",
    [switch]$SkipCompleted,
    [switch]$Cpu,
    [switch]$Force,
    [switch]$Smoke,
    [switch]$FreezeOnly,
    [switch]$CollectOnly
)
$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Push-Location $projectRoot
$active = [System.Collections.ArrayList]::new()
try {
    python -m unittest tests.test_round2 -v
    if ($LASTEXITCODE -ne 0) { throw "Round-2 P3.2 preflight tests failed." }
    $manifest = "configs\generated\round2_p3\p3_2_arpl_style_manifest_v1.json"
    if (Test-Path $manifest) { python -m tools.run_round2_p3_arpl_style --verify }
    else { python -m tools.run_round2_p3_arpl_style --freeze }
    if ($LASTEXITCODE -ne 0) { throw "Round-2 P3.2 freeze verification failed." }
    if ($FreezeOnly) { return }
    if ($CollectOnly) {
        python -m tools.run_round2_p3_arpl_style --collect
        if ($LASTEXITCODE -ne 0) { throw "Round-2 P3.2 collection failed." }
        return
    }
    if ($Smoke) {
        $probeRoot = "artifacts\probe_runs\round2_p3_2"
        $exitCodePath = "artifacts\logs\round2_p3_2_probe\smoke.exitcode"
        & .\scripts\invoke_round2_p3_2_child.ps1 -Split s0 -Heldout A -Seed 42 `
            -ExitCodePath $exitCodePath -OutputRoot $probeRoot -ProbeSteps 2 -Cpu:$Cpu -Force
        if ($LASTEXITCODE -ne 0) { throw "Round-2 P3.2 smoke failed." }
        Write-Host "[p3.2] smoke PASS"
        return
    }
    $splits = if ($Split -eq "all") { @("s0", "s1", "s2") } else { @($Split) }
    $heldouts = if ($Heldout -eq "all") { @("A", "B", "C", "D", "E", "F") } else { @($Heldout) }
    $seeds = if ($Seed -eq "all") { @(42, 2024, 3407) } else { @([int]$Seed) }
    $pending = [System.Collections.ArrayList]::new()
    foreach ($splitId in $splits) {
        foreach ($heldoutView in $heldouts) {
            foreach ($seedValue in $seeds) {
                $runDir = "artifacts\round2_p3_arpl_style\runs\split_$splitId\heldout_$heldoutView\seed_$($seedValue.ToString('000'))"
                if ($SkipCompleted -and (Test-Path (Join-Path $runDir "final_model.pt")) -and (Test-Path (Join-Path $runDir "p3_2_eval.json"))) {
                    Write-Host "[p3.2] skip completed split=$splitId heldout=$heldoutView seed=$seedValue"
                }
                else { [void]$pending.Add([pscustomobject]@{ Split = $splitId; Heldout = $heldoutView; Seed = $seedValue }) }
            }
        }
    }
    $logRoot = "artifacts\logs\round2_p3_2"
    New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
    while ($pending.Count -gt 0 -or $active.Count -gt 0) {
        while ($active.Count -lt $MaxParallelTrain -and $pending.Count -gt 0) {
            $item = $pending[0]
            $pending.RemoveAt(0)
            $tag = "split_$($item.Split)_heldout_$($item.Heldout)_seed_$($item.Seed)"
            $stdout = Join-Path $logRoot "$tag.stdout.log"
            $stderr = Join-Path $logRoot "$tag.stderr.log"
            $exitCodePath = Join-Path $logRoot "$tag.exitcode"
            if (Test-Path $exitCodePath) { Remove-Item -LiteralPath $exitCodePath -Force }
            $arguments = @(
                "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
                "-File", "scripts\invoke_round2_p3_2_child.ps1",
                "-Split", $item.Split, "-Heldout", $item.Heldout,
                "-Seed", "$($item.Seed)", "-ExitCodePath", $exitCodePath
            )
            if ($Cpu) { $arguments += "-Cpu" }
            if ($Force) { $arguments += "-Force" }
            $process = Start-Process -FilePath "powershell.exe" -ArgumentList $arguments `
                -RedirectStandardOutput $stdout -RedirectStandardError $stderr `
                -WindowStyle Hidden -PassThru
            [void]$active.Add([pscustomobject]@{
                Process = $process; Item = $item; Stdout = $stdout;
                Stderr = $stderr; ExitCodePath = $exitCodePath
            })
            Write-Host "[p3.2] started $tag pid=$($process.Id)"
        }
        if ($active.Count -gt 0) { Start-Sleep -Milliseconds 1000 }
        for ($index = $active.Count - 1; $index -ge 0; $index--) {
            $entry = $active[$index]
            if ($entry.Process.HasExited) {
                $entry.Process.WaitForExit()
                $entry.Process.Refresh()
                $code = $null
                if (Test-Path $entry.ExitCodePath) {
                    $raw = (Get-Content -LiteralPath $entry.ExitCodePath -Raw).Trim()
                    if ($raw -match "^-?\d+$") { $code = [int]$raw }
                }
                $active.RemoveAt($index)
                if ($null -eq $code -or $code -ne 0) {
                    $display = if ($null -eq $code) { "MISSING" } else { $code }
                    $stderrTail = @(Get-Content $entry.Stderr -Tail 50 -ErrorAction SilentlyContinue)
                    $stdoutTail = @(Get-Content $entry.Stdout -Tail 30 -ErrorAction SilentlyContinue)
                    throw "P3.2 run failed: split=$($entry.Item.Split) heldout=$($entry.Item.Heldout) seed=$($entry.Item.Seed) exit_code=$display`nSTDERR:`n$($stderrTail -join [Environment]::NewLine)`nSTDOUT:`n$($stdoutTail -join [Environment]::NewLine)"
                }
                Write-Host "[p3.2] completed split=$($entry.Item.Split) heldout=$($entry.Item.Heldout) seed=$($entry.Item.Seed)"
            }
        }
    }
    if ($Split -eq "all" -and $Heldout -eq "all" -and $Seed -eq "all") {
        python -m tools.run_round2_p3_arpl_style --collect
        if ($LASTEXITCODE -ne 0) { throw "Round-2 P3.2 collection failed." }
    }
    Write-Host "[p3.2] requested matrix PASS"
}
finally {
    foreach ($entry in @($active)) {
        if (-not $entry.Process.HasExited) { Stop-Process -Id $entry.Process.Id -Force }
    }
    Pop-Location
}
