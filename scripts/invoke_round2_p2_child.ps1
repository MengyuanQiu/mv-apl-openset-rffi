[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$Config,
    [Parameter(Mandatory = $true)]
    [string]$HeldoutView,
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [Parameter(Mandatory = $true)]
    [string]$ExitCodePath,
    [switch]$Cpu
)

$ErrorActionPreference = "Stop"
$childExitCode = 1
try {
    foreach ($relativePath in @($Config, $RunDir, $ExitCodePath)) {
        if ([System.IO.Path]::IsPathRooted($relativePath)) {
            throw "Round-2 P2 child paths must be project-relative: $relativePath"
        }
    }
    if ($HeldoutView -notin @("A", "B", "C", "D", "E", "F")) {
        throw "Unsupported heldout view: $HeldoutView"
    }
    $projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
    Push-Location $projectRoot
    try {
        $env:PYTHONIOENCODING = "utf-8"
        $env:PYTHONPATH = (Resolve-Path "..\DZZ\dataset").Path
        if ($Cpu) { $env:CUDA_VISIBLE_DEVICES = "" }
        python -m radar_rffi_sim.src.lora_multiview_train `
            --config $Config `
            --method A5_mv_aug_positive_weighted `
            --split-id s0 `
            --heldout-view $HeldoutView `
            --seed 42
        if ($LASTEXITCODE -ne 0) {
            throw "P2 training/evaluation failed with exit code $LASTEXITCODE"
        }
        $checkpoint = Join-Path $RunDir "final_model.pt"
        $oscrOutput = Join-Path $RunDir "eval_final\round2_oscr.json"
        $oscrArgs = @(
            "tools\compute_primary_oscr.py",
            "--config", $Config,
            "--checkpoint", $checkpoint,
            "--output", $oscrOutput,
            "--num-workers", "0"
        )
        if ($Cpu) { $oscrArgs += "--cpu" }
        python @oscrArgs
        if ($LASTEXITCODE -ne 0) {
            throw "P2 OSCR evaluation failed with exit code $LASTEXITCODE"
        }
        $childExitCode = 0
    }
    finally {
        Pop-Location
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
