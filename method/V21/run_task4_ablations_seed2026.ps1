param(
    [string]$PythonBin = "D:\shilinfeng\miniconda3\envs\torch22\python.exe",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Stop"
$env:PYTHONWARNINGS = "ignore"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$OutputRoot = Join-Path $PSScriptRoot "outputs\ablations_task4_split_0p4_0p6_0_seed2026"
$LogRoot = Join-Path $OutputRoot "logs"
New-Item -ItemType Directory -Force -Path $OutputRoot, $LogRoot | Out-Null

$CommonArgs = @(
    "-u", "-m", "method.V21.run_task4_ablations",
    "--seq-len", "64",
    "--label-len", "64",
    "--pred-len", "64",
    "--batch-size", "62",
    "--eval-batch-size", "62",
    "--server-batch-override",
    "--seed", "2026",
    "--radar-journal-split-seed", "2026",
    "--device", $Device,
    "--output-root", $OutputRoot
)

$Ablations = @("full_v21", "no_llm", "time_llm_reprogramming", "time_llm_context")
$SeaSettings = @(
    @{ Tag = "sea4"; States = "4" },
    @{ Tag = "sea5"; States = "5" },
    @{ Tag = "sea4_5"; States = "4,5" }
)

Push-Location $ProjectRoot
try {
    foreach ($Ablation in $Ablations) {
        foreach ($Setting in $SeaSettings) {
            $Name = "task4_v21_ablation_{0}_{1}_split04_06_00_seed2026" -f $Ablation, $Setting.Tag
            $ResultPath = Join-Path $OutputRoot "$Name\tuning_result.json"
            if (Test-Path $ResultPath) {
                Write-Host "Skipping completed $Name"
                continue
            }
            $ResumeArgs = @()
            if (Test-Path (Join-Path $OutputRoot "$Name\checkpoints\last.pt")) {
                $ResumeArgs = @("--resume")
            }
            $LogPath = Join-Path $LogRoot "$Name.log"
            $Arguments = $CommonArgs + @(
                "--ablation", $Ablation,
                "--sea-states", $Setting.States,
                "--run-name", $Name
            ) + $ResumeArgs
            Write-Host "Starting $Name"
            & $PythonBin @Arguments 2>&1 | Tee-Object -FilePath $LogPath
            if ($LASTEXITCODE -ne 0) {
                throw "Training failed for $Name with exit code $LASTEXITCODE"
            }
        }
    }
}
finally {
    Pop-Location
}
