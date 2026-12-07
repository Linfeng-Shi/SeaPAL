param(
    [string]$PythonBin = "D:\shilinfeng\miniconda3\envs\torch22\python.exe",
    [string]$Device = "cuda"
)

$ErrorActionPreference = "Continue"
$env:PYTHONWARNINGS = "ignore"

$ProjectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$OutputRoot = Join-Path $PSScriptRoot "outputs\formal_direct_matched_t64_p64_bs62_seed2026"
$LogRoot = Join-Path $OutputRoot "logs"
New-Item -ItemType Directory -Force -Path $OutputRoot, $LogRoot | Out-Null

$CommonArgs = @(
    "-u", "-m", "method.V21.run_experiment",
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

$Runs = @(
    @{
        Name = "task1_v21_t64_p64_bs62_seed2026"
        Args = @("--task", "task1")
    },
    @{
        Name = "task2_v21_sea4_to_sea5_t64_p64_bs62_seed2026"
        Args = @("--task", "task2", "--train-sea-state", "4", "--test-sea-states", "5")
    },
    @{
        Name = "task2_v21_sea5_to_sea4_t64_p64_bs62_seed2026"
        Args = @("--task", "task2", "--train-sea-state", "5", "--test-sea-states", "4")
    },
    @{
        Name = "task4_v21_sea4_t64_p64_bs62_seed2026"
        Args = @("--task", "task4", "--sea-states", "4")
    },
    @{
        Name = "task4_v21_sea5_t64_p64_bs62_seed2026"
        Args = @("--task", "task4", "--sea-states", "5")
    },
    @{
        Name = "task4_v21_sea4_5_t64_p64_bs62_seed2026"
        Args = @("--task", "task4", "--sea-states", "4,5")
    },
    @{
        Name = "task5_v21_t64_p64_bs62_seed2026"
        Args = @("--task", "task5")
    }
)

Push-Location $ProjectRoot
try {
    foreach ($Run in $Runs) {
        $LogPath = Join-Path $LogRoot ("{0}.log" -f $Run.Name)
        $Arguments = $CommonArgs + @("--run-name", $Run.Name) + $Run.Args
        Write-Host ("[{0}] starting {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Run.Name)
        & $PythonBin @Arguments 2>&1 | Tee-Object -FilePath $LogPath
        if ($LASTEXITCODE -ne 0) {
            throw "Training failed for $($Run.Name) with exit code $LASTEXITCODE"
        }
        Write-Host ("[{0}] completed {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Run.Name)
    }
}
finally {
    Pop-Location
}
