# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue.ps1 -Only E2_sym_c_1,E2_sym_c_2,E2_sym_c_3
# and on the PC:  .\scripts\run_queue.ps1 -Skip E2_sym_c_1,E2_sym_c_2,E2_sym_c_3
# A run with `restore_from` continues from the last checkpoint of that run with the same seed in this series (latest
# folder): keep both items of one seed on the same machine, the earlier one comes first in $runs.
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Series E2 (2026-12-19), all with the clock sin_cos 3.0 Hz and centred joint inputs (_c files) at stage 0 (flat, goals
# in a straight line), 300 generations:
# - E2_walk_c: walking restored from the population of the standing stage ($standCheckpoint, the same for every seed),
# - E2_ctrl_c: the control, the same walking from scratch (differs only by the standing stage),
# - E2_sym_c: walking from scratch with the trot symmetry imposed by the controller (3 outputs).
# Mutations of all three halfway between PD25 and the standing stage (U_t18_clock_null.ini): the _mid.ini files,
# weight_mutate_power 0.25 (0.5 / 0.1), bias_mutate_rate 0.1 (0.2 / 0) and bias_mutate_power 0.25.
# A run with its own `seeds` runs only for those seeds, with its own `generations` that many generations, and with
# `restore` continues from that checkpoint (relative to results/) instead of $restore.
# checkpoint of the standing stage chosen with scripts/stand_check.py (2026-12-19)
$standCheckpoint = "stand_2026-12-18/stand_s25_2_2026-12-19_11-38-08/neat-checkpoint-130"  # best: 8/12 joints, 0.765 (stand_check)
$runs = @(
    @{ name = "E2_walk_c"; config = "tconfig_goal_clock_sc30_c.yaml"; neat = "PD25_t18_clock_mid.ini"; restore = $standCheckpoint },
    @{ name = "E2_ctrl_c"; config = "tconfig_goal_clock_sc30_c.yaml"; neat = "PD25_t18_clock_mid.ini"; seeds = @(1, 2) },
    @{ name = "E2_sym_c"; config = "tconfig_goal_clock_sc30_sym_c.yaml"; neat = "PD25_t18_clock_sym_mid.ini" }
)
$series = "E2_2026-12-19"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2, 3)       # e.g. @(1, 2, 3) for several seeds per variant
# population to continue from (relative to results/) for runs without their own restore; $null starts from scratch
$restore = $null
$generations = 300
$workers = 12

New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($seed in $seeds) {
    foreach ($run in $runs) {
        $item = "$($run.name)_$seed"
        if ($run.seeds -and -not ($run.seeds -contains $seed)) { continue }
        if (($Only.Count -gt 0 -and -not ($Only -contains $item)) -or ($Skip -contains $item)) { continue }
        $log = "logs/$($run.name)_$seed.log"
        Write-Host "$(Get-Date -Format T)  start $($run.name), seed $seed"
        $runRestore = if ($run.restore) { $run.restore } else { $restore }
        if ($runRestore -and -not (Test-Path "results/$runRestore" -PathType Leaf)) {
            Write-Host "  SKIPPED $item`: checkpoint results/$runRestore not found"; continue
        }
        $restoreArgs = if ($runRestore) { @("--restore", $runRestore) } else { @() }
        if ($run.restore_from) {
            $source = Get-ChildItem "results/$series" -Directory -Filter "$($run.restore_from)_$($seed)_*" -ErrorAction SilentlyContinue |
                Sort-Object Name | Select-Object -Last 1
            $checkpoint = if ($source) {
                Get-ChildItem $source.FullName -Filter "neat-checkpoint-*" |
                    Sort-Object { [int]($_.Name -replace "^neat-checkpoint-", "") } | Select-Object -Last 1
            }
            if (-not $checkpoint) { Write-Host "  SKIPPED: no checkpoint of $($run.restore_from)_$seed in results/$series"; continue }
            $restoreArgs = @("--restore", "$series/$($source.Name)/$($checkpoint.Name)")
            Write-Host "  restoring $series/$($source.Name)/$($checkpoint.Name)"
        }
        $runGenerations = if ($run.generations) { $run.generations } else { $generations }
        uv run python scripts/train.py --train_config $run.config --neat_config $run.neat @restoreArgs `
            --seed $seed --generations $runGenerations --workers $workers --name $run.name --series $series *> $log
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (exit $LASTEXITCODE), see $log" }
        else { Write-Host "$(Get-Date -Format T)  done  $($run.name), seed $seed" }
    }
}
Write-Host "$(Get-Date -Format T)  all runs finished"
