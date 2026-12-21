# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue.ps1 -Only H1_hold_3
# and on the PC:  .\scripts\run_queue.ps1 -Skip H1_hold_3
# A run with `restore_from` continues from the last checkpoint of that run with the same seed in this series (latest
# folder): keep both items of one seed on the same machine, the earlier one comes first in $runs.
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Goal and hold H1 (2026-12-21): walking to the goals (turns up to 60 deg) and standing 2 s at each of them in the rest
# pose (fitness goal_hold_x_height), restored from the best walker of curriculum C1 ($c1Checkpoint, the same for
# every seed), clock sin_cos 3.0 Hz, centred joint inputs, PD25_t18_clock_mid.ini, 300 generations.
# A run with its own `seeds` runs only for those seeds, with its own `generations` that many generations, and with
# `restore` continues from that checkpoint (relative to results/) instead of $restore.
$c1Checkpoint = "curriculum_C1_2026-12-20/C1_a60_3_2026-12-21_06-21-52/neat-checkpoint-290"  # validated gen 289
$runs = @(
    @{ name = "H1_hold"; config = "tconfig_goal_a60_clock_sc30_c_hold.yaml"; neat = "PD25_t18_clock_mid.ini"; restore = $c1Checkpoint }
)
$series = "hold_H1_2026-12-21"   # subdirectory of results/ for all runs of this queue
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

# .\scripts\run_queue.ps1 -Only sym_walk_1,sym_walk_2,sym_walk_3,sym_bound_3