# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue.ps1 -Only F_leg_3
# and on the PC:  .\scripts\run_queue.ps1 -Skip F_leg_3
# A run with `restore_from` continues from the last checkpoint of that run with the same seed in this series (latest
# folder): keep both items of one seed on the same machine, the earlier one comes first in $runs.
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Final series (2026-12-27, the supervisor's recommendations): before and after the change of the outputs. All runs from
# scratch, population 100 (in the .ini files), 50 generations, goals straight ahead, the same fitness.
#   F_before         joint velocities, plain_tanh, end only on a tilt of the trunk (the setup of E2_ctrl_c)
#   F_before_strict  the same with the strict end (knees on the ground, low trunk): the effect of that rule alone
#   F_pos            rest pose + 0.6 rad * output, soft_tanh, strict end, 12 outputs
#   F_pos_noclock    F_pos without the clock inputs
#   F_leg            F_pos with one small network called once per leg (trot)
# A run with its own `seeds` runs only for those seeds, with its own `generations` that many generations, and with
# `restore` continues from that checkpoint (relative to results/) instead of $restore.
$runs = @(
    @{ name = "F_before";        config = "tconfig_goal_clock_sc30_c.yaml";    neat = "PD25_t18_clock_mid_p100.ini" },
    @{ name = "F_before_strict"; config = "tconfig_final_vel_strict.yaml";     neat = "PD25_t18_clock_mid_p100.ini" },
    @{ name = "F_pos";           config = "tconfig_final_pos.yaml";            neat = "S05_t18_clock.ini" },
    @{ name = "F_pos_noclock";   config = "tconfig_final_pos_noclock.yaml";    neat = "S05_t18.ini" },
    @{ name = "F_leg";           config = "tconfig_final_pos_leg.yaml";        neat = "S05_t18_leg.ini" }
)
$series = "final_2026-12-27"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2, 3)       # e.g. @(1, 2, 3) for several seeds per variant
# population to continue from (relative to results/) for runs without their own restore; $null starts from scratch
$restore = $null
$generations = 50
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
