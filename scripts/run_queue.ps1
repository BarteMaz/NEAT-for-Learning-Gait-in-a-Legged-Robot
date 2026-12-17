# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue.ps1 -Only E1_sq30_3,E1_none_3
# and on the PC:  .\scripts\run_queue.ps1 -Skip E1_sq30_3,E1_none_3
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Series E1 (2026-12-17): clock inputs at stage 0 (flat, goals in a straight line), from scratch.
# The control without the clock needs only seed 3: seeds 1 and 2 are flat_stage_0_2026-12-11/flat_stage_GP_1 and _2
# (same tconfig_goal.yaml and PD25_t18.ini). A run with its own `seeds` runs only for those seeds.
$runs = @(
    @{ name = "E1_sc15"; config = "tconfig_goal_clock_sc15.yaml"; neat = "PD25_t18_clock.ini" },
    @{ name = "E1_sc30"; config = "tconfig_goal_clock_sc30.yaml"; neat = "PD25_t18_clock.ini" },
    @{ name = "E1_sq15"; config = "tconfig_goal_clock_sq15.yaml"; neat = "PD25_t18_clock.ini" },
    @{ name = "E1_sq30"; config = "tconfig_goal_clock_sq30.yaml"; neat = "PD25_t18_clock.ini" },
    @{ name = "E1_none"; config = "tconfig_goal.yaml"; neat = "PD25_t18.ini"; seeds = @(3) }
)
$series = "clock_E1_2026-12-17"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2, 3)       # e.g. @(1, 2, 3) for several seeds per variant
# population to continue from (relative to results/); $null starts from scratch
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
        $restoreArgs = if ($restore) { @("--restore", $restore) } else { @() }
        uv run python scripts/train.py --train_config $run.config --neat_config $run.neat @restoreArgs `
            --seed $seed --generations $generations --workers $workers --name $run.name --series $series *> $log
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (exit $LASTEXITCODE), see $log" }
        else { Write-Host "$(Get-Date -Format T)  done  $($run.name), seed $seed" }
    }
}
Write-Host "$(Get-Date -Format T)  all runs finished"
