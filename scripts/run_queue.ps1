# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue.ps1 -Only E2_sym_1,E2_sym_2
# and on the PC:  .\scripts\run_queue.ps1 -Skip E2_sym_1,E2_sym_2
# A run with `restore_from` continues from the last checkpoint of that run with the same seed in this series (latest
# folder): keep both items of one seed on the same machine, the earlier one comes first in $runs.
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Series E2 (2026-12-18), all with the clock sin_cos 3.0 Hz at stage 0 (flat, goals in a straight line):
# - E2_stand: standing with a kick at the start (100 generations), then E2_walk: walking restored from its last
#   checkpoint (300 generations, the E1_sc30 file),
# - E2_sym: walking from scratch with the trot symmetry imposed by the controller (3 outputs, 300 generations).
# The control is E1_sc30 of clock_E1_2026-12-17 (same walking file and NEAT config), not run again.
# A run with its own `seeds` runs only for those seeds, with its own `generations` that many generations.
$runs = @(
    @{ name = "E2_stand"; config = "tconfig_stand_clock_sc30.yaml"; neat = "PD25_t18_clock.ini"; generations = 100 },
    @{ name = "E2_walk"; config = "tconfig_goal_clock_sc30.yaml"; neat = "PD25_t18_clock.ini"; restore_from = "E2_stand" },
    @{ name = "E2_sym"; config = "tconfig_goal_clock_sc30_sym.yaml"; neat = "PD25_t18_clock_sym.ini" }
)
$series = "E2_2026-12-18"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2, 3)       # e.g. @(1, 2, 3) for several seeds per variant
# population to continue from (relative to results/) for runs without restore_from; $null starts from scratch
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
