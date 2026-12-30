# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue_K1.ps1
# Split between machines by "<name>_<seed>" items, e.g. on the laptop:  .\scripts\run_queue_K1.ps1 -Only K1_a60_scratch_3
# and on the PC:  .\scripts\run_queue_K1.ps1 -Skip K1_a60_scratch_3
# A run with `restore_from` continues from the last checkpoint of that run with the same seed in this series (latest
# folder): keep both items of one seed on the same machine, the earlier one comes first in $runs.
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

param(
    [string[]]$Only = @(),   # run only these "<name>_<seed>" items
    [string[]]$Skip = @()    # run everything but these "<name>_<seed>" items
)

# Curriculum K1 (2026-12-27): does one network per leg learn to turn and to correct its direction? S05_t18_leg.ini
# (population 100), new goals every generation, the same fitness and ends of the episode as F_leg.
#   K1_a30          turns up to 30 deg, from generation 50 of F_leg (final_2026-12-27) with the same seed
#   K1_a60          turns up to 60 deg, from the end of K1_a30 with the same seed
#   K1_a60_scratch  control without the curriculum: 60 deg from generation 0, the same budget (50 + 100 + 100)
# A run with its own `seeds` runs only for those seeds, with its own `generations` that many generations, and with
# `restore` continues from that checkpoint (relative to results/) instead of $restore.
$runs = @(
    @{ name = "K1_a30"; config = "tconfig_final_pos_leg_a30.yaml"; neat = "S05_t18_leg.ini"; seeds = @(1); restore = "final_2026-12-27/F_leg_1_2026-12-27_13-48-45/neat-checkpoint-50" },
    @{ name = "K1_a30"; config = "tconfig_final_pos_leg_a30.yaml"; neat = "S05_t18_leg.ini"; seeds = @(2); restore = "final_2026-12-27/F_leg_2_2026-12-27_14-47-20/neat-checkpoint-50" },
    @{ name = "K1_a30"; config = "tconfig_final_pos_leg_a30.yaml"; neat = "S05_t18_leg.ini"; seeds = @(3); restore = "final_2026-12-27/F_leg_3_2026-12-27_15-40-27/neat-checkpoint-50" },
    @{ name = "K1_a60"; config = "tconfig_final_pos_leg_a60.yaml"; neat = "S05_t18_leg.ini"; restore_from = "K1_a30" },
    @{ name = "K1_a60_scratch"; config = "tconfig_final_pos_leg_a60.yaml"; neat = "S05_t18_leg.ini"; generations = 250 }
)
$series = "curriculum_K1_2026-12-27"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2, 3)       # e.g. @(1, 2, 3) for several seeds per variant
# population to continue from (relative to results/) for runs without their own restore; $null starts from scratch
$restore = $null
$generations = 100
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
