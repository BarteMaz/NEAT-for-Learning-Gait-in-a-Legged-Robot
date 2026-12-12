# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

$runs = @(
    @{ name = "GP_a30"; config = "tconfig_goal_a30.yaml"; neat = "PD25_t18.ini" }
)
$series = "flat_stage_1_2026-12-12"   # subdirectory of results/ for all runs of this queue
$seeds = @(1, 2)          # e.g. @(1, 2, 3) for several seeds per variant
$generations = 300
$workers = 12

New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($seed in $seeds) {
    foreach ($run in $runs) {
        $log = "logs/$($run.name)_$seed.log"
        Write-Host "$(Get-Date -Format T)  start $($run.name), seed $seed"
        uv run python scripts/train.py --train_config $run.config --neat_config $run.neat `
            --restore "flat_stage_0_2026-12-11/flat_stage_GP_1_2026-12-11_14-06-02/neat-checkpoint-300" `
            --seed $seed --generations $generations --workers $workers --name $run.name --series $series *> $log
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (exit $LASTEXITCODE), see $log" }
        else { Write-Host "$(Get-Date -Format T)  done  $($run.name), seed $seed" }
    }
}
Write-Host "$(Get-Date -Format T)  all runs finished"
