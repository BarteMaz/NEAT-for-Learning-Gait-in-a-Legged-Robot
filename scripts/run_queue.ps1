# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

$runs = @(
    @{ name = "fixed_base"; config = "fixed_base.yaml" },
    @{ name = "distance";   config = "tconfig_distance.yaml" },
    @{ name = "time";       config = "tconfig_time.yaml" },
    @{ name = "dist_time";  config = "tconfig_distance_and_time.yaml" }
)
$seeds = @(1, 2)          # e.g. @(1, 2, 3) for several seeds per variant
$neatConfig = "a1.ini"
$generations = 100
$workers = 12

New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($run in $runs) {
    foreach ($seed in $seeds) {
        $log = "logs/$($run.name)_$seed.log"
        Write-Host "$(Get-Date -Format T)  start $($run.name), seed $seed"
        uv run python scripts/train.py --train_config $run.config --neat_config $neatConfig `
            --seed $seed --generations $generations --workers $workers --name $run.name *> $log
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (exit $LASTEXITCODE), see $log" }
        else { Write-Host "$(Get-Date -Format T)  done  $($run.name), seed $seed" }
    }
}
Write-Host "$(Get-Date -Format T)  all runs finished"
