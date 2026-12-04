# Runs training experiments one after another (each starts when the previous one has finished).
# Run from the repository root:  .\scripts\run_queue.ps1
# Output of every run goes to logs/<name>_<seed>.log; a failed run does not stop the queue.
# Before leaving the computer: disable sleep on AC power (powercfg /change standby-timeout-ac 0)
# and restore it afterwards; check that Windows Update has no restart scheduled.

$runs = @(
    @{ name = "U_t30"; config = "tconfig_F1.yaml"; neat = "U_t30.ini" },
    @{ name = "U_t12"; config = "tconfig_F1.yaml"; neat = "U_t30.ini" },
    @{ name = "PD25_t30"; config = "tconfig_F1.yaml"; neat = "PD25_t30.ini" },
    @{ name = "PD25_t11"; config = "tconfig_F1.yaml"; neat = "PD25_t11.ini" },
    @{ name = "FD_t30"; config = "tconfig_F1.yaml"; neat = "FD_t30.ini" },
    @{ name = "FD_t11"; config = "tconfig_F1.yaml"; neat = "FD_t11.ini" },
)
$seeds = @(1, 2, 3)          # e.g. @(1, 2, 3) for several seeds per variant
$generations = 100
$workers = 12

New-Item -ItemType Directory -Force -Path logs | Out-Null

foreach ($seed in $seeds) {
    foreach ($run in $runs) {
        $log = "logs/$($run.name)_$seed.log"
        Write-Host "$(Get-Date -Format T)  start $($run.name), seed $seed"
        uv run python scripts/train.py --train_config $run.config --neat_config $run.neat `
            --seed $seed --generations $generations --workers $workers --name $run.name *> $log
        if ($LASTEXITCODE -ne 0) { Write-Host "  FAILED (exit $LASTEXITCODE), see $log" }
        else { Write-Host "$(Get-Date -Format T)  done  $($run.name), seed $seed" }
    }
}
Write-Host "$(Get-Date -Format T)  all runs finished"
