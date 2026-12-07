"""Figures comparing training runs, saved to figures/<out>/.

Runs are chosen by glob patterns on the names of the run directories in the given series
(results/<series>/, one or more) and grouped by the --name they were trained with (one group = one
variant, its seeds together).

Always written:
    best_fitness.pdf/.png    best (and mean) fitness per generation, one panel per variant
    best_fitness_shared.pdf/.png  only if all variants use the same fitness function: medians of
                             the best and mean fitness of all variants on shared axes
    best_structure.pdf/.png  structure of the best genome per generation, variants together
    summary.csv              one row per run: final fitness, structure, species, run time
With --replay (simulates the best genome of every generation again; cached per run in
results/<series>/<run>/best_metrics.csv):
    best_replay.pdf/.png     distance, episode duration and mean trunk height of the best genome
                             per generation
    and the replay columns in summary.csv (also the share of steps with a body contact and the
    height score H of distance_x_height) (the replay is exact only on the machine that trained
    the run; fitness_mismatches counts the generations where it is not).

Example:
    uv run python scripts/plot_runs.py --series fitness_series_2026-12-03 --runs "F0_*" "F1_*" "F2_*" --out fitness_series_2026-12-03 --replay --workers 9
    uv run python scripts/plot_runs.py --series neat_series_F1_2026-12-04 fitness_series_2026-12-03 --runs "U_t18_*" "F1_*" --out cmp
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

from neat_walking_robot.analysis import (
    find_runs,
    group_runs,
    load_run,
    plot_best_fitness,
    plot_best_fitness_shared,
    plot_replay,
    plot_structure,
    replay_run,
    save_figure,
    summary_rows,
    write_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results"
FIGURES_PATH = PROJECT_ROOT / "figures"


def main(arguments):
    run_dirs = find_runs([RESULTS_PATH / series for series in arguments.series], arguments.runs)
    runs = [load_run(d) for d in run_dirs]
    groups = group_runs(runs)
    for name, members in groups.items():
        print(f"{name}: {', '.join(r.path.name for r in members)}")

    out = FIGURES_PATH / arguments.out
    out.mkdir(parents=True, exist_ok=True)
    written = save_figure(plot_best_fitness(groups), out / "best_fitness")
    if len({r.training_config.fitness_function for r in runs}) == 1:
        written += save_figure(plot_best_fitness_shared(groups), out / "best_fitness_shared")
    written += save_figure(plot_structure(groups), out / "best_structure")

    replays = None
    if arguments.replay:
        use_cache = not arguments.no_cache
        if arguments.workers > 1:
            with Pool(min(arguments.workers, len(run_dirs))) as pool:
                records = pool.starmap(replay_run, [(d, use_cache) for d in run_dirs])
        else:
            records = [replay_run(d, use_cache) for d in run_dirs]
        replays = dict(zip(run_dirs, records))
        written += save_figure(plot_replay(groups, replays), out / "best_replay")

    write_summary(summary_rows(runs, replays), out / "summary.csv")
    written.append(out / "summary.csv")
    for path in written:
        print(f"written: {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="+", required=True,
                        help="subdirectories of results/ to search for the runs, e.g. neat_series_F1_2026-12-04")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="glob patterns of run directory names in the series, e.g. \"F1_*\"")
    parser.add_argument("--out", type=str, required=True, help="subdirectory of figures/ for this comparison")
    parser.add_argument("--replay", action="store_true",
                        help="simulate the best genome of every generation (distance, duration)")
    parser.add_argument("--no_cache", action="store_true", help="ignore results/<series>/<run>/best_metrics.csv")
    parser.add_argument("--workers", type=int, default=1, help="processes for --replay (one run each)")
    main(parser.parse_args())
