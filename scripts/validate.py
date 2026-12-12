"""Choosing the best genome of a run by validation on fixed goal routes (analysis/validation.py).

The best genomes of the chosen generations are simulated on --paths routes that no generation was
trained on and ranked by the mean fitness over them. The table of all chosen generations is written
to results/<series>/<run>/validation_<angle>deg_<paths>paths.csv; the best candidate and the command
replaying it are printed.

Generations: the last --last ones (default 30), plus every --every-th one if given, or exactly the
ones listed with --generations.

Examples:
    uv run python scripts/validate.py --series flat_stage_1_2026-12-12 --run_name GP_a30_2_2026-12-12_12-07-36 --workers 12
    uv run python scripts/validate.py --series flat_stage_1_2026-12-12 --run_name GP_a30_2_2026-12-12_12-07-36 --last 50 --every 10 --max_turn_angle 60 --workers 12
"""

import argparse
import math
from pathlib import Path

from neat_walking_robot.analysis import (
    best_candidate,
    load_run,
    validate_genomes,
    write_validation,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TOP = 10  # rows of the printed ranking


def chosen_generations(n: int, last: int, every: int | None, listed: list[int] | None) -> list[int]:
    """Generations to validate, ascending: the listed ones, or the last `last` plus every `every`-th."""
    if listed:
        return sorted(set(listed))
    chosen = set(range(max(0, n - last), n))
    if every:
        chosen |= set(range(0, n, every))
    return sorted(chosen)


def main(arguments):
    run_dir = PROJECT_ROOT / "results" / arguments.series / arguments.run_name
    run = load_run(run_dir)
    generations = chosen_generations(run.generations, arguments.last, arguments.every, arguments.generations)
    goal = run.training_config.episode_params.goal
    angle = arguments.max_turn_angle if arguments.max_turn_angle is not None else (
        math.degrees(goal.max_turn_angle) if goal is not None else 0.0)
    max_turn_angle = None if arguments.max_turn_angle is None else math.radians(arguments.max_turn_angle)

    print(f"{run.label}: {len(generations)} generations x {arguments.paths} routes, turn angle {angle:g} deg")
    records = validate_genomes(run, generations, paths=arguments.paths, max_turn_angle=max_turn_angle,
                               workers=arguments.workers)
    out = run_dir / f"validation_{angle:g}deg_{arguments.paths}paths.csv"
    write_validation(out, records)

    print(f"\n{'gen':>4} {'key':>7} {'train':>7} {'mean':>7} {'min':>7} {'goals':>6} {'early':>6} {'height':>7} {'contact':>8}")
    for r in sorted(records, key=lambda r: -r.mean_fitness)[:TOP]:
        print(f"{r.generation:4d} {r.genome_key:7d} {r.saved_fitness:7.3f} {r.mean_fitness:7.3f} {r.min_fitness:7.3f} "
              f"{r.mean_goals:6.1f} {r.early_ends:3d}/{r.paths:<2d} {r.mean_height:7.3f} {r.body_contact_share:8.2f}")
    best = best_candidate(records)
    print(f"\nBest candidate: generation {best.generation} (genome {best.genome_key}), mean fitness "
          f"{best.mean_fitness:.3f}, {best.mean_goals:.1f} goals per route, {best.early_ends}/{best.paths} early ends")
    print(f"Table: {out}")
    print(f"Replay: uv run python scripts/replay.py --series {arguments.series} --run_name {arguments.run_name} "
          f"--generation {best.generation}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=str, required=True, help="subdirectory of results/ holding the run")
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--paths", type=int, default=20, help="number of validation routes")
    parser.add_argument("--last", type=int, default=30, help="validate the last N generations")
    parser.add_argument("--every", type=int, default=None, help="also every N-th generation from 0")
    parser.add_argument("--generations", type=int, nargs="+", default=None, help="exactly these generations")
    parser.add_argument("--max_turn_angle", type=float, default=None,
                        help="turn angle of the routes [deg]; default: the run's own")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    main(args)
