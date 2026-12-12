"""Validation of the best genomes of a run on a fixed set of goal routes (2026-12-12).

With `new_goals_every_generation` every generation is trained on one route of its own, so the best
genome of a generation is the best on that single route: often a genome that met an easy route, and
the winner (best of the last generation) is not the best walker of the run. Here the best genomes of
chosen generations are simulated again on the same `paths` routes, which no training generation saw,
and compared by the mean fitness over them.

The routes are the goal seeds VALIDATION_SEED_BASE + 0, 1, ..., far from every training goal seed
(run seed * 100 000 + generation, see training/goals.generation_goal_seed), so they are the same for
every run and every genome. The turn angle of the routes is the run's own unless `max_turn_angle`
is given (to test a genome on easier or harder routes than it was trained on).
"""

import csv
import math
from dataclasses import asdict, dataclass, fields, replace
from multiprocessing import Pool
from pathlib import Path

from neat_walking_robot.analysis.replay import simulate_episodes
from neat_walking_robot.training.episode import EndReason

VALIDATION_SEED_BASE = 1_000_000_000


def validation_seeds(paths: int) -> list[int]:
    if paths < 1:
        raise ValueError(f"paths must be at least 1, got {paths}")
    return [VALIDATION_SEED_BASE + k for k in range(paths)]


@dataclass(frozen=True)
class ValidationRecord:
    generation: int
    genome_key: int
    saved_fitness: float  # fitness in training, on the generation's own route
    mean_fitness: float  # over the validation routes
    min_fitness: float
    mean_goals: float  # goals reached, mean over the routes
    early_ends: int  # routes ended before the time limit (fall, body contact or wall)
    mean_height: float  # trunk above the ground, mean over the routes of the per-episode means [m]
    body_contact_share: float  # mean over the routes of the per-episode shares
    paths: int


VALIDATION_FIELDS = [f.name for f in fields(ValidationRecord)]


def with_turn_angle(run, max_turn_angle: float | None):
    """The run with another turn angle of the goal routes [rad]; None keeps the run's own."""
    if max_turn_angle is None:
        return run
    config = run.training_config
    goal = config.episode_params.goal
    if goal is None:
        raise ValueError("the run has no goal task, so it has no turn angle to change")
    goal = replace(goal, max_turn_angle=max_turn_angle)
    config = replace(config, episode_params=replace(config.episode_params, goal=goal))
    return replace(run, training_config=config)


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else math.nan


def _summarize(generation: int, genome, outcomes: list) -> ValidationRecord:
    """One record from the (metrics, fitness) of the genome on every route."""
    fitnesses = [fitness for _, fitness in outcomes]
    metrics = [m for m, _ in outcomes]
    return ValidationRecord(
        generation=generation,
        genome_key=genome.key,
        saved_fitness=float(genome.fitness),
        mean_fitness=float(_mean(fitnesses)),
        min_fitness=float(min(fitnesses)),
        mean_goals=float(_mean(m.goals_reached for m in metrics)),
        early_ends=sum(m.end_reason != EndReason.TIME_LIMIT for m in metrics),
        mean_height=float(_mean(_mean(m.body_height_list) for m in metrics)),
        body_contact_share=float(_mean(_mean(m.body_contact_detection_list) for m in metrics)),
        paths=len(outcomes),
    )


def _simulate_chunk(args):
    run, jobs = args
    return simulate_episodes(run, jobs)


def validate_genomes(run, generations: list[int], paths: int = 10, max_turn_angle: float | None = None,
                     workers: int = 1) -> list[ValidationRecord]:
    """One ValidationRecord per generation (in the given order): its best genome on `paths` routes.

    A genome kept by elitism over several generations is simulated only once per route. With
    workers > 1 the episodes are split between processes, each with its own DIRECT server.
    """
    n = len(run.best_genomes)
    bad = [g for g in generations if not 0 <= g < n]
    if bad:
        raise ValueError(f"generations {bad} outside the run's 0-{n - 1}")
    run = with_turn_angle(run, max_turn_angle)
    seeds = validation_seeds(paths)
    unique = {}
    for g in generations:
        unique.setdefault(run.best_genomes[g].key, run.best_genomes[g])
    jobs = [(genome, seed) for genome in unique.values() for seed in seeds]

    if workers > 1:
        chunks = [jobs[i::workers] for i in range(workers)]
        with Pool(processes=workers) as pool:
            results = {}
            for part in pool.map(_simulate_chunk, [(run, chunk) for chunk in chunks if chunk]):
                results.update(part)
    else:
        results = simulate_episodes(run, jobs)

    records = []
    for g in generations:
        genome = run.best_genomes[g]
        records.append(_summarize(g, genome, [results[genome.key, seed] for seed in seeds]))
    return records


def best_candidate(records: list[ValidationRecord]) -> ValidationRecord:
    """The record with the highest mean fitness on the validation routes (the earlier generation on a tie)."""
    if not records:
        raise ValueError("no records")
    return max(records, key=lambda r: (r.mean_fitness, -r.generation))


def write_validation(path: Path, records: list[ValidationRecord]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=VALIDATION_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)
