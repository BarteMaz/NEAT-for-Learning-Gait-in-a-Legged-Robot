"""Physical metrics of the best genome of every generation, simulated again.

During training the workers send back only the fitness (one number), so the distance, the
duration and the end reason of the best genomes are not saved. Here every best genome is
simulated once more, headless, with the run's own TrainingConfig. Consecutive generations often
share the best genome (elitism keeps its key), so every genome key is simulated only once.

On the machine that trained the run the replay is bit-identical (deterministicOverlappingPairs);
on another machine (other PyBullet build) the results may differ. Every record therefore keeps
the saved and the replayed fitness, and `fitness_mismatches` counts the generations where they
differ. The records are cached in results/<series>/<run>/best_metrics.csv.
"""

import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import neat
import pybullet as p

from neat_walking_robot.analysis.runs import load_run
from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training.episode import EpisodeMetrics, run_episode
from neat_walking_robot.training.evaluation import make_policy
from neat_walking_robot.training.fitness import FITNESS

CACHE_FILE = "best_metrics.csv"


@dataclass(frozen=True)
class ReplayRecord:
    generation: int
    genome_key: int
    saved_fitness: float
    replayed_fitness: float
    max_distance: float
    duration: float
    toes_path_length: float
    end_reason: str
    mean_duty_factor: float
    touchdowns: int


RECORD_FIELDS = [f.name for f in fields(ReplayRecord)]


def create_network(genome, neat_config: neat.Config):
    if neat_config.genome_config.feed_forward:
        return neat.nn.FeedForwardNetwork.create(genome, neat_config)
    return neat.nn.RecurrentNetwork.create(genome, neat_config)


def simulate_genomes(run, genomes) -> dict[int, tuple[EpisodeMetrics, float]]:
    """(metrics, fitness) of every genome, keyed by genome key; one DIRECT server for all."""
    config = run.training_config
    client = p.connect(p.DIRECT)
    try:
        prepare_simulation(config.simulation_data, client)
        env = create_environment(config.env_type, config.env_data, client, config.seed)
        robot = Robot(config.robot_spec, env.get_starting_pos(), client)
        fitness_function = FITNESS[config.fitness_function]
        results = {}
        for genome in genomes:
            if genome.key in results:
                continue
            policy = make_policy(create_network(genome, run.neat_config))
            metrics = run_episode(robot, env, policy, config.simulation_data.dt, config.episode_params)
            results[genome.key] = (metrics, fitness_function(metrics, config.fitness_params))
        return results
    finally:
        p.disconnect(physicsClientId=client)


def _record(generation: int, genome, metrics: EpisodeMetrics, fitness: float) -> ReplayRecord:
    duty = metrics.duty_factor.values()
    return ReplayRecord(
        generation=generation,
        genome_key=genome.key,
        saved_fitness=float(genome.fitness),
        replayed_fitness=float(fitness),
        max_distance=float(metrics.max_distance),
        duration=float(metrics.duration),
        toes_path_length=float(metrics.toes_path_length),
        end_reason=metrics.end_reason.name,
        mean_duty_factor=float(sum(duty) / len(duty)) if duty else math.nan,
        touchdowns=int(sum(metrics.touchdowns.values())),
    )


def _read_cache(path: Path) -> list[ReplayRecord]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    types = {f.name: f.type for f in fields(ReplayRecord)}  # int, float or str
    return [ReplayRecord(**{k: types[k](v) for k, v in row.items()}) for row in rows]


def _write_cache(path: Path, records: list[ReplayRecord]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(asdict(r) for r in records)


def replay_best_genomes(run, use_cache: bool = True) -> list[ReplayRecord]:
    """One ReplayRecord per generation of a RunData (cached in the run directory)."""
    cache = run.path / CACHE_FILE
    if use_cache and cache.exists():
        records = _read_cache(cache)
        keys = [genome.key for genome in run.best_genomes]
        if [r.genome_key for r in records] == keys:
            return records

    results = simulate_genomes(run, run.best_genomes)
    records = [
        _record(generation, genome, *results[genome.key])
        for generation, genome in enumerate(run.best_genomes)
    ]
    _write_cache(cache, records)
    return records


def replay_run(run_dir: Path, use_cache: bool = True) -> list[ReplayRecord]:
    """replay_best_genomes for a run directory; a top-level function, so a process pool can call it."""
    return replay_best_genomes(load_run(run_dir), use_cache=use_cache)


def fitness_mismatches(records: list[ReplayRecord], rel: float = 1e-9) -> int:
    """Generations whose replayed fitness differs from the saved one (another machine or a bug)."""
    return sum(
        1 for r in records if not math.isclose(r.saved_fitness, r.replayed_fitness, rel_tol=rel, abs_tol=1e-12)
    )
