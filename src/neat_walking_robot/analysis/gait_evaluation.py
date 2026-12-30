"""Official gait metrics of chosen genomes and of the hand-made baselines on the validation routes
(2026-12-17).

A Candidate is a genome of a run (its own TrainingConfig decides the world, the episode and the
fitness) or a baseline policy ("trot", "stand") run in a given TrainingConfig. Every candidate goes
through the same goal routes as analysis/validation.py (seeds VALIDATION_SEED_BASE + k), recorded by
GaitRecorder after every physics step; evaluate() returns one GaitMetrics per (candidate, route).
The turn angle of the routes and the seed of the terrain can be changed for all candidates.
"""

import csv
import math
from collections import Counter
from dataclasses import asdict, dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as p

from neat_walking_robot.analysis.baselines import TROT, standing_policy, trot_policy
from neat_walking_robot.analysis.gait_metrics import (
    GAIT_FIELDS,
    GaitMetrics,
    GaitRecorder,
    gait_metrics,
)
from neat_walking_robot.analysis.replay import create_network
from neat_walking_robot.analysis.validation import validation_seeds
from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import (
    FITNESS,
    TrainingConfig,
    make_policy,
    run_episode,
)

BASELINES = ("trot", "stand")


@dataclass(frozen=True)
class Candidate:
    name: str
    config: TrainingConfig
    genome: object | None = None
    neat_config: object | None = None
    baseline: str | None = None  # one of BASELINES when there is no genome

    def __post_init__(self):
        if (self.genome is None) == (self.baseline is None):
            raise ValueError(f"{self.name}: give either a genome or a baseline")
        if self.baseline is not None and self.baseline not in BASELINES:
            raise ValueError(f"{self.name}: unknown baseline {self.baseline!r}, expected one of {BASELINES}")
        if self.genome is not None and self.neat_config is None:
            raise ValueError(f"{self.name}: a genome needs its NEAT config")


def genome_candidate(run, generation: int | None = None, name: str | None = None) -> Candidate:
    """The best genome of a generation of a run (the last generation when None)."""
    generation = len(run.best_genomes) - 1 if generation is None else generation
    if not 0 <= generation < len(run.best_genomes):
        raise ValueError(f"{run.path.name}: generation {generation} outside 0-{len(run.best_genomes) - 1}")
    return Candidate(name=name or f"{run.path.name}:{generation}", config=run.training_config,
                     genome=run.best_genomes[generation], neat_config=run.neat_config)


def with_turn_angle(config: TrainingConfig, max_turn_angle: float | None) -> TrainingConfig:
    """The config with another turn angle of the goal routes [rad]; None keeps its own."""
    goal = config.episode_params.goal
    if max_turn_angle is None or goal is None:
        return config
    goal = replace(goal, max_turn_angle=max_turn_angle)
    return replace(config, episode_params=replace(config.episode_params, goal=goal))


def _policy(candidate: Candidate, robot: Robot, config: TrainingConfig):
    if candidate.genome is not None:
        return make_policy(create_network(candidate.genome, candidate.neat_config), config.episode_params)
    if candidate.baseline == "trot":
        return trot_policy(robot, config.simulation_data.dt, config.episode_params.k, **TROT)
    return standing_policy()


def simulate(candidate: Candidate, seeds: list[int], terrain_seed: int | None = None) -> list[tuple[str, int, float, GaitMetrics]]:
    """(name, goal seed, fitness, gait metrics) of the candidate on every route; one DIRECT server.
    The terrain comes from `terrain_seed`, or from the seed of the candidate's run when None."""
    config = candidate.config
    dt, k = config.simulation_data.dt, config.episode_params.k
    client = p.connect(p.DIRECT)
    try:
        prepare_simulation(config.simulation_data, client)
        env = create_environment(config.env_type, config.env_data, client,
                                 config.seed if terrain_seed is None else terrain_seed)
        robot = Robot(config.robot_spec, env.get_starting_pos(), client)
        fitness_function = FITNESS[config.fitness_function]
        rows = []
        for seed in seeds:
            recorder = GaitRecorder(robot)
            metrics = run_episode(robot, env, _policy(candidate, robot, config), dt, config.episode_params,
                                  goal_seed=seed, recorder=recorder)
            rows.append((candidate.name, seed, float(fitness_function(metrics, config.fitness_params)),
                         gait_metrics(recorder.recording(dt, k), metrics)))
        return rows
    finally:
        p.disconnect(physicsClientId=client)


def _simulate_job(args):
    return simulate(*args)


def evaluate(candidates: list[Candidate], paths: int, max_turn_angle: float | None = None,
             terrain_seed: int | None = None, workers: int = 1) -> list[tuple[str, int, float, GaitMetrics]]:
    """Rows of every candidate on every validation route, in the order of candidates and routes."""
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"candidate names must be unique: {names}")
    candidates = [replace(c, config=with_turn_angle(c.config, max_turn_angle)) for c in candidates]
    seeds = validation_seeds(paths)
    parts = max(1, min(workers, paths))
    jobs = [(c, seeds[i::parts], terrain_seed) for c in candidates for i in range(parts) if seeds[i::parts]]
    if workers > 1:
        with Pool(processes=workers) as pool:
            results = pool.map(_simulate_job, jobs, chunksize=1)
    else:
        results = [_simulate_job(job) for job in jobs]
    order = {(name, seed): i for i, (name, seed) in enumerate((n, s) for n in names for s in seeds)}
    return sorted((row for part in results for row in part), key=lambda row: order[row[0], row[1]])


def _numeric(values) -> list[float]:
    return [float(v) for v in values]


def summarize(rows: list[tuple[str, int, float, GaitMetrics]]) -> list[dict]:
    """One row per candidate: mean and std over the routes of every numeric metric (NaN ignored), the
    share of early ends and the most common gait with its share."""
    summary = []
    for name in dict.fromkeys(row[0] for row in rows):
        mine = [row for row in rows if row[0] == name]
        record = {"candidate": name, "paths": len(mine)}
        fitness = np.array(_numeric(row[2] for row in mine))
        record["fitness_mean"], record["fitness_std"] = float(np.mean(fitness)), float(np.std(fitness))
        for field in GAIT_FIELDS:
            values = [getattr(row[3], field) for row in mine]
            if field == "gait":
                gait, count = Counter(values).most_common(1)[0]
                record["gait_mode"], record["gait_mode_share"] = gait, count / len(values)
                continue
            if field == "early_end":
                record["early_end_share"] = sum(values) / len(values)
                continue
            array = np.array(_numeric(values))
            valid = array[~np.isnan(array)]
            record[f"{field}_mean"] = float(valid.mean()) if valid.size else math.nan
            record[f"{field}_std"] = float(valid.std()) if valid.size else math.nan
        summary.append(record)
    return summary


def write_rows(path: Path, rows: list[tuple[str, int, float, GaitMetrics]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate", "goal_seed", "fitness", *GAIT_FIELDS])
        writer.writeheader()
        for name, seed, fitness, metrics in rows:
            writer.writerow({"candidate": name, "goal_seed": seed, "fitness": fitness, **asdict(metrics)})


def write_summary(path: Path, summary: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
