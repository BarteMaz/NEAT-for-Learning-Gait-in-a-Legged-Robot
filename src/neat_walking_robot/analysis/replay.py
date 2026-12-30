"""Physical metrics of the best genome of every generation, simulated again.

During training the workers send back only the fitness (one number), so the distance, the
duration and the end reason of the best genomes are not saved. Here every best genome is
simulated once more, headless, with the run's own TrainingConfig. Consecutive generations often
share the best genome (elitism keeps its key), so every genome key is simulated only once.

On the machine that trained the run the replay is bit-identical (deterministicOverlappingPairs);
on another machine (other PyBullet build) the results may differ. Every record therefore keeps
the saved and the replayed fitness, and `fitness_mismatches` counts the generations where they
differ. The records are cached in results/<series>/<run>/best_metrics.csv.

Posture (2026-12-07): every record also keeps the mean height of the trunk above the ground and
the share of control steps with a body contact (a part other than the toes on the ground), both
over the steps actually run, and the height score H of the fitness `distance_x_height`
(see `height_score`), computed with the height thresholds of the run's own FitnessParams.

Goal task (2026-12-10): episodes are run with the run's seed as the goal seed, as in training
(evaluation.eval_genome), so a run with the goal task chases the same goals.

Toe paths (2026-12-10): besides the total, every record keeps the path of each toe, so the symmetry
of the toes in the diagnostic series (pairs, all four toes) can be read from the replay.

Gait (2026-12-11): every record also keeps the goals reached, the mean progress towards the goal over
the steps run (0 without the goal task) and, for every toe, the touchdowns and the duty factor (share
of the steps run with the toe on the ground), for the gait criteria of the flat-terrain series.

Goals of a generation (2026-12-12): a run with `new_goals_every_generation` trained every generation on
its own goals (goal seed = generation_goal_seed(run seed, generation)), so the best genome of every
generation is re-simulated with the goal seed of its generation (episode_goal_seed). A genome kept by
elitism over several generations then gets one episode per generation, not one per key.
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
from neat_walking_robot.training.config import TrainingConfig
from neat_walking_robot.training.episode import EpisodeMetrics, run_episode
from neat_walking_robot.training.episode_mechanics.goals import generation_goal_seed
from neat_walking_robot.training.evaluation import make_policy
from neat_walking_robot.training.fitness import FITNESS, FitnessParams

CACHE_FILE = "best_metrics.csv"


@dataclass(frozen=True)
class ReplayRecord:
    generation: int
    genome_key: int
    saved_fitness: float
    replayed_fitness: float
    max_distance: float
    duration: float
    toes_path_length: float  # total of the four toes [m]
    fr_toe_path: float  # path of every toe [m]
    fl_toe_path: float
    rr_toe_path: float
    rl_toe_path: float
    end_reason: str
    mean_duty_factor: float
    touchdowns: int
    mean_height: float  # trunk above the ground, mean over the steps run [m]
    body_contact_share: float  # steps run with a body contact / steps run
    height_score: float  # H of distance_x_height, in [0, 1]
    goals_reached: int
    mean_goal_progress: float  # mean over the steps run [m/s], 0 without the goal task
    fr_touchdowns: int
    fl_touchdowns: int
    rr_touchdowns: int
    rl_touchdowns: int
    fr_duty_factor: float  # share of the steps run with the toe on the ground
    fl_duty_factor: float
    rr_duty_factor: float
    rl_duty_factor: float


RECORD_FIELDS = [f.name for f in fields(ReplayRecord)]


def create_network(genome, neat_config: neat.Config):
    if neat_config.genome_config.feed_forward:
        return neat.nn.FeedForwardNetwork.create(genome, neat_config)
    return neat.nn.RecurrentNetwork.create(genome, neat_config)


def episode_goal_seed(config: TrainingConfig, generation: int) -> int:
    """Goal seed of the episodes of one generation in training (the run's seed unless the run drew new
    goals every generation). Runs pickled before 2026-12-12 have no such field: the run's seed."""
    goal = config.episode_params.goal
    if goal is not None and getattr(goal, "new_goals_every_generation", False):
        return generation_goal_seed(config.seed, generation)
    return config.seed


def simulate_episodes(run, jobs: list[tuple[object, int]]) -> dict[tuple[int, int], tuple[EpisodeMetrics, float]]:
    """(metrics, fitness) of every (genome, goal seed) job, keyed by (genome key, goal seed); a job
    repeated with the same key and seed is simulated once. One DIRECT server for all jobs; the run's
    TrainingConfig decides everything else (environment, robot, episode, fitness)."""
    config = run.training_config
    client = p.connect(p.DIRECT)
    try:
        prepare_simulation(config.simulation_data, client)
        env = create_environment(config.env_type, config.env_data, client, config.seed)
        robot = Robot(config.robot_spec, env.get_starting_pos(), client)
        fitness_function = FITNESS[config.fitness_function]
        results = {}
        for genome, goal_seed in jobs:
            if (genome.key, goal_seed) in results:
                continue
            policy = make_policy(create_network(genome, run.neat_config), config.episode_params)
            metrics = run_episode(robot, env, policy, config.simulation_data.dt, config.episode_params,
                                  goal_seed=goal_seed)
            results[genome.key, goal_seed] = (metrics, fitness_function(metrics, config.fitness_params))
        return results
    finally:
        p.disconnect(physicsClientId=client)


def simulate_genomes(run, genomes) -> dict[int, tuple[EpisodeMetrics, float]]:
    """(metrics, fitness) of every genome with the run's seed as the goal seed, keyed by genome key."""
    seed = run.training_config.seed
    results = simulate_episodes(run, [(genome, seed) for genome in genomes])
    return {key: result for (key, _), result in results.items()}


def height_score(metrics: EpisodeMetrics, fitness_params: FitnessParams) -> float:
    """H of the fitness distance_x_height (training/fitness.py), the same formula:

    H = sum over the steps run of ramp((height - height_low) / (height_high - height_low)) * [no body contact],
    divided by number_of_steps, the step count of the FULL episode, so steps after an early end
    count as 0. The ramp is clipped to [0, 1]. A run trained before 2026-12-05 has no height
    thresholds in its pickled FitnessParams; the defaults of the class apply.
    """
    low, high = fitness_params.height_low, fitness_params.height_high
    total = 0.0
    for height, contact in zip(metrics.body_height_list, metrics.body_contact_detection_list, strict=True):
        if not contact:
            total += min(max((height - low) / (high - low), 0.0), 1.0)
    return total / metrics.number_of_steps


def _record(generation: int, genome, metrics: EpisodeMetrics, fitness: float,
            fitness_params: FitnessParams) -> ReplayRecord:
    duty = metrics.duty_factor.values()
    heights, contacts = metrics.body_height_list, metrics.body_contact_detection_list
    progress = metrics.goal_progress_list
    return ReplayRecord(
        generation=generation,
        genome_key=genome.key,
        saved_fitness=float(genome.fitness),
        replayed_fitness=float(fitness),
        max_distance=float(metrics.max_distance),
        duration=float(metrics.duration),
        toes_path_length=float(sum(metrics.toes_path_lengths.values())),
        fr_toe_path=float(metrics.toes_path_lengths["FR_toe"]),
        fl_toe_path=float(metrics.toes_path_lengths["FL_toe"]),
        rr_toe_path=float(metrics.toes_path_lengths["RR_toe"]),
        rl_toe_path=float(metrics.toes_path_lengths["RL_toe"]),
        end_reason=metrics.end_reason.name,
        mean_duty_factor=float(sum(duty) / len(duty)) if duty else math.nan,
        touchdowns=int(sum(metrics.touchdowns.values())),
        mean_height=float(sum(heights) / len(heights)) if heights else math.nan,
        body_contact_share=float(sum(contacts) / len(contacts)) if contacts else math.nan,
        height_score=float(height_score(metrics, fitness_params)),
        goals_reached=int(metrics.goals_reached),
        mean_goal_progress=float(sum(progress) / len(progress)) if progress else math.nan,
        fr_touchdowns=int(metrics.touchdowns["FR_toe"]),
        fl_touchdowns=int(metrics.touchdowns["FL_toe"]),
        rr_touchdowns=int(metrics.touchdowns["RR_toe"]),
        rl_touchdowns=int(metrics.touchdowns["RL_toe"]),
        fr_duty_factor=float(metrics.duty_factor["FR_toe"]),
        fl_duty_factor=float(metrics.duty_factor["FL_toe"]),
        rr_duty_factor=float(metrics.duty_factor["RR_toe"]),
        rl_duty_factor=float(metrics.duty_factor["RL_toe"]),
    )


def _read_cache(path: Path) -> list[ReplayRecord] | None:
    """Records from the cache, or None for a cache of an older format (other columns)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != RECORD_FIELDS:
            return None
        rows = list(reader)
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
        if records is not None and [r.genome_key for r in records] == keys:
            return records

    config = run.training_config
    seeds = [episode_goal_seed(config, generation) for generation in range(len(run.best_genomes))]
    if all(seed == config.seed for seed in seeds):
        by_key = simulate_genomes(run, run.best_genomes)
        results = [by_key[genome.key] for genome in run.best_genomes]
    else:
        by_job = simulate_episodes(run, list(zip(run.best_genomes, seeds)))
        results = [by_job[genome.key, seed] for genome, seed in zip(run.best_genomes, seeds)]
    params = config.fitness_params
    records = [
        _record(generation, genome, *result, params)
        for generation, (genome, result) in enumerate(zip(run.best_genomes, results))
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
