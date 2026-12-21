"""Evaluation of standing on fixed kicks (2026-12-19, standing stage of series E2).

A StandCandidate is a genome of a run (its own TrainingConfig decides the world, the robot and the inputs) or a
reference policy run in a given TrainingConfig:
- "zero": every action 0 (the joints keep the pose the kick left them in),
- "regulator": every joint driven back alone, a = tanh(-REGULATOR_GAIN * x_c), x_c = 2 (q - q_rest) / joint range
  (the centred joint input, computed from the joint angles, so it does not depend on the robot's observation).

Every candidate is run on the same kicks: kick seeds = validation_seeds(kicks), far from every training seed. The
kick velocity and the posture_sigma of the fitness are the same for all candidates (given to evaluate()), so the
fitness of runs trained with another kick or sigma is comparable. Per kick: posture_x_height, fall, and for every
joint the mean |q - q_rest| over the last RESIDUAL_WINDOW seconds of the episode (the residual deviation). A joint
counts as controlled when its residual, averaged over the kicks, is below CONTROLLED_RESIDUAL.
"""

import csv
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as p

from neat_walking_robot.analysis.replay import create_network
from neat_walking_robot.analysis.validation import validation_seeds
from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import (
    EndReason,
    FitnessParams,
    TrainingConfig,
    make_policy,
    run_episode,
)
from neat_walking_robot.training.episode_mechanics.kick import KickParams
from neat_walking_robot.training.fitness import posture_x_height

REFERENCES = ("zero", "regulator")
REGULATOR_GAIN = 0.3  # 0.98-0.995 at kick 0.10 (measured 2026-12-18/19)
RESIDUAL_WINDOW = 1.0  # [s]
CONTROLLED_RESIDUAL = 0.03  # [rad]
DEFAULT_KICK_DURATION = 0.5  # [s], for configs without a kick


@dataclass(frozen=True)
class StandCandidate:
    name: str
    config: TrainingConfig
    genome: object | None = None
    neat_config: object | None = None
    reference: str | None = None  # one of REFERENCES when there is no genome

    def __post_init__(self):
        if (self.genome is None) == (self.reference is None):
            raise ValueError(f"{self.name}: give either a genome or a reference")
        if self.reference is not None and self.reference not in REFERENCES:
            raise ValueError(f"{self.name}: unknown reference {self.reference!r}, expected one of {REFERENCES}")
        if self.genome is not None and self.neat_config is None:
            raise ValueError(f"{self.name}: a genome needs its NEAT config")


@dataclass(frozen=True)
class KickResult:
    candidate: str
    velocity: float
    kick_seed: int
    fitness: float
    fall: bool
    duration: float  # [s]
    residuals: dict[str, float]  # [rad], by joint name, in the robot's joint order


def regulator_policy(robot: Robot):
    names = robot.moving_joints
    rest = np.array([robot.rest_position[n] for n in names])
    span = np.array([robot.moving_joints_position_limits[n][1] - robot.moving_joints_position_limits[n][0]
                     for n in names])

    def policy(observation):
        angles = np.array([state[0] for state in robot.get_joints_state().values()])
        return np.tanh(-REGULATOR_GAIN * 2.0 * (angles - rest) / span)
    return policy


def _policy(candidate: StandCandidate, robot: Robot):
    if candidate.genome is not None:
        return make_policy(create_network(candidate.genome, candidate.neat_config))
    if candidate.reference == "regulator":
        return regulator_policy(robot)
    return lambda observation: np.zeros(len(robot.moving_joints))


def with_kick(config: TrainingConfig, velocity: float) -> TrainingConfig:
    """The config with a kick of this velocity (its own kick duration, or DEFAULT_KICK_DURATION without a kick)."""
    kick = config.episode_params.kick
    duration = DEFAULT_KICK_DURATION if kick is None else kick.duration
    episode = replace(config.episode_params, kick=KickParams(duration=duration, velocity=velocity))
    return replace(config, episode_params=episode)


def _deviation_recorder(robot: Robot, rest: np.ndarray, k: int, deviations: list):
    """Appends |q - q_rest| of every joint once per action, after its last physics step."""
    steps = [0]

    def recorder():
        steps[0] += 1
        if steps[0] % k == 0:
            angles = np.array([state[0] for state in robot.get_joints_state().values()])
            deviations.append(np.abs(angles - rest))
    return recorder


def simulate(candidate: StandCandidate, velocity: float, seeds: list[int], sigma: float) -> list[KickResult]:
    """One KickResult per kick seed; one DIRECT server."""
    config = with_kick(candidate.config, velocity)
    dt, k = config.simulation_data.dt, config.episode_params.k
    fitness_params = replace(config.fitness_params, posture_sigma=sigma)
    window = max(1, round(RESIDUAL_WINDOW / (k * dt)))
    client = p.connect(p.DIRECT)
    try:
        prepare_simulation(config.simulation_data, client)
        env = create_environment(config.env_type, config.env_data, client, config.seed)
        robot = Robot(config.robot_spec, env.get_starting_pos(), client)
        rest = np.array([robot.rest_position[n] for n in robot.moving_joints])
        results = []
        for seed in seeds:
            deviations = []
            metrics = run_episode(robot, env, _policy(candidate, robot), dt, config.episode_params,
                                  goal_seed=seed, recorder=_deviation_recorder(robot, rest, k, deviations))
            residuals = np.mean(deviations[-window:], axis=0)
            results.append(KickResult(candidate.name, velocity, seed, float(posture_x_height(metrics, fitness_params)),
                                      metrics.end_reason == EndReason.FALL, metrics.duration,
                                      {n: float(r) for n, r in zip(robot.moving_joints, residuals, strict=True)}))
        return results
    finally:
        p.disconnect(physicsClientId=client)


def _simulate_job(args):
    return simulate(*args)


def evaluate(candidates: list[StandCandidate], velocities: list[float], kicks: int, sigma: float = 0.5,
             workers: int = 1) -> list[KickResult]:
    """Results of every candidate at every kick velocity on every kick, in this order."""
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"candidate names must be unique: {names}")
    FitnessParams(posture_sigma=sigma)  # checks sigma > 0
    seeds = validation_seeds(kicks)
    parts = max(1, min(workers, kicks))
    jobs = [(c, v, seeds[i::parts], sigma) for c in candidates for v in velocities for i in range(parts)
            if seeds[i::parts]]
    if workers > 1:
        with Pool(processes=workers) as pool:
            results = pool.map(_simulate_job, jobs, chunksize=1)
    else:
        results = [_simulate_job(job) for job in jobs]
    order = {key: i for i, key in enumerate((n, v, s) for n in names for v in velocities for s in seeds)}
    return sorted((r for part in results for r in part), key=lambda r: order[r.candidate, r.velocity, r.kick_seed])


def summarize(results: list[KickResult]) -> list[dict]:
    """One row per candidate and kick velocity: fitness mean and std, falls, mean residual of every joint and the
    number of controlled joints (mean residual below CONTROLLED_RESIDUAL)."""
    summary = []
    for name, velocity in dict.fromkeys((r.candidate, r.velocity) for r in results):
        mine = [r for r in results if (r.candidate, r.velocity) == (name, velocity)]
        fitness = np.array([r.fitness for r in mine])
        joint_names = list(mine[0].residuals)
        residuals = np.mean([[r.residuals[n] for n in joint_names] for r in mine], axis=0)
        record = {"candidate": name, "velocity": velocity, "kicks": len(mine),
                  "fitness_mean": float(fitness.mean()), "fitness_std": float(fitness.std()),
                  "falls": sum(r.fall for r in mine),
                  "controlled_joints": int(np.sum(residuals < CONTROLLED_RESIDUAL))}
        record.update({f"residual_{n}": float(v) for n, v in zip(joint_names, residuals, strict=True)})
        summary.append(record)
    return summary


def write_results(path: Path, results: list[KickResult]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        joint_names = list(results[0].residuals)
        writer.writerow(["candidate", "velocity", "kick_seed", "fitness", "fall", "duration",
                         *(f"residual_{n}" for n in joint_names)])
        for r in results:
            writer.writerow([r.candidate, r.velocity, r.kick_seed, r.fitness, r.fall, r.duration, *(r.residuals[n] for n in joint_names)])


def write_summary(path: Path, summary: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
