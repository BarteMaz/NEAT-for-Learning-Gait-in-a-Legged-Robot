"""Quality of the commands of a network (2026-12-27; the final series, supervisor's points 1, 4 and 7).

Saturation: the share of network outputs with |output| > SATURATED (tanh-like activations), and the share of time the
joints spend at their limits. Vibration: how often a command turns back between consecutive actions, the share of its
spectrum above HIGH_FREQUENCY, and whether the robot still walks when the commands pass a low-pass filter.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import neat
import numpy as np
import pybullet as p

from neat_walking_robot.analysis.replay import create_network
from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training.config import TrainingConfig
from neat_walking_robot.training.episode import EpisodeMetrics, run_episode
from neat_walking_robot.training.episode_mechanics.low_trunk import LowTrunkParams
from neat_walking_robot.training.evaluation import make_policy

SATURATED = 0.9  # |output| above it counts as saturated
LIMIT_MARGIN = 0.05  # [rad] a joint this close to its limit (or beyond it) counts as resting on it
REVERSAL_STEP = 0.1  # smallest change of a command, in output units, that counts in the reversals
HIGH_FREQUENCY = 10.0  # [Hz]
CUTOFF = 5.0  # [Hz] of the low-pass filter
STRICT_LOW_TRUNK = LowTrunkParams(fraction=0.8, time=0.5)


@dataclass(frozen=True)
class Trace:
    metrics: EpisodeMetrics
    outputs: np.ndarray  # (actions, 12) outputs of the network, before any filter
    angles: np.ndarray  # (actions, 12) joint angles before every action [rad]
    limits: np.ndarray  # (12, 2) [rad]
    observations: np.ndarray  # (actions, inputs) observation of the episode


class LowPass:
    """First-order low-pass filter of the commands; starts from 0 (rest pose or zero velocity)."""

    def __init__(self, policy, cutoff: float, action_time: float):
        self.policy = policy
        self.alpha = 1.0 - math.exp(-2 * math.pi * cutoff * action_time)
        self.state = 0.0

    def __call__(self, observation):
        self.state = self.state + self.alpha * (np.clip(self.policy(observation), -1.0, 1.0) - self.state)
        return self.state


def strict(config: TrainingConfig) -> TrainingConfig:
    """The config with the strict end of the episode (body contact, low trunk), the same for every variant."""
    return replace(config, episode_params=replace(config.episode_params, end_on_body_contact=True,
                                                  low_trunk=STRICT_LOW_TRUNK))


def trace_genomes(config: TrainingConfig, neat_config: neat.Config, genomes: list, goal_seed: int,
                  cutoff: float | None = None) -> list[Trace]:
    """One episode per genome with every output of its network; one DIRECT server."""
    dt, params = config.simulation_data.dt, config.episode_params
    client = p.connect(p.DIRECT)
    try:
        prepare_simulation(config.simulation_data, client)
        env = create_environment(config.env_type, config.env_data, client, config.seed)
        robot = Robot(config.robot_spec, env.get_starting_pos(), client)
        limits = np.array([robot.moving_joints_position_limits[name] for name in robot.moving_joints])
        traces = []
        for genome in genomes:
            policy = make_policy(create_network(genome, neat_config), params)
            outputs, angles, observations = [], [], []

            def recorded(observation, policy=policy, outputs=outputs, angles=angles,
                         observations=observations):
                output = policy(observation)
                observations.append(observation)
                outputs.append(output)
                angles.append([state[0] for state in robot.get_joints_state().values()])
                return output

            controller: Callable = recorded if cutoff is None else LowPass(recorded, cutoff, params.k * dt)
            metrics = run_episode(robot, env, controller, dt, params, goal_seed)
            traces.append(Trace(metrics, np.array(outputs), np.array(angles), limits, np.array(observations)))
        return traces
    finally:
        p.disconnect(physicsClientId=client)


def first_generation(neat_config: neat.Config, seed: int) -> list:
    """Genomes of generation 0 of a run trained from scratch with this seed (as in scripts/train.py)."""
    return list(neat.Population(neat_config, seed=seed).population.values())


def saturated_share(outputs: np.ndarray) -> float:
    return float((np.abs(outputs) > SATURATED).mean())


def at_limit_share(angles: np.ndarray, limits: np.ndarray) -> float:
    """Share of (action, joint) pairs with the joint within LIMIT_MARGIN of a limit or beyond it."""
    return float(((angles <= limits[:, 0] + LIMIT_MARGIN) | (angles >= limits[:, 1] - LIMIT_MARGIN)).mean())


def reversal_share(outputs: np.ndarray) -> float:
    """Share of (action, joint) pairs where the command turns back at once: two consecutive changes of opposite sign,
    both larger than REVERSAL_STEP. 1 = switching in every action, a smooth rhythm is close to 0."""
    changes = np.diff(outputs, axis=0)
    if len(changes) < 2:
        return math.nan
    a, b = changes[:-1], changes[1:]
    return float(((a * b < 0) & (np.abs(a) > REVERSAL_STEP) & (np.abs(b) > REVERSAL_STEP)).mean())


def high_frequency_share(outputs: np.ndarray, action_time: float) -> float:
    """Share of the spectral energy of all commands above HIGH_FREQUENCY; NaN for constant commands."""
    energy = np.abs(np.fft.rfft(outputs - outputs.mean(axis=0), axis=0)) ** 2
    high = np.fft.rfftfreq(len(outputs), action_time) > HIGH_FREQUENCY
    total = energy.sum()
    return float(energy[high].sum() / total) if total > 1e-12 else math.nan
