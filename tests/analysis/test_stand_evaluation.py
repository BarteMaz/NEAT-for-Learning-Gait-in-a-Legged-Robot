"""Tests for the evaluation of standing on fixed kicks (analysis/stand_evaluation.py, 2026-12-19).

Contract:
- a StandCandidate is a genome (with its NEAT config) or one of the references "zero" and "regulator",
- every candidate runs on the same kicks (seeds validation_seeds(kicks)) at every velocity, with the kick
  velocity and posture_sigma given to evaluate(), whatever its own config says (the kick duration stays its own,
  0.5 s without a kick); results come in the order candidates, velocities, kicks, also with several workers,
- residual of a joint = mean |q - q_rest| over the last RESIDUAL_WINDOW seconds of executed actions,
- summary per candidate and velocity: fitness mean and std, falls, mean residual per joint and the number of
  joints with a mean residual below CONTROLLED_RESIDUAL,
- the regulator brings all 12 joints back after a kick of 0.10; the zero policy none.
"""
import dataclasses
from pathlib import Path

import neat
import numpy as np
import pytest

from neat_walking_robot.analysis import stand_evaluation
from neat_walking_robot.analysis.stand_evaluation import (
    CONTROLLED_RESIDUAL,
    DEFAULT_KICK_DURATION,
    RESIDUAL_WINDOW,
    KickResult,
    StandCandidate,
    evaluate,
    summarize,
    with_kick,
)
from neat_walking_robot.analysis.validation import validation_seeds
from neat_walking_robot.environments import create_environment
from neat_walking_robot.neat_setup.setup import load_neat_config
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import load_training_config, run_episode
from neat_walking_robot.training.episode_mechanics.kick import KickParams

REPO_ROOT = Path(__file__).resolve().parents[2]
STAND = load_training_config(REPO_ROOT / "configs" / "train" / "tconfig_stand_clock_sc30_c.yaml", seed=1)
SHORT = dataclasses.replace(STAND, episode_params=dataclasses.replace(STAND.episode_params, episode_time=3.0))
ZERO = StandCandidate(name="zero", config=SHORT, reference="zero")
REGULATOR = StandCandidate(name="regulator", config=SHORT, reference="regulator")


def results(name: str = "a", velocity: float = 0.1, fitness=(0.5, 0.7), falls=(False, True), residuals=None):
    residuals = residuals or [{"j1": 0.01, "j2": 0.2}, {"j1": 0.02, "j2": 0.1}]
    return [KickResult(name, velocity, 1000 + i, f, fall, 3.0, r)
            for i, (f, fall, r) in enumerate(zip(fitness, falls, residuals, strict=True))]


@pytest.mark.parametrize("kwargs, match", [
    ({}, "either"),
    ({"reference": "zero", "genome": object(), "neat_config": object()}, "either"),
    ({"reference": "trot"}, "unknown reference"),
    ({"genome": object()}, "NEAT config"),
])
def test_invalid_candidates_fail(kwargs, match):
    with pytest.raises(ValueError, match=match):
        StandCandidate(name="x", config=SHORT, **kwargs)


def test_with_kick_changes_only_the_velocity():
    kicked = with_kick(STAND, 0.2)
    assert kicked.episode_params.kick == KickParams(duration=STAND.episode_params.kick.duration, velocity=0.2)
    assert dataclasses.replace(kicked.episode_params, kick=STAND.episode_params.kick) == STAND.episode_params
    short_kick = dataclasses.replace(STAND, episode_params=dataclasses.replace(
        STAND.episode_params, kick=KickParams(duration=0.25, velocity=0.1)))
    assert with_kick(short_kick, 0.2).episode_params.kick == KickParams(duration=0.25, velocity=0.2)
    no_kick = dataclasses.replace(STAND, episode_params=dataclasses.replace(STAND.episode_params, kick=None))
    assert with_kick(no_kick, 0.1).episode_params.kick == KickParams(duration=DEFAULT_KICK_DURATION, velocity=0.1)


def test_regulator_controls_every_joint_and_zero_none():
    summary = {r["candidate"]: r for r in summarize(evaluate([ZERO, REGULATOR], [0.1], kicks=3))}
    assert summary["regulator"]["controlled_joints"] == 12
    assert summary["regulator"]["fitness_mean"] > 0.95
    assert summary["zero"]["controlled_joints"] <= 2
    assert summary["zero"]["fitness_mean"] < summary["regulator"]["fitness_mean"] - 0.3
    assert summary["zero"]["falls"] == summary["regulator"]["falls"] == 0


def test_zero_network_genome_scores_as_the_zero_reference():
    """A genome of U_t18_clock_null.ini outputs 0: the genome path gives exactly the zero reference."""
    neat_config = load_neat_config(REPO_ROOT / "configs" / "neat" / "U_t18_clock_null.ini")
    genome = next(iter(neat.Population(neat_config, seed=0).population.values()))
    candidate = StandCandidate(name="genome", config=SHORT, genome=genome, neat_config=neat_config)
    a, b = evaluate([candidate, ZERO], [0.1], kicks=2)[:2], evaluate([ZERO], [0.1], kicks=2)
    assert [(r.fitness, r.residuals) for r in a] == [(r.fitness, r.residuals) for r in b]


def test_kicks_are_the_validation_seeds_in_order_and_workers_change_nothing():
    serial = evaluate([REGULATOR, ZERO], [0.1, 0.05], kicks=3)
    parallel = evaluate([REGULATOR, ZERO], [0.1, 0.05], kicks=3, workers=3)
    assert serial == parallel
    seeds = validation_seeds(3)
    assert [(r.candidate, r.velocity, r.kick_seed) for r in serial] == [
        (c, v, s) for c in ("regulator", "zero") for v in (0.1, 0.05) for s in seeds]


def test_kick_velocity_and_sigma_are_the_same_for_all_whatever_their_own_config():
    own = dataclasses.replace(SHORT, fitness_params=dataclasses.replace(SHORT.fitness_params, posture_sigma=0.25),
                              episode_params=dataclasses.replace(SHORT.episode_params,
                                                                 kick=KickParams(duration=0.5, velocity=0.3)))
    other = StandCandidate(name="zero_other_config", config=own, reference="zero")
    a, b = evaluate([ZERO, other], [0.1], kicks=2, sigma=0.5)[:2], evaluate([ZERO, other], [0.1], kicks=2)[2:]
    assert [(r.fitness, r.residuals) for r in a] == [(r.fitness, r.residuals) for r in b]
    sharper = evaluate([ZERO], [0.1], kicks=2, sigma=0.25)
    assert all(s.fitness < r.fitness for s, r in zip(sharper, a))


def test_stronger_kick_leaves_larger_residuals_without_control():
    weak, strong = summarize(evaluate([ZERO], [0.05, 0.15], kicks=3))
    def mean(record):
        return np.mean([v for k, v in record.items() if k.startswith("residual_")])
    assert mean(strong) > 1.5 * mean(weak)


def test_residual_is_the_mean_deviation_over_the_last_second(client, monkeypatch):
    """Recomputed here from the joint angles after every action of the same episode (wave policy: the joints move)."""
    config = with_kick(SHORT, 0.1)
    prepare_simulation(config.simulation_data, client)
    env = create_environment(config.env_type, config.env_data, client, config.seed)
    robot = Robot(config.robot_spec, env.get_starting_pos(), client)
    rest = np.array([robot.rest_position[n] for n in robot.moving_joints])
    deviations, state = [], {"n": 0}

    def wave(observation):
        if state["n"] > 0:  # the pose after the previous action
            deviations.append(np.abs(np.array([s[0] for s in robot.get_joints_state().values()]) - rest))
        state["n"] += 1
        return 0.05 * np.sin(state["n"] / 7 + np.arange(12))
    run_episode(robot, env, wave, config.simulation_data.dt, config.episode_params, goal_seed=validation_seeds(1)[0])
    deviations.append(np.abs(np.array([s[0] for s in robot.get_joints_state().values()]) - rest))
    window = round(RESIDUAL_WINDOW / (config.episode_params.k * config.simulation_data.dt))
    expected = np.mean(deviations[-window:], axis=0)

    # the same wave policy inside evaluate(), in place of the zero reference
    monkeypatch.setattr(stand_evaluation, "_policy", lambda candidate, robot: _wave_policy())
    (result,) = evaluate([StandCandidate(name="wave", config=SHORT, reference="zero")], [0.1], kicks=1)
    assert list(result.residuals.values()) == pytest.approx(list(expected), abs=1e-12)
    assert window < len(deviations)


def _wave_policy():
    state = {"n": 0}

    def wave(observation):
        state["n"] += 1
        return 0.05 * np.sin(state["n"] / 7 + np.arange(12))
    return wave


def test_summary_means_falls_and_controlled_joints():
    (record,) = summarize(results())
    assert record["candidate"] == "a" and record["kicks"] == 2
    assert record["fitness_mean"] == pytest.approx(0.6) and record["fitness_std"] == pytest.approx(0.1)
    assert record["falls"] == 1
    assert (record["residual_j1"], record["residual_j2"]) == (pytest.approx(0.015), pytest.approx(0.15))
    assert record["controlled_joints"] == 1
    assert 0.015 < CONTROLLED_RESIDUAL < 0.15


def test_summary_has_one_row_per_candidate_and_velocity_in_order():
    rows = summarize(results("a", 0.1) + results("a", 0.2) + results("b", 0.1))
    assert [(r["candidate"], r["velocity"]) for r in rows] == [("a", 0.1), ("a", 0.2), ("b", 0.1)]


def test_candidate_names_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        evaluate([ZERO, dataclasses.replace(REGULATOR, name="zero")], [0.1], kicks=1)
