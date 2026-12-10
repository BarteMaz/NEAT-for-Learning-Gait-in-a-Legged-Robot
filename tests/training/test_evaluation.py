"""Tests for the NEAT evaluation layer (training/evaluation.py) and the A1 config file.

Contract (agreed 2026-11-27; the phase inputs sin/cos were removed; changed 2026-12-03: plain_tanh,
config loaded with load_neat_config, a1_02.ini for the F0/F1/F2 series; NEAT configs in configs/neat/
and the NEAT series files since 2026-12-03 evening):
- configs/neat/a1.ini: 32 inputs (the robot's 30 values and the 2 of the goal task, 2026-12-10),
  12 outputs (one per moving joint)
  with `plain_tanh`
  (math.tanh, without the 2.5 scaling of neat-python's built-in `tanh`); the file is loaded with
  load_neat_config, which registers the custom activation (as train.py and replay.py do),
- configs/neat/a1_02.ini (the 2026-12-03 series) is a1.ini with pop_size 200 and nothing else changed,
- the NEAT series files (plan of 2026-12-03 with the correction of 2026-12-04,
  claude/seria_neat_F1_plan_0312.md) are a1_02.ini with
  only initial_connection, enabled_mutate_rate and compatibility_threshold changed, to the planned values,
- make_policy(net) passes the observation to the network unchanged and returns its output,
- (2026-12-10) eval_genome runs the episode with the run's seed (TrainingConfig.seed) as the goal seed,
  so every genome of every generation chases the same goals; without the goal task the network gets
  the robot's observation followed by [0, 0],
- init_worker builds its own DIRECT server from the TrainingConfig,
- eval_genome returns a finite float and is deterministic: the same genome gives the same fitness twice,
- a network with all weights and biases 0 outputs 0, i.e. zero joint velocities, so the robot
  stays where it is and scores about 0 (it sags slowly: about 1.5 cm in a 2 s episode).
"""

import configparser
import dataclasses
import math
from pathlib import Path

import neat
import numpy as np
import pybullet as p
import pytest

from neat_walking_robot.environments import BaseEnvironmentData, EnvironmentType
from neat_walking_robot.neat_setup import load_neat_config
from neat_walking_robot.robot import A1_ROBOT_SPEC
from neat_walking_robot.simulation import SimulationData
from neat_walking_robot.training import evaluation
from neat_walking_robot.training.episode import EpisodeParams
from neat_walking_robot.training.fitness import FitnessFunction, FitnessParams
from neat_walking_robot.training.goals import GOAL_OBSERVATION_SIZE

NEAT_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "neat"
CONFIG_PATH = NEAT_CONFIGS / "a1.ini"
OBS_LEN = 32

TRAINING = evaluation.TrainingConfig(
    simulation_data=SimulationData(num_solver_iterations=60),  # non-default on purpose
    env_type=EnvironmentType.FLAT,
    env_data=BaseEnvironmentData(
        track_length=6.0, track_width=3.0, wall_height=1.0, wall_thickness=0.25,
        ground_thickness=0.2, friction=1.0, start_pos=(-2.0, 0.0),
    ),
    robot_spec=A1_ROBOT_SPEC,
    episode_params=EpisodeParams(episode_time=2.0, k=4),  # short: tests stay fast
    fitness_params=FitnessParams(),
    fitness_function=FitnessFunction.DISTANCE,
    neat_config_path=Path(CONFIG_PATH),
    seed=0,
)


@pytest.fixture
def neat_config() -> neat.Config:
    return load_neat_config(Path(CONFIG_PATH))


@pytest.fixture
def worker():
    """Runs init_worker in this process and disconnects its server afterwards."""
    evaluation._worker.clear()
    evaluation.init_worker(TRAINING)
    yield evaluation._worker
    p.disconnect(evaluation._worker["client"])
    evaluation._worker.clear()


def first_genome(neat_config):
    population = neat.Population(neat_config, seed=1)
    return next(iter(population.population.values()))


def zero_genome(neat_config):
    genome = first_genome(neat_config)
    for conn in genome.connections.values():
        conn.weight = 0.0
    for node in genome.nodes.values():
        node.bias = 0.0
    return genome


# --- config file --------------------------------------------------------------

def test_config_inputs_and_outputs_match_the_robot(worker, neat_config):
    robot = worker["robot"]
    assert robot.get_observation().shape[0] + GOAL_OBSERVATION_SIZE == neat_config.genome_config.num_inputs
    assert neat_config.genome_config.num_inputs == OBS_LEN
    assert neat_config.genome_config.num_outputs == len(robot.moving_joints)


def test_outputs_use_plain_tanh(neat_config):
    """tanh gives [-1, 1] with 0 = zero velocity; sigmoid would give [0, 1] with 0.5 at zero input."""
    assert neat_config.genome_config.activation_default == "plain_tanh"
    assert neat_config.genome_config.activation_options == ["plain_tanh"]


@pytest.mark.parametrize("z", [-2.0, -0.3, 0.0, 0.4, 1.5])
def test_plain_tanh_is_the_unscaled_tanh(neat_config, z):
    """neat-python's own `tanh` is tanh(2.5 z): at z = 0.4 it would give 0.76 instead of 0.38."""
    function = neat_config.genome_config.activation_defs.get("plain_tanh")
    assert function(z) == pytest.approx(math.tanh(z))


def _ini_sections(name: str) -> dict:
    parser = configparser.ConfigParser()
    assert parser.read(NEAT_CONFIGS / name, encoding="utf-8"), f"{name} not found in configs/neat/"
    return {sec: dict(parser[sec]) for sec in parser.sections()}


def test_a1_02_differs_from_a1_only_in_the_population_size():
    base, series = _ini_sections("a1.ini"), _ini_sections("a1_02.ini")
    assert int(series["NEAT"].pop("pop_size")) == 200
    base["NEAT"].pop("pop_size")
    assert series == base


# NEAT series on F1 (plan of 2026-12-03, thresholds of U and PD25 corrected 2026-12-04):
# (initial_connection, enabled_mutate_rate, compatibility_threshold)
NEAT_SERIES = {
    "U_t30.ini": ("unconnected", 0.0, 3.0),
    "U_t18.ini": ("unconnected", 0.0, 1.8),
    "FD_t30.ini": ("full_direct", 0.0, 3.0),
    "FD_t11.ini": ("full_direct", 0.0, 1.1),
    "PD25_t30.ini": ("partial_direct 0.25", 0.0, 3.0),
    "PD25_t18.ini": ("partial_direct 0.25", 0.0, 1.8),
}


@pytest.mark.parametrize("name", NEAT_SERIES)
def test_neat_series_file_changes_only_the_three_planned_keys(name):
    base, series = _ini_sections("a1_02.ini"), _ini_sections(name)
    initial, enabled_rate, threshold = NEAT_SERIES[name]
    genome, species = series["DefaultGenome"], series["DefaultSpeciesSet"]
    assert genome.pop("initial_connection") == initial
    assert float(genome.pop("enabled_mutate_rate")) == enabled_rate
    assert float(species.pop("compatibility_threshold")) == threshold
    for key in ("initial_connection", "enabled_mutate_rate"):
        base["DefaultGenome"].pop(key)
    base["DefaultSpeciesSet"].pop("compatibility_threshold")
    assert series == base


@pytest.mark.parametrize("name", NEAT_SERIES)
def test_neat_series_file_loads(name):
    config = load_neat_config(NEAT_CONFIGS / name)
    assert config.pop_size == 200


# --- make_policy --------------------------------------------------------------

def test_make_policy_passes_the_observation_unchanged():
    seen = []

    class FakeNet:
        def activate(self, inputs):
            seen.append(inputs)
            return [0.25] * 12

    obs = np.linspace(-1.0, 1.0, OBS_LEN)
    policy = evaluation.make_policy(FakeNet())
    assert policy(obs) == [0.25] * 12
    assert seen == [list(obs)]


# --- worker -------------------------------------------------------------------

def test_init_worker_builds_its_own_server(worker):
    client = worker["client"]
    assert p.isConnected(physicsClientId=client)
    assert worker["robot"].client_id == client
    assert worker["env"].client == client
    assert worker["config"] is TRAINING


def test_init_worker_applies_the_simulation_data(worker):
    params = p.getPhysicsEngineParameters(physicsClientId=worker["client"])
    assert params["fixedTimeStep"] == pytest.approx(TRAINING.simulation_data.dt)
    assert params["gravityAccelerationZ"] == pytest.approx(TRAINING.simulation_data.gravity[2])
    assert params["numSolverIterations"] == TRAINING.simulation_data.num_solver_iterations


# --- eval_genome --------------------------------------------------------------

def test_network_gets_exactly_the_robot_observation(worker, neat_config, monkeypatch):
    """Spy network and spy observation: every network input is the observation of that step."""
    robot = worker["robot"]
    observations, inputs = [], []
    real_observation = robot.get_observation

    def recording_observation():
        obs = real_observation()
        observations.append(obs)
        return obs

    class SpyNet:
        def activate(self, values):
            inputs.append(list(values))
            return [0.0] * 12

    monkeypatch.setattr(robot, "get_observation", recording_observation)
    monkeypatch.setattr(neat.nn.FeedForwardNetwork, "create", staticmethod(lambda g, c: SpyNet()))
    evaluation.eval_genome(first_genome(neat_config), neat_config)

    assert len(inputs) == len(observations) > 0
    for given, obs in zip(inputs, observations):
        assert given == list(obs) + [0.0, 0.0]  # no goal task in TRAINING


def test_eval_genome_is_a_finite_float_and_deterministic(worker, neat_config):
    genome = first_genome(neat_config)
    first = evaluation.eval_genome(genome, neat_config)
    assert isinstance(first, float) and np.isfinite(first)
    evaluation.eval_genome(zero_genome(neat_config), neat_config)
    assert evaluation.eval_genome(genome, neat_config) == first


def test_zero_network_keeps_the_robot_in_place(worker, neat_config):
    """All weights and biases 0: tanh(0) = 0 = zero joint velocity, so no fall and about no distance."""
    fitness = evaluation.eval_genome(zero_genome(neat_config), neat_config)
    assert fitness == pytest.approx(0.0, abs=0.05)


# --- goal task (2026-12-10) ---------------------------------------------------------

def test_eval_genome_uses_the_run_seed_as_the_goal_seed(worker, neat_config, monkeypatch):
    seen = []
    real_run_episode = evaluation.run_episode

    def spy(robot, env, policy, dt, params, goal_seed=0):
        seen.append(goal_seed)
        return real_run_episode(robot, env, policy, dt, params, goal_seed)

    monkeypatch.setitem(worker, "config", dataclasses.replace(TRAINING, seed=17))
    monkeypatch.setattr(evaluation, "run_episode", spy)
    evaluation.eval_genome(first_genome(neat_config), neat_config)
    evaluation.eval_genome(zero_genome(neat_config), neat_config)
    assert seen == [17, 17]
