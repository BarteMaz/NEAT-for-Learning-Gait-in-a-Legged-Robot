"""The episode mechanics moved from training/ to training/episode_mechanics/ (2026-12-21). Contract: the old module
paths stay importable (aliases in training/__init__.py) and are the new modules, so training_config.pkl of the runs
before the move still loads, with the new classes."""
import importlib
import pickle

import pytest

from neat_walking_robot.training import episode_mechanics
from neat_walking_robot.training.episode_mechanics import (
    ClockParams,
    ClockSignal,
    GoalParams,
    KickParams,
)
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryParams,
    SymmetryPattern,
)

NAMES = ["clock", "goals", "kick", "symmetry"]


@pytest.mark.parametrize("name", NAMES)
def test_old_module_path_is_the_new_module(name):
    old = importlib.import_module(f"neat_walking_robot.training.{name}")
    assert old is getattr(episode_mechanics, name)
    assert old.__name__ == f"neat_walking_robot.training.episode_mechanics.{name}"


@pytest.mark.parametrize("value", [
    GoalParams(distance=5.0, max_turn_angle=0.5),
    ClockParams(signal=ClockSignal.SQUARE, frequency=3.0),
    KickParams(duration=0.5, velocity=0.1),
    SymmetryParams(pattern=SymmetryPattern.WALK),
])
def test_pickle_written_with_the_old_module_path_loads(value):
    # protocol 0 writes the module path as plain text, so the path of a pickle from before the move can be rebuilt
    data = pickle.dumps(value, protocol=0)
    old = data.replace(b"neat_walking_robot.training.episode_mechanics.", b"neat_walking_robot.training.")
    assert old != data
    assert pickle.loads(old) == value
