"""Tests for the curriculum K1 (2026-12-27) and scripts/turning_test.py.

Contract:
- the a30 and a60 files differ from tconfig_final_pos_leg.yaml only in the turn angle and the new goals per generation,
- turns(): left is positive; the first goal is not a turn; a goal ahead when the time ran out is not counted, a goal
  on the way to which the robot fell is a failed turn.
"""
import dataclasses
import importlib.util
import math
from pathlib import Path

import pytest

from neat_walking_robot.training import load_training_config

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("turning_test_script", ROOT / "scripts" / "turning_test.py")
script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(script)

LEFT_THEN_RIGHT = [(5.0, 0.0), (5.0, 5.0), (10.0, 5.0)]  # straight, 90 deg left, 90 deg right


@pytest.mark.parametrize("angle", [30, 60])
def test_curriculum_changes_only_the_goals(angle):
    base = load_training_config(ROOT / "configs/train/tconfig_final_pos_leg.yaml", seed=1)
    stage = load_training_config(ROOT / f"configs/train/tconfig_final_pos_leg_a{angle}.yaml", seed=1)
    goal = stage.episode_params.goal
    assert goal.max_turn_angle == pytest.approx(math.radians(angle), abs=1e-5)
    assert goal.new_goals_every_generation is True
    straight = dataclasses.replace(goal, max_turn_angle=0.0, new_goals_every_generation=False)
    assert dataclasses.replace(stage, episode_params=dataclasses.replace(stage.episode_params, goal=straight)) == base


@pytest.mark.parametrize("reached, ended_early, expected", [
    (0, True, []),
    (1, False, []),
    (1, True, [(math.pi / 2, False)]),
    (2, False, [(math.pi / 2, True)]),
    (2, True, [(math.pi / 2, True), (-math.pi / 2, False)]),
])
def test_turns_tried_and_made(reached, ended_early, expected):
    result = script.turns(LEFT_THEN_RIGHT[:reached + 1], reached, ended_early)
    assert [made for _, made in result] == [made for _, made in expected]
    assert [turn for turn, _ in result] == pytest.approx([turn for turn, _ in expected])
