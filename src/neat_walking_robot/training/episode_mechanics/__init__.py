"""Mechanics used inside an episode (2026-12-21): the goal task (goals), the clock inputs (clock), the kick at the
start (kick), the symmetry imposed by the controller (symmetry), one network per leg (leg_module) and the end of the
episode on a low trunk (low_trunk; both 2026-12-27). Moved here from training/; the old module paths
stay importable through aliases in training/__init__.py, so training_config.pkl of older runs still loads."""

from neat_walking_robot.training.episode_mechanics import (
    clock,
    goals,
    kick,
    leg_module,
    low_trunk,
    symmetry,
)
from neat_walking_robot.training.episode_mechanics.clock import (
    CLOCK_OBSERVATION_SIZE,
    ClockParams,
    ClockSignal,
    clock_observation,
)
from neat_walking_robot.training.episode_mechanics.goals import (
    GOAL_OBSERVATION_SIZE,
    GoalParams,
    GoalTracker,
    NoGoal,
    create_goal_tracker,
    generation_goal_seed,
)
from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions
from neat_walking_robot.training.episode_mechanics.leg_module import (
    LegModuleParams,
    LegModulePolicy,
    leg_observation,
)
from neat_walking_robot.training.episode_mechanics.low_trunk import (
    LowTrunkDetector,
    LowTrunkParams,
)
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
)

__all__ = [
    "CLOCK_OBSERVATION_SIZE",
    "GOAL_OBSERVATION_SIZE",
    "ClockParams",
    "ClockSignal",
    "GoalParams",
    "GoalTracker",
    "KickParams",
    "LegModuleParams",
    "LegModulePolicy",
    "LowTrunkDetector",
    "LowTrunkParams",
    "NoGoal",
    "SymmetryExpander",
    "SymmetryParams",
    "SymmetryPattern",
    "clock",
    "clock_observation",
    "create_goal_tracker",
    "generation_goal_seed",
    "goals",
    "kick",
    "kick_actions",
    "leg_module",
    "leg_observation",
    "low_trunk",
    "symmetry",
]
