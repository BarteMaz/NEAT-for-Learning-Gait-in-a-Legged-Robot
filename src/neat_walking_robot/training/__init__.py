from neat_walking_robot.training.config import (
    TrainingConfig,
    load_run_config,
    load_training_config,
    save_training_config_to_json,
    save_training_config_to_pickle,
    to_json,
)
from neat_walking_robot.training.episode import (
    EndReason,
    EpisodeMetrics,
    EpisodeParams,
    run_episode,
)
from neat_walking_robot.training.episode_mechanics.clock import (
    CLOCK_OBSERVATION_SIZE,
    ClockParams,
    ClockSignal,
    clock_observation,
)
from neat_walking_robot.training.episode_mechanics.goals import (
    GoalParams,
    GoalTracker,
    NoGoal,
    create_goal_tracker,
    generation_goal_seed,
)
from neat_walking_robot.training.episode_mechanics.kick import KickParams, kick_actions
from neat_walking_robot.training.episode_mechanics.symmetry import (
    SymmetryExpander,
    SymmetryParams,
    SymmetryPattern,
)
from neat_walking_robot.training.evaluation import (
    eval_genome,
    eval_genomes,
    init_worker,
    make_policy,
)
from neat_walking_robot.training.fitness import FITNESS, FitnessFunction, FitnessParams

__all__ = [
    "CLOCK_OBSERVATION_SIZE",
    "FITNESS",
    "ClockParams",
    "ClockSignal",
    "EndReason",
    "EpisodeMetrics",
    "EpisodeParams",
    "FitnessFunction",
    "FitnessParams",
    "GoalParams",
    "GoalTracker",
    "KickParams",
    "NoGoal",
    "SymmetryExpander",
    "SymmetryParams",
    "SymmetryPattern",
    "TrainingConfig",
    "clock_observation",
    "create_goal_tracker",
    "eval_genome",
    "eval_genomes",
    "generation_goal_seed",
    "init_worker",
    "kick_actions",
    "load_run_config",
    "load_training_config",
    "make_policy",
    "run_episode",
    "save_training_config_to_json",
    "save_training_config_to_pickle",
    "to_json",
]


# runs pickled before 2026-12-21 (training_config.pkl) refer to the old module paths of the episode mechanics
import sys as _sys

from neat_walking_robot.training import episode_mechanics as _mechanics

for _name in ("clock", "goals", "kick", "symmetry"):
    _sys.modules.setdefault(f"{__name__}.{_name}", getattr(_mechanics, _name))
