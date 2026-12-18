"""Tests for the training configuration (training/config.py): loading from YAML.

Contract (agreed 2026-11-28, changed 2026-12-02: the gait_scale section is gone, environment and
episode are set directly in the file; configs/train_config.yaml is the default; changed 2026-12-03:
the default file holds the settings of the 2026-12-02 distance runs, every training YAML is checked;
the training YAML files live in configs/train/ since 2026-12-03 evening; 2026-12-10: time_weight and
the F1/F2 series files removed, the diagnostic series files added):
- load_training_config(path, seed) builds TrainingConfig from a YAML file with the sections
  simulation, environment, robot, episode, fitness; an unknown or missing section, an unknown key
  and an invalid enum value fail with an error instead of being ignored,
- simulation: dt = 1 / physics_frequency, gravity as a tuple,
- environment: `type` chooses the params class (get_environment_data_type) and every field of that
  class is read from the file, start_pos included (lists become tuples). Every field of the chosen
  class without a default value must be present (e.g. cell_size for rough_environment), otherwise
  ValueError naming it. Keys of OTHER environment types are ignored (a flat run may keep terrain
  keys in its file); a key that belongs to no environment type is a typo and fails,
- episode: episode_time and k, both required; end_on_body_contact optional (default true, as in
  EpisodeParams; 2026-12-02), and only a YAML bool is accepted (a quoted "false" would be truthy),
- robot: a base spec by name plus overrides (lists become tuples),
- configs/train/train_config.yaml holds the settings of the 2026-12-02 `distance` runs (commit 1a05e35):
  square flat arena 200 m with the start in the centre, episode 30 s, 480 Hz physics, k = 8, A1
  without overrides, fitness `distance`, end_on_body_contact false (crawling allowed),
- fitness params come from the file (height_low, height_high, goal_bonus; defaults when left out);
  the removed time_weight and penalty fail,
- (2026-12-07) height thresholds height_low 0.13 and height_high 0.25 come from the file
  (tconfig_height.yaml removed by the user 2026-12-11),
- (2026-12-12) configs/train/tconfig_goal_a30.yaml (stage 1): tconfig_goal.yaml with goals turning by
  up to 30 deg and new goals every generation,
- (2026-12-10) diagnostic series: fr_toe, fl_toe, rr_toe, rl_toe, front_toes, rear_toes.yaml are
  all_toes.yaml (fixed trunk 1 m up, episode 10 s; scores all four toes, toes_path) with only
  fitness.function changed to the path of that toe or pair,
- calculate_stride_params(h, v, g) stays as a helper for choosing episode_time and arena size
  (Alexander 1976): stride_length = 2.3 * h * Fr**0.3, Fr = v**2 / (g * h), duration = length / v,
- every YAML in configs/train/ loads, and a rough terrain in it fits through the GUI shared
  memory (at most 8 MiB of float32 heights), so its runs can be replayed.
- (2026-12-10) episode.goal is optional (absent = no goal task); present, it must be a mapping with the
  fields of GoalParams, checked like the other sections (ValueError naming the problem) and against the
  arena while loading (goal distance, start inside the goal area). A fitness function that needs the goal
  task (GOAL_FITNESS) without episode.goal fails while loading. configs/train/tconfig_goal.yaml: GP with
  goal_bonus 0.05 and goals 5 m apart in a straight line (3 m until 2026-12-11).
"""

import dataclasses
import json
import math
from pathlib import Path

import neat
import numpy as np
import pytest
import yaml

from neat_walking_robot.environments import (
    BaseEnvironmentData,
    EnvironmentType,
    RoughEnvironmentData,
    create_environment,
)
from neat_walking_robot.neat_setup.setup import load_neat_config
from neat_walking_robot.robot import A1_ROBOT_SPEC, Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import config as cfg
from neat_walking_robot.training.clock import ClockParams, ClockSignal
from neat_walking_robot.training.fitness import FitnessFunction
from neat_walking_robot.training.goals import GoalParams
from neat_walking_robot.training.kick import KickParams
from neat_walking_robot.training.symmetry import SymmetryParams, SymmetryPattern

G = 9.81
REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_CONFIGS = REPO_ROOT / "configs" / "train"
DEFAULT_YAML = TRAIN_CONFIGS / "train_config.yaml"
TRAINING_YAMLS = sorted(TRAIN_CONFIGS.glob("*.yaml"))
SECTIONS = ["simulation", "environment", "robot", "episode", "fitness"]
GUI_SHARED_MEMORY = 8 * 1024 * 1024  # bytes; limit of PyBullet GUI uploads (measured 2026-12-02)

# Terrain keys of rough_environment, small enough for a quick test (6 x 2 m, as in conftest.py).
ROUGH_KEYS = {
    "cell_size": 0.05,
    "amplitude": 0.1,
    "transition_distance": 0.5,
    "n_waves": 6,
    "wavelength_range": [0.5, 2.0],
}
SMALL_ARENA = {"track_length": 6.0, "track_width": 2.0, "lowest_ground_point": -0.15}


def default_raw() -> dict:
    with open(DEFAULT_YAML, encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture
def default():
    return cfg.load_training_config(DEFAULT_YAML, seed=0)


@pytest.fixture
def load_modified(tmp_path):
    """Loads the default YAML after `change(raw)` has edited its dictionary."""
    def factory(change):
        raw = default_raw()
        change(raw)
        path = tmp_path / "modified.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        return cfg.load_training_config(path, seed=0)
    return factory


def make_rough(raw):
    raw["environment"].update(type=EnvironmentType.ROUGH.value, **SMALL_ARENA, **ROUGH_KEYS)


# --- stride formula (helper, kept) ------------------------------------------------

def test_stride_params_for_a1_at_half_a_metre_per_second():
    duration, length = cfg.calculate_stride_params(0.312, 0.5, G)
    assert length == pytest.approx(0.3385, abs=5e-4)
    assert duration == pytest.approx(0.6769, abs=5e-4)


@pytest.mark.parametrize("h, v", [(0.312, 0.25), (0.312, 1.0), (0.5, 0.5), (0.2, 0.8)])
def test_stride_params_follow_dynamic_similarity(h, v):
    """Independent check of the formula: relative stride length = 2.3 * Froude**0.3, and T * v = lambda."""
    duration, length = cfg.calculate_stride_params(h, v, G)
    froude = v ** 2 / (G * h)
    assert length / h == pytest.approx(2.3 * froude ** 0.3, rel=1e-12)
    assert duration * v == pytest.approx(length, rel=1e-12)


# --- the default file ------------------------------------------------------------

def test_default_config_builds_the_agreed_training(default):
    assert default.simulation_data.dt == pytest.approx(1 / 480)
    assert default.simulation_data.gravity == (0.0, 0.0, -9.81)
    assert default.env_type == EnvironmentType.FLAT
    assert type(default.env_data) is BaseEnvironmentData
    assert default.robot_spec == A1_ROBOT_SPEC
    assert default.episode_params.k == 8
    assert default.fitness_function == FitnessFunction.DISTANCE
    assert default.seed == 0


def test_default_keeps_the_episode_and_arena_of_the_2026_12_02_runs(default):
    """30 s in a square 200 m arena with the start in the centre (the distance runs of 2026-12-02)."""
    assert default.episode_params.episode_time == pytest.approx(30.0)
    assert default.env_data.track_length == pytest.approx(200.0)
    assert default.env_data.track_width == pytest.approx(default.env_data.track_length)
    assert tuple(default.env_data.start_pos) == (0, 0)


# --- every training file in configs/train/ ------------------------------------------------

def test_training_files_are_found():
    """An empty TRAINING_YAMLS (wrong folder) would silently skip every test parametrized with it."""
    names = {path.name for path in TRAINING_YAMLS}
    assert {"train_config.yaml", "all_toes.yaml", "fr_toe.yaml", "tconfig_goal.yaml"} <= names


@pytest.mark.parametrize("path", TRAINING_YAMLS, ids=lambda path: path.name)
def test_every_training_file_loads(path):
    config = cfg.load_training_config(path, seed=0)
    assert config.episode_params.episode_time > 0


@pytest.mark.parametrize("path", TRAINING_YAMLS, ids=lambda path: path.name)
def test_rough_terrain_in_a_training_file_fits_the_gui(path):
    config = cfg.load_training_config(path, seed=0)
    if config.env_type != EnvironmentType.ROUGH:
        pytest.skip("no heightfield")
    env = config.env_data
    rows = round(env.track_length / env.cell_size) + 1
    cols = round(env.track_width / env.cell_size) + 1
    assert rows * cols * 4 <= GUI_SHARED_MEMORY


def test_example_rough_file_builds_terrain_with_a_flat_start(client):
    path = TRAIN_CONFIGS / "train_config_rough.yaml"
    config = cfg.load_training_config(path, seed=0)
    assert type(config.env_data) is RoughEnvironmentData
    prepare_simulation(config.simulation_data, client)
    env = create_environment(config.env_type, config.env_data, client, config.seed)
    robot = Robot(config.robot_spec, env.get_starting_pos(), client)
    assert robot.get_toes_contact_points() == dict.fromkeys(A1_ROBOT_SPEC.toes_links_names, 1)
    x, y = config.env_data.start_pos
    assert env.get_ground_level(x, y) == pytest.approx(0.0, abs=1e-3)


# --- values from the file reach the config ------------------------------------------

def test_gravity_comes_from_the_file_and_no_longer_changes_episode_or_arena(load_modified, default):
    def change(raw):
        raw["simulation"]["gravity"] = [0.0, 0.0, -9.0]
    config = load_modified(change)
    assert config.simulation_data.gravity == (0.0, 0.0, -9.0)
    assert config.episode_params == default.episode_params
    assert config.env_data == default.env_data


def test_physics_frequency_and_solver_iterations(load_modified):
    def change(raw):
        raw["simulation"]["physics_frequency"] = 480
        raw["simulation"]["num_solver_iterations"] = 80
        raw["episode"]["k"] = 8
    config = load_modified(change)
    assert config.simulation_data.dt == pytest.approx(1 / 480)
    assert config.simulation_data.num_solver_iterations == 80
    assert config.episode_params.k == 8


def test_episode_time_comes_from_the_file(load_modified):
    def change(raw):
        raw["episode"]["episode_time"] = 12.5
    assert load_modified(change).episode_params.episode_time == pytest.approx(12.5)


def test_arena_size_comes_from_the_file(load_modified):
    """A rectangle on purpose: length and width are read separately."""
    def change(raw):
        raw["environment"].update(track_length=40.0, track_width=30.0)
    config = load_modified(change)
    assert (config.env_data.track_length, config.env_data.track_width) == (40.0, 30.0)


def test_start_pos_comes_from_the_file_as_a_tuple(load_modified):
    def change(raw):
        raw["environment"]["start_pos"] = [12.5, -7.0]
    assert load_modified(change).env_data.start_pos == (12.5, -7.0)


def test_start_pos_and_other_defaults_may_be_left_out(load_modified):
    """start_pos, lowest_ground_point and buffer_space have defaults; leaving them out is allowed."""
    def change(raw):
        for key in ("start_pos", "lowest_ground_point", "buffer_space"):
            raw["environment"].pop(key, None)
    config = load_modified(change)
    assert tuple(config.env_data.start_pos) == (0, 0)
    assert config.env_data.lowest_ground_point == 0.0
    assert config.env_data.buffer_space == 0.5


def test_environment_fields_come_from_the_file(load_modified):
    def change(raw):
        raw["environment"].update(friction=0.7, wall_height=2.0, buffer_space=0.8)
    config = load_modified(change)
    assert config.env_data.friction == pytest.approx(0.7)
    assert config.env_data.wall_height == pytest.approx(2.0)
    assert config.env_data.buffer_space == pytest.approx(0.8)


def test_rough_environment_gets_every_terrain_key(load_modified):
    config = load_modified(make_rough)
    assert config.env_type == EnvironmentType.ROUGH
    assert type(config.env_data) is RoughEnvironmentData
    assert config.env_data.cell_size == pytest.approx(0.05)
    assert config.env_data.amplitude == pytest.approx(0.1)
    assert config.env_data.transition_distance == pytest.approx(0.5)
    assert config.env_data.n_waves == 6
    assert config.env_data.wavelength_range == (0.5, 2.0)  # a tuple, as the frozen dataclass expects
    assert config.env_data.track_length == pytest.approx(6.0)


@pytest.mark.parametrize("key", sorted(ROUGH_KEYS))
def test_rough_environment_without_a_terrain_key_fails_and_names_it(load_modified, key):
    def change(raw):
        make_rough(raw)
        del raw["environment"][key]
    with pytest.raises(ValueError, match=key):
        load_modified(change)


def test_flat_environment_ignores_keys_of_other_environment_types(load_modified, default):
    """A flat run may keep the terrain keys (and the ramp's incline) in its file."""
    def change(raw):
        raw["environment"].update(**ROUGH_KEYS, incline=10.0)
    config = load_modified(change)
    assert type(config.env_data) is BaseEnvironmentData
    assert config.env_data == default.env_data


@pytest.mark.parametrize(
    "key", ["track_length", "track_width", "wall_height", "wall_thickness", "ground_thickness", "friction"]
)
def test_flat_environment_without_a_base_key_fails_and_names_it(load_modified, key):
    def change(raw):
        del raw["environment"][key]
    with pytest.raises(ValueError, match=key):
        load_modified(change)


def test_environment_without_type_fails(load_modified):
    def change(raw):
        del raw["environment"]["type"]
    with pytest.raises(ValueError, match="type"):
        load_modified(change)


def test_default_has_no_body_contact_criterion(default):
    """As in the 2026-12-02 distance runs."""
    assert default.episode_params.end_on_body_contact is False


@pytest.mark.parametrize("path", TRAINING_YAMLS, ids=lambda path: path.name)
def test_every_training_file_states_the_body_contact_flag(path):
    with open(path, encoding="utf-8") as f:
        assert isinstance(yaml.safe_load(f)["episode"]["end_on_body_contact"], bool)


@pytest.mark.parametrize("value", [True, False])
def test_end_on_body_contact_comes_from_the_file(load_modified, value):
    def change(raw):
        raw["episode"]["end_on_body_contact"] = value
    assert load_modified(change).episode_params.end_on_body_contact is value


def test_end_on_body_contact_defaults_to_true_when_left_out(load_modified):
    def change(raw):
        raw["episode"].pop("end_on_body_contact", None)
    assert load_modified(change).episode_params.end_on_body_contact is True


@pytest.mark.parametrize("value", ["false", "no", 0, 1, None])
def test_end_on_body_contact_must_be_a_bool(load_modified, value):
    """The string "false" is truthy in Python: it would silently keep the criterion on."""
    def change(raw):
        raw["episode"]["end_on_body_contact"] = value
    with pytest.raises(ValueError, match="end_on_body_contact"):
        load_modified(change)


@pytest.mark.parametrize("key", ["episode_time", "k"])
def test_episode_without_a_key_fails_and_names_it(load_modified, key):
    def change(raw):
        del raw["episode"][key]
    with pytest.raises(ValueError, match=key):
        load_modified(change)


def test_robot_overrides_are_applied_on_the_named_spec(load_modified):
    """The fixed-base experiment as a file: overrides change only the named fields."""
    def change(raw):
        raw["robot"]["overrides"] = {"use_fixed_base": True, "start_height": 1.0}
        raw["fitness"]["function"] = "toes_path"
    config = load_modified(change)
    assert config.robot_spec.use_fixed_base is True
    assert config.robot_spec.start_height == pytest.approx(1.0)
    assert config.robot_spec.rest_position == A1_ROBOT_SPEC.rest_position
    assert config.fitness_function == FitnessFunction.TOES_PATH


def test_list_overrides_become_tuples(load_modified):
    """YAML has no tuples, RobotSpec keeps sequences as tuples (frozen, comparable)."""
    def change(raw):
        raw["robot"]["overrides"] = {"toes_links_names": ["FR_toe", "FL_toe", "RR_toe", "RL_toe"]}
    config = load_modified(change)
    assert config.robot_spec.toes_links_names == ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
    assert config.robot_spec == A1_ROBOT_SPEC


@pytest.mark.parametrize("params", [{"time_weight": 0.05}, {"penalty": 1.0}])
def test_removed_fitness_params_fail(load_modified, params):
    """An old file with time_weight / penalty must fail, not run with silently ignored keys."""
    def change(raw):
        raw["fitness"]["params"] = params
    with pytest.raises((TypeError, ValueError)):
        load_modified(change)


def _series_raw(name: str) -> dict:
    with open(TRAIN_CONFIGS / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_stage_1_file_turns_by_30_degrees_with_new_goals_every_generation():
    stage_0 = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal.yaml", seed=0)
    stage_1 = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal_a30.yaml", seed=0)
    goal = stage_1.episode_params.goal
    assert goal.max_turn_angle == pytest.approx(math.radians(30), abs=1e-6)
    assert goal.new_goals_every_generation is True
    assert dataclasses.replace(goal, max_turn_angle=0.0, new_goals_every_generation=False) == stage_0.episode_params.goal
    assert stage_0.episode_params.goal.new_goals_every_generation is False
    assert dataclasses.replace(stage_1, episode_params=stage_0.episode_params) == stage_0


def test_height_params_come_from_the_file_and_default_when_left_out(load_modified):
    def given(raw):
        raw["fitness"]["params"] = {"height_low": 0.1, "height_high": 0.3}

    def left_out(raw):
        raw["fitness"]["params"] = {}
    params = load_modified(given).fitness_params
    assert (params.height_low, params.height_high) == (pytest.approx(0.1), pytest.approx(0.3))
    params = load_modified(left_out).fitness_params
    assert (params.height_low, params.height_high) == (pytest.approx(0.13), pytest.approx(0.25))


DIAGNOSTIC = {"fr_toe.yaml": "FR_toe_path", "fl_toe.yaml": "FL_toe_path", "rr_toe.yaml": "RR_toe_path",
              "rl_toe.yaml": "RL_toe_path", "front_toes.yaml": "front_toes_path", "rear_toes.yaml": "rear_toes_path"}


def test_diagnostic_files_are_the_all_toes_file_with_their_own_toes():
    """One change at a time: every diagnostic series differs from all_toes.yaml only in the scored toes."""
    base = _series_raw("all_toes.yaml")
    assert base["fitness"]["function"] == "toes_path"
    assert base["robot"]["overrides"] == {"use_fixed_base": True, "start_height": 1.0}
    assert base["episode"]["episode_time"] == 10
    for name, function in DIAGNOSTIC.items():
        raw = _series_raw(name)
        assert raw["fitness"].pop("function") == function, name
        assert raw == {**base, "fitness": {k: v for k, v in base["fitness"].items() if k != "function"}}, name


# --- errors instead of silent mistakes ---------------------------------------------

@pytest.mark.parametrize("section", SECTIONS)
def test_unknown_key_in_a_section_fails(load_modified, section):
    """A typo such as `fricton` must not be ignored (the default value would be used silently)."""
    def change(raw):
        raw[section]["a_misspelled_key"] = 1
    with pytest.raises((ValueError, TypeError)):
        load_modified(change)


def test_misspelled_optional_environment_key_fails(load_modified):
    """`start_pso` belongs to no environment type: without the error the start would silently be (0, 0)."""
    def change(raw):
        raw["environment"]["start_pso"] = [5.0, 5.0]
    with pytest.raises(ValueError, match="start_pso"):
        load_modified(change)


def test_unknown_section_fails(load_modified):
    def change(raw):
        raw["enviroment"] = {}
    with pytest.raises(ValueError):
        load_modified(change)


@pytest.mark.parametrize("section", SECTIONS)
def test_missing_section_fails(load_modified, section):
    def change(raw):
        del raw[section]
    with pytest.raises((ValueError, KeyError)):
        load_modified(change)


@pytest.mark.parametrize("where, value", [("environment", "maze_environment"), ("fitness", "speed")])
def test_invalid_enum_value_fails(load_modified, where, value):
    def change(raw):
        raw[where]["type" if where == "environment" else "function"] = value
    with pytest.raises(ValueError):
        load_modified(change)


def test_unknown_robot_spec_fails(load_modified):
    def change(raw):
        raw["robot"]["spec"] = "go1"
    with pytest.raises((KeyError, ValueError)):
        load_modified(change)


@pytest.mark.parametrize(
    "where, key, value",
    [
        ("environment", "friction", -1.0),
        ("environment", "start_pos", [500.0, 0.0]),  # behind the wall of the 203 m arena
        ("episode", "episode_time", 0.0),
    ],
)
def test_invalid_value_is_still_rejected_by_the_dataclass(load_modified, where, key, value):
    """Validation in __post_init__ still runs for values read from a file."""
    def change(raw):
        raw[where][key] = value
    with pytest.raises(ValueError):
        load_modified(change)



# --- goal task (2026-12-10) ------------------------------------------------------------

GOAL = {"distance": 3.0, "max_turn_angle": 0.5}


def _change(**sections):
    def change(raw):
        for section, values in sections.items():
            raw[section].update(values)
    return change


def test_goal_comes_from_the_file_with_the_other_episode_keys(load_modified, default):
    assert default.episode_params.goal is None
    # end_on_body_contact defaults to true, so false shows that the other keys are still read
    loaded = load_modified(_change(episode={"goal": GOAL, "k": 4, "end_on_body_contact": False}))
    assert loaded.episode_params.goal == GoalParams(**GOAL)
    assert (loaded.episode_params.k, loaded.episode_params.end_on_body_contact) == (4, False)


@pytest.mark.parametrize("goal, match", [
    ({"distance": 3.0, "max_turn_angel": 0.0}, "max_turn_angel"),
    ({"distance": 3.0}, "max_turn_angle"),
    ({"distance": 150.0, "max_turn_angle": 0.0}, "distance"),  # too far for the 200 m arena
])
def test_invalid_goal_fails_while_loading(load_modified, goal, match):
    with pytest.raises(ValueError, match=match):
        load_modified(_change(episode={"goal": goal}))


def test_start_outside_the_goal_area_fails_while_loading(load_modified):
    # 200 m arena: the start may lie up to 99.5 m from the centre, goals only up to 99 m
    with pytest.raises(ValueError, match="start"):
        load_modified(_change(environment={"start_pos": [99.2, 0.0]}, episode={"goal": GOAL}))


def test_goal_fitness_needs_the_goal_task(load_modified):
    with pytest.raises(ValueError, match="episode.goal"):
        load_modified(_change(fitness={"function": "goal_progress_x_height"}))
    loaded = load_modified(_change(fitness={"function": "goal_progress_x_height"}, episode={"goal": GOAL}))
    assert loaded.fitness_function == FitnessFunction.GP
    # the goal task with another fitness function is allowed
    assert load_modified(_change(episode={"goal": GOAL})).fitness_function == FitnessFunction.DISTANCE


def test_goal_file_trains_gp_with_goals_ahead():
    loaded = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal.yaml", seed=0)
    assert loaded.fitness_function == FitnessFunction.GP
    assert loaded.episode_params.goal == GoalParams(distance=5.0, max_turn_angle=0.0)
    assert loaded.fitness_params.goal_bonus == pytest.approx(0.05)


# --- clock inputs (2026-12-17) ------------------------------------------------
# episode.clock is optional (absent = no clock inputs); present, it must be a mapping (otherwise TypeError, like
# episode.goal since 2026-12-17) with signal (a
# ClockSignal value) and frequency > 0, checked like episode.goal. Series E1: tconfig_goal_clock_<s><f>.yaml
# are tconfig_goal.yaml with only the clock added; PD25_t18_clock.ini is PD25_t18.ini with 34 inputs.

CLOCK = {"signal": "sin_cos", "frequency": 3.0}


def test_clock_comes_from_the_file_with_the_other_episode_keys(load_modified, default):
    assert default.episode_params.clock is None
    loaded = load_modified(_change(episode={"clock": CLOCK, "goal": GOAL, "k": 4}))
    assert loaded.episode_params.clock == ClockParams(signal=ClockSignal.SIN_COS, frequency=3.0)
    assert loaded.episode_params.goal == GoalParams(**GOAL)
    assert loaded.episode_params.k == 4


@pytest.mark.parametrize("clock, match", [
    ({"signal": "sin_cos", "frequncy": 3.0}, "frequncy"),
    ({"signal": "sin_cos"}, "frequency"),
    ({"signal": "triangle", "frequency": 3.0}, "triangle"),
    ({"signal": "square", "frequency": 0}, "frequency"),
])
def test_invalid_clock_fails_while_loading(load_modified, clock, match):
    with pytest.raises(ValueError, match=match):
        load_modified(_change(episode={"clock": clock}))


@pytest.mark.parametrize("key", ["goal", "clock"])
def test_empty_goal_or_clock_section_fails_with_type_error(load_modified, key):
    # an empty `goal:` / `clock:` in the file is None, not a mapping (TypeError since 2026-12-17, ruff TRY004)
    with pytest.raises(TypeError, match=f"episode.{key}"):
        load_modified(_change(episode={key: None}))


def test_clock_is_saved_in_the_json_of_the_run(load_modified, tmp_path):
    cfg.save_training_config_to_json(load_modified(_change(episode={"clock": CLOCK})), tmp_path)
    saved = json.loads((tmp_path / "training_config.json").read_text(encoding="utf-8"))
    assert saved["episode_params"]["clock"] == {"signal": "SIN_COS", "frequency": 3.0}


def test_clock_series_files_are_stage_0_with_only_the_clock_added():
    stage_0 = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal.yaml", seed=0)
    expected = {
        "sc15": (ClockSignal.SIN_COS, 1.5), "sc30": (ClockSignal.SIN_COS, 3.0),
        "sq15": (ClockSignal.SQUARE, 1.5), "sq30": (ClockSignal.SQUARE, 3.0),
    }
    for name, (signal, frequency) in expected.items():
        loaded = cfg.load_training_config(TRAIN_CONFIGS / f"tconfig_goal_clock_{name}.yaml", seed=0)
        assert loaded.episode_params.clock == ClockParams(signal=signal, frequency=frequency), name
        without_clock = dataclasses.replace(loaded.episode_params, clock=None)
        assert dataclasses.replace(loaded, episode_params=without_clock) == stage_0, name

    neat_configs = REPO_ROOT / "configs" / "neat"
    old = (neat_configs / "PD25_t18.ini").read_text().splitlines()
    new = (neat_configs / "PD25_t18_clock.ini").read_text().splitlines()
    assert len(old) == len(new)
    assert [(a, b) for a, b in zip(old, new) if a != b] == [
        ("num_inputs              = 32", "num_inputs              = 34")]


# --- kick and symmetry (2026-12-18) ---------------------------------------------
# episode.kick {duration, velocity} and episode.symmetry {pattern} are optional (absent = off), mappings (TypeError
# otherwise) checked like episode.clock. kick.duration must be shorter than episode_time; symmetry needs the clock
# and a whole number of actions per clock period, checked while loading. Series E2: tconfig_stand_clock_sc30.yaml
# and tconfig_goal_clock_sc30_sym.yaml are tconfig_goal_clock_sc30.yaml with only their changes;
# PD25_t18_clock_sym.ini is PD25_t18_clock.ini with 3 outputs.

KICK = {"duration": 0.5, "velocity": 0.15}


def test_kick_and_symmetry_come_from_the_file_with_the_other_episode_keys(load_modified, default):
    assert default.episode_params.kick is None and default.episode_params.symmetry is None
    loaded = load_modified(_change(episode={"kick": KICK, "clock": CLOCK, "symmetry": {"pattern": "trot"}, "k": 8}))
    assert loaded.episode_params.kick == KickParams(duration=0.5, velocity=0.15)
    assert loaded.episode_params.symmetry == SymmetryParams(pattern=SymmetryPattern.TROT)
    assert loaded.episode_params.clock == ClockParams(signal=ClockSignal.SIN_COS, frequency=3.0)
    assert loaded.episode_params.k == 8


@pytest.mark.parametrize("episode, match", [
    ({"kick": {"duration": 0.5, "velocty": 0.15}}, "velocty"),
    ({"kick": {"duration": 0.5}}, "velocity"),
    ({"kick": {"duration": 0.5, "velocity": 1.5}}, "velocity"),
    ({"kick": {"duration": 30.0, "velocity": 0.15}}, "episode_time"),
    ({"symmetry": {"pattern": "trot"}}, "clock"),
    ({"symmetry": {"pattern": "gallop"}, "clock": CLOCK}, "gallop"),
    ({"symmetry": {"pattern": "trot", "leader": "FL"}, "clock": CLOCK}, "leader"),
    ({"symmetry": {"pattern": "trot"}, "clock": {"signal": "sin_cos", "frequency": 7.0}}, "whole number"),
])
def test_invalid_kick_or_symmetry_fails_while_loading(load_modified, episode, match):
    with pytest.raises(ValueError, match=match):
        load_modified(_change(episode=episode))


@pytest.mark.parametrize("key", ["kick", "symmetry"])
def test_empty_kick_or_symmetry_section_fails_with_type_error(load_modified, key):
    with pytest.raises(TypeError, match=f"episode.{key}"):
        load_modified(_change(episode={key: None}))


def test_kick_and_symmetry_are_saved_in_the_json_of_the_run(load_modified, tmp_path):
    loaded = load_modified(_change(episode={"kick": KICK, "clock": CLOCK, "symmetry": {"pattern": "trot"}}))
    cfg.save_training_config_to_json(loaded, tmp_path)
    saved = json.loads((tmp_path / "training_config.json").read_text(encoding="utf-8"))
    assert saved["episode_params"]["kick"] == KICK
    assert saved["episode_params"]["symmetry"] == {"pattern": "TROT"}


def test_posture_sigma_comes_from_the_file(load_modified):
    loaded = load_modified(_change(fitness={"function": "posture_x_height", "params": {"posture_sigma": 0.8}}))
    assert loaded.fitness_function == FitnessFunction.POSTURE
    assert loaded.fitness_params.posture_sigma == pytest.approx(0.8)


def test_e2_files_are_the_e1_sc30_file_with_only_their_changes():
    sc30 = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal_clock_sc30.yaml", seed=0)

    stand = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_stand_clock_sc30.yaml", seed=0)
    assert stand.fitness_function == FitnessFunction.POSTURE
    # velocity 0.15 lowered to 0.10 by the user after the first standing test (2026-12-18)
    assert stand.episode_params.kick == KickParams(duration=0.5, velocity=0.10)
    assert stand.episode_params.goal.new_goals_every_generation
    assert (stand.fitness_params.posture_sigma, stand.episode_params.episode_time) == (0.5, 10)
    expected = dataclasses.replace(
        sc30,
        episode_params=dataclasses.replace(sc30.episode_params, episode_time=10, kick=stand.episode_params.kick,
                                           goal=dataclasses.replace(sc30.episode_params.goal,
                                                                    new_goals_every_generation=True)),
        fitness_function=FitnessFunction.POSTURE,
        fitness_params=dataclasses.replace(sc30.fitness_params, goal_bonus=0.0),
    )
    assert stand == expected

    sym = cfg.load_training_config(TRAIN_CONFIGS / "tconfig_goal_clock_sc30_sym.yaml", seed=0)
    assert sym.episode_params.symmetry == SymmetryParams(pattern=SymmetryPattern.TROT)
    assert dataclasses.replace(sym, episode_params=dataclasses.replace(sym.episode_params, symmetry=None)) == sc30

    neat_configs = REPO_ROOT / "configs" / "neat"
    old = (neat_configs / "PD25_t18_clock.ini").read_text().splitlines()
    new = (neat_configs / "PD25_t18_clock_sym.ini").read_text().splitlines()
    assert len(old) == len(new)
    assert [(a, b) for a, b in zip(old, new) if a != b] == [
        ("num_outputs             = 12", "num_outputs             = 3")]


# --- centred joint inputs and the start from the zero network (2026-12-18) -------------
# robot.overrides {center_joint_positions: true} switches the centring on (RobotSpec field). The _c files are their
# files without _c with only that override (and the comment) changed. U_t18_clock_null.ini: PD25_t18_clock.ini
# that starts from the network that outputs 0 (unconnected, weights and biases initialised to 0), without bias
# mutation and with weight_mutate_power 0.1; _null_p03 the same with 0.3.

def test_centring_comes_from_the_robot_overrides(load_modified, default):
    assert default.robot_spec.center_joint_positions is False
    loaded = load_modified(_change(robot={"overrides": {"center_joint_positions": True}}))
    assert loaded.robot_spec == dataclasses.replace(A1_ROBOT_SPEC, center_joint_positions=True)


@pytest.mark.parametrize("name", ["tconfig_stand_clock_sc30", "tconfig_goal_clock_sc30", "tconfig_goal_clock_sc30_sym"])
def test_centred_files_differ_only_by_the_centring(name):
    plain = cfg.load_training_config(TRAIN_CONFIGS / f"{name}.yaml", seed=0)
    centred = cfg.load_training_config(TRAIN_CONFIGS / f"{name}_c.yaml", seed=0)
    assert centred.robot_spec.center_joint_positions is True
    assert dataclasses.replace(centred, robot_spec=plain.robot_spec) == plain


def _ini_changes(old: str, new: str) -> list:
    neat_configs = REPO_ROOT / "configs" / "neat"
    a = (neat_configs / old).read_text().splitlines()
    b = (neat_configs / new).read_text().splitlines()
    assert len(a) == len(b)
    return [(x.split("=")[0].strip(), y.split("=")[1].strip()) for x, y in zip(a, b) if x != y]


def test_null_ini_starts_from_the_zero_network_without_bias_mutation():
    assert _ini_changes("PD25_t18_clock.ini", "U_t18_clock_null.ini") == [
        ("initial_connection", "unconnected"), ("bias_init_stdev", "0.0"), ("bias_mutate_rate", "0.0"),
        ("weight_init_stdev", "0.0"), ("weight_mutate_power", "0.1")]
    assert _ini_changes("U_t18_clock_null.ini", "U_t18_clock_null_p03.ini") == [("weight_mutate_power", "0.3")]


@pytest.mark.parametrize("ini", ["U_t18_clock_null.ini", "U_t18_clock_null_p03.ini"])
def test_null_ini_networks_output_zero_for_any_input(ini):
    config = load_neat_config(REPO_ROOT / "configs" / "neat" / ini)
    population = neat.Population(config, seed=0)
    rng = np.random.default_rng(0)
    for genome in list(population.population.values())[:20]:
        net = neat.nn.FeedForwardNetwork.create(genome, config)
        assert net.activate(list(rng.uniform(-1, 1, 34))) == [0.0] * 12
