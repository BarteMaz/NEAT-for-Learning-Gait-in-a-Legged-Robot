"""Tests for runs with new goals every generation: their replay (analysis/replay.py) and the validation
of their best genomes on fixed routes (analysis/validation.py, scripts/validate.py).

Contract (2026-12-12):
- episode_goal_seed(config, generation): the run's seed, unless the goal task draws new goals every
  generation: then generation_goal_seed(run seed, generation); a run pickled before the field existed
  counts as without it,
- replay_best_genomes re-simulates the best genome of every generation with the goal seed of its
  generation, so on the training machine the replayed fitness equals the saved one in every generation,
- validate_genomes simulates the best genome of every chosen generation on the same routes
  (goal seeds VALIDATION_SEED_BASE + 0 .. paths - 1), each genome key once per route; the result does
  not depend on the number of worker processes; max_turn_angle replaces the routes' turn angle;
  best_candidate is the highest mean fitness (the earlier generation on a tie),
- scripts/validate.py validates the last --last generations (plus every --every-th, or exactly
  --generations) and writes validation_<angle>deg_<paths>paths.csv into the run directory.
A real run with new goals every generation is made once per module with train.py (6 genomes,
3 generations, 1 s episodes, goals turning by up to 30 deg).
"""

import argparse
import csv
import importlib.util
import math
import types
from pathlib import Path

import pybullet as p
import pytest
import yaml

from neat_walking_robot.analysis import replay, validation
from neat_walking_robot.analysis.runs import find_runs, load_run
from neat_walking_robot.training import evaluation
from neat_walking_robot.training.episode_mechanics.goals import (
    GoalParams,
    generation_goal_seed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATIONS = 3
SERIES = "goals"
SEED = 4


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def goal_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("project")
    neat_dir, train_dir = root / "configs" / "neat", root / "configs" / "train"
    neat_dir.mkdir(parents=True)
    train_dir.mkdir()
    ini = (REPO_ROOT / "configs" / "neat" / "a1_02.ini").read_text()
    ini = "\n".join("pop_size = 6" if line.startswith("pop_size") else line for line in ini.splitlines())
    (neat_dir / "small.ini").write_text(ini)
    raw = yaml.safe_load((REPO_ROOT / "configs" / "train" / "tconfig_goal_a30.yaml").read_text(encoding="utf-8"))
    raw["episode"]["episode_time"] = 1.0
    (train_dir / "short.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")

    train = _load_script("train")
    train.RESULTS_PATH = root / "results"
    train.TRAIN_CONFIG_PATH = train_dir
    train.NEAT_CONFIG_PATH = neat_dir
    train.main(argparse.Namespace(name="g", seed=SEED, generations=GENERATIONS, workers=0, pop_size=None,
                                  train_config="short.yaml", neat_config="small.ini", series=SERIES, restore=None))
    if "client" in evaluation._worker:
        p.disconnect(evaluation._worker["client"])
    evaluation._worker.clear()
    [run_dir] = find_runs([root / "results" / SERIES], ["g_*"])
    return load_run(run_dir)


def test_episode_goal_seed():
    def config(goal):
        return types.SimpleNamespace(seed=7, episode_params=types.SimpleNamespace(goal=goal))

    fixed = GoalParams(distance=5.0, max_turn_angle=0.5)
    new = GoalParams(distance=5.0, max_turn_angle=0.5, new_goals_every_generation=True)
    old_pickle = types.SimpleNamespace(distance=5.0, max_turn_angle=0.5)  # pickled before the field existed
    for goal, expected in [(None, [7, 7, 7]), (fixed, [7, 7, 7]), (old_pickle, [7, 7, 7]),
                           (new, [generation_goal_seed(7, g) for g in range(3)])]:
        assert [replay.episode_goal_seed(config(goal), g) for g in range(3)] == expected


def test_replay_uses_the_goals_of_every_generation(goal_run, monkeypatch, tmp_path):
    seen = []
    real_run_episode = replay.run_episode

    def spy(*args, goal_seed=0, **kwargs):
        seen.append(goal_seed)
        return real_run_episode(*args, goal_seed=goal_seed, **kwargs)

    monkeypatch.setattr(replay, "run_episode", spy)
    records = replay.replay_best_genomes(goal_run, use_cache=False)
    assert seen == [generation_goal_seed(SEED, g) for g in range(GENERATIONS)]
    assert replay.fitness_mismatches(records) == 0
    # the run's seed gives other goals, so the check above would catch a replay that ignores the generation
    with_run_seed = replay.simulate_genomes(goal_run, goal_run.best_genomes)
    assert any(with_run_seed[g.key][1] != g.fitness for g in goal_run.best_genomes)


def test_validation_runs_every_genome_once_on_the_same_routes(goal_run, monkeypatch):
    seen = []
    real_run_episode = replay.run_episode

    def spy(robot, env, policy, dt, params, goal_seed=0):
        seen.append(goal_seed)
        return real_run_episode(robot, env, policy, dt, params, goal_seed=goal_seed)

    monkeypatch.setattr(replay, "run_episode", spy)
    generations = list(range(GENERATIONS)) * 2
    records = validation.validate_genomes(goal_run, generations, paths=3)
    keys = {g.key for g in goal_run.best_genomes}
    assert sorted(seen) == sorted(validation.validation_seeds(3) * len(keys))
    assert validation.validation_seeds(3) == [validation.VALIDATION_SEED_BASE + k for k in range(3)]
    assert [r.generation for r in records] == generations
    for r in records:
        genome = goal_run.best_genomes[r.generation]
        assert (r.genome_key, r.saved_fitness, r.paths) == (genome.key, genome.fitness, 3)
        assert r.min_fitness <= r.mean_fitness
        assert 0 <= r.early_ends <= 3 and 0.0 <= r.body_contact_share <= 1.0


def test_validation_does_not_depend_on_the_workers(goal_run):
    alone = validation.validate_genomes(goal_run, [0, GENERATIONS - 1], paths=2, workers=1)
    split = validation.validate_genomes(goal_run, [0, GENERATIONS - 1], paths=2, workers=2)
    assert alone == split


def test_turn_angle_of_the_routes_can_be_replaced(goal_run):
    straight = validation.with_turn_angle(goal_run, 0.0)
    assert straight.training_config.episode_params.goal.max_turn_angle == 0.0
    assert validation.with_turn_angle(goal_run, None) is goal_run
    # straight routes are all the same, so every route gives the same fitness
    [record] = validation.validate_genomes(goal_run, [GENERATIONS - 1], paths=3, max_turn_angle=0.0)
    assert record.min_fitness == pytest.approx(record.mean_fitness)
    [turning] = validation.validate_genomes(goal_run, [GENERATIONS - 1], paths=3)
    assert turning.min_fitness < turning.mean_fitness
    no_goal = types.SimpleNamespace(training_config=types.SimpleNamespace(episode_params=types.SimpleNamespace(goal=None)))
    with pytest.raises(ValueError, match="no goal task"):
        validation.with_turn_angle(no_goal, 0.5)


def test_best_candidate_and_bad_arguments(goal_run):
    def record(generation, mean):
        return validation.ValidationRecord(generation, 1, 0.0, mean, 0.0, 0.0, 0, 0.2, 0.0, 1)

    assert validation.best_candidate([record(0, 0.1), record(1, 0.3), record(2, 0.3)]).generation == 1
    for call in (lambda: validation.best_candidate([]),
                 lambda: validation.validation_seeds(0),
                 lambda: validation.validate_genomes(goal_run, [GENERATIONS], paths=1)):
        with pytest.raises(ValueError):
            call()


def test_validate_script(goal_run, monkeypatch, capsys):
    script = _load_script("validate")
    for (n, last, every, listed), expected in [((300, 30, None, None), list(range(270, 300))),
                                               ((100, 5, 50, None), [0, 50, 95, 96, 97, 98, 99]),
                                               ((3, 30, None, None), [0, 1, 2]),
                                               ((300, 30, 10, [7, 3, 7]), [3, 7])]:
        assert script.chosen_generations(n, last, every, listed) == expected

    results = goal_run.path.parent.parent
    monkeypatch.setattr(script, "PROJECT_ROOT", results.parent)
    script.main(argparse.Namespace(series=SERIES, run_name=goal_run.path.name, paths=2, last=2, every=None,
                                   generations=None, max_turn_angle=None, workers=1))
    with open(goal_run.path / "validation_30deg_2paths.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["generation"]) for r in rows] == [GENERATIONS - 2, GENERATIONS - 1]
    best = max(rows, key=lambda r: float(r["mean_fitness"]))
    assert f"--generation {best['generation']}" in capsys.readouterr().out
    assert math.degrees(goal_run.training_config.episode_params.goal.max_turn_angle) == pytest.approx(30, abs=1e-4)
