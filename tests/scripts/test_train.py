"""Tests for the training script (scripts/train.py).

Contract (agreed 2026-11-19 / 2026-11-21, configuration files 2026-11-28; 2026-12-03: the .ini uses the
custom activation plain_tanh, so a saved run is reloaded with load_neat_config, as replay.py does):
- every run writes into its own directory results/<series>/<name>_<seed>_<date-time>/ and never
  reuses an existing one; --series is required (2026-12-05: runs grouped by series) and is
  recorded in run_data.json,
- --train_config and --neat_config take file names; the training YAML is read from
  TRAIN_CONFIG_PATH (configs/train/) and the NEAT .ini from NEAT_CONFIG_PATH (configs/neat/)
  (two folders since 2026-12-03 evening; a file in the wrong folder is not found),
- the run directory holds everything needed to reproduce and replay the run: copies of the
  training YAML and of the NEAT .ini, TrainingConfig (pickle and JSON) pointing at the copied
  .ini, run arguments, statistics CSVs, the best genome of every generation and the winner,
- variants (fitness, fixed base, ...) are separate YAML files; what the file says reaches the
  saved config,
- --pop_size overrides pop_size from the .ini,
- checkpoints go to the run directory, not to the current working directory,
- the serial mode (--workers 0 or 1) and the parallel mode give identical results,
- the saved winner re-evaluates to exactly its saved fitness (determinism).

The script is not a package module, so it is loaded from its file path. RESULTS_PATH,
TRAIN_CONFIG_PATH and NEAT_CONFIG_PATH are replaced in the loaded module: results go to a temporary
directory, and the configs come from temporary train/ and neat/ folders with copies of
configs/train/train_config.yaml (only episode_time lowered to 1.35 s) and configs/neat/a1.ini, so the
tests stay fast.
"""

import argparse
import csv
import importlib.util
import json
import multiprocessing as mp
import pickle
import re
import shutil
import subprocess
import sys
from pathlib import Path

import neat
import pybullet as p
import pytest
import yaml

from neat_walking_robot.neat_setup import load_neat_config
from neat_walking_robot.training import evaluation
from neat_walking_robot.training.fitness import FitnessFunction

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAIN_PATH = REPO_ROOT / "scripts" / "train.py"
POP_SIZE = 10
SHORT_EPISODE = 1.35  # s; set directly in the YAML since 2026-12-02 (was 2 strides of the gait scale)

TRAIN_CONFIG = "train_config.yaml"
FIXED_BASE_CONFIG = "fixed_base_toes.yaml"
NEAT_CONFIG = "a1.ini"

EXPECTED_FILES = {
    "a1.ini",
    "train_config.yaml",
    "training_config.pkl",
    "training_config.json",
    "run_data.json",
    "fitness_history.csv",
    "speciation.csv",
    "species_fitness.csv",
    "most_fit_genomes.pkl",
    "winner.pkl",
}


def load_train_module():
    spec = importlib.util.spec_from_file_location("train_script", TRAIN_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_config_dirs(directory: Path) -> tuple[Path, Path]:
    """Copies of the repository configs with short episodes, plus the fixed-base variant as a file.
    Returns (train folder, neat folder); each holds only its own kind of file."""
    train_dir, neat_dir = directory / "train", directory / "neat"
    train_dir.mkdir(parents=True)
    neat_dir.mkdir()
    ini = (REPO_ROOT / "configs" / "neat" / NEAT_CONFIG).read_text()
    (neat_dir / NEAT_CONFIG).write_text(ini)
    raw = yaml.safe_load((REPO_ROOT / "configs" / "train" / TRAIN_CONFIG).read_text(encoding="utf-8"))
    raw["episode"]["episode_time"] = SHORT_EPISODE
    (train_dir / TRAIN_CONFIG).write_text(yaml.safe_dump(raw), encoding="utf-8")
    raw["robot"]["overrides"] = {"use_fixed_base": True, "start_height": 1.0}
    raw["fitness"]["function"] = "toes_path"
    (train_dir / FIXED_BASE_CONFIG).write_text(yaml.safe_dump(raw), encoding="utf-8")
    # by key, not by the current value: a.ini with another pop_size must still give 6 here
    small, replaced = re.subn(r"(?m)^pop_size\s*=.*$", "pop_size = 6", ini)
    assert replaced == 1
    (neat_dir / "small.ini").write_text(small)
    return train_dir, neat_dir


@pytest.fixture
def train(tmp_path, monkeypatch):
    """train.py loaded as a module, reading configs from tmp_path/configs and writing to
    tmp_path/results, with short episodes.

    The working directory is an empty folder, so files written relative to the
    current directory (e.g. checkpoints without a path) can be detected.
    """
    module = load_train_module()
    monkeypatch.setattr(module, "RESULTS_PATH", tmp_path / "results")
    train_dir, neat_dir = write_config_dirs(tmp_path / "configs")
    monkeypatch.setattr(module, "TRAIN_CONFIG_PATH", train_dir)
    monkeypatch.setattr(module, "NEAT_CONFIG_PATH", neat_dir)

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    yield module
    # the serial mode runs init_worker in this process: close its server
    if "client" in evaluation._worker:
        p.disconnect(evaluation._worker["client"])
    evaluation._worker.clear()


def run(train, *, name="t", seed=3, generations=2, workers=0, pop_size=POP_SIZE,
        train_config=TRAIN_CONFIG, neat_config=NEAT_CONFIG, series="s") -> Path:
    """Runs main() and returns the new run directory (looked for in RESULTS_PATH/<series>/).
    Defaults match train.py's argparse defaults (--series has none: "s" here)."""
    results = train.RESULTS_PATH / series
    before = set(results.iterdir()) if results.exists() else set()
    args = argparse.Namespace(
        name=name, seed=seed, generations=generations, workers=workers, pop_size=pop_size,
        train_config=train_config, neat_config=neat_config, series=series,
    )
    train.main(args)
    if "client" in evaluation._worker:
        p.disconnect(evaluation._worker["client"])
        evaluation._worker.clear()
    created = set(results.iterdir()) - before
    assert len(created) == 1, f"expected exactly one new run directory, got {created}"
    return created.pop()


def read_rows(path: Path) -> list[list[str]]:
    with open(path, newline="") as f:
        return [row for row in csv.reader(f) if row]


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- run directory


def test_run_directory_name_and_contents(train):
    run_dir = run(train, name="abc", seed=7, series="ser")
    assert run_dir.parent == train.RESULTS_PATH / "ser"
    assert run_dir.name.startswith("abc_7_")
    assert EXPECTED_FILES <= {f.name for f in run_dir.iterdir()}


def test_series_are_separate_directories(train):
    """Runs of two series land in two subdirectories of results/ and nothing else is created there."""
    first = run(train, name="v", seed=1, generations=1, series="one")
    second = run(train, name="v", seed=1, generations=1, series="two")
    assert first.parent.name == "one" and second.parent.name == "two"
    assert sorted(d.name for d in train.RESULTS_PATH.iterdir()) == ["one", "two"]
    assert json.loads((second / "run_data.json").read_text(encoding="utf-8"))["series"] == "two"


def test_existing_run_directory_is_never_reused(train, monkeypatch):
    """Two runs in the same second with the same name and seed must not overwrite each other."""
    import datetime as dt

    class FixedDatetime(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(train, "datetime", FixedDatetime)
    run(train, name="same", seed=1, generations=1)
    with pytest.raises(FileExistsError):
        run(train, name="same", seed=1, generations=1)


def test_training_config_points_to_the_copied_ini(train):
    """Replay must use the .ini the run was trained with, not the (changing) one in configs/."""
    run_dir = run(train, seed=5)
    config = load_pickle(run_dir / "training_config.pkl")
    assert Path(config.neat_config_path).resolve() == (run_dir / "a1.ini").resolve()
    assert (run_dir / "a1.ini").read_text() == (train.NEAT_CONFIG_PATH / "a1.ini").read_text()
    assert config.seed == 5

    saved = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    assert saved["seed"] == 5
    assert Path(saved["neat_config_path"]).resolve() == (run_dir / "a1.ini").resolve()


def test_training_yaml_is_copied_and_is_the_one_used(train):
    """The run directory keeps the YAML it was trained with; its episode length reached the config."""
    run_dir = run(train)
    assert (run_dir / TRAIN_CONFIG).read_text(encoding="utf-8") == \
        (train.TRAIN_CONFIG_PATH / TRAIN_CONFIG).read_text(encoding="utf-8")
    config = load_pickle(run_dir / "training_config.pkl")
    assert config.episode_params.episode_time == pytest.approx(SHORT_EPISODE)


def test_neat_config_argument_chooses_the_ini(train):
    """--neat_config small.ini (pop_size 6, no --pop_size): that file is copied, used and pointed at."""
    run_dir = run(train, neat_config="small.ini", pop_size=None, generations=1)
    assert (run_dir / "small.ini").exists()
    config = load_pickle(run_dir / "training_config.pkl")
    assert Path(config.neat_config_path).resolve() == (run_dir / "small.ini").resolve()
    assert [sum(int(x) for x in row) for row in read_rows(run_dir / "speciation.csv")] == [6]


def test_run_data_records_the_arguments(train):
    run_dir = run(train, name="rd", generations=2, workers=0)
    data = json.loads((run_dir / "run_data.json").read_text(encoding="utf-8"))
    assert data["name"] == "rd"
    assert data["series"] == "s"
    assert data["generations"] == 2
    assert data["num_workers"] == 0
    assert data["pop_size"] == POP_SIZE
    assert data["runtime"] > 0
    assert data["neat-python_version"]


# ---------------------------------------------------------------- statistics and genomes


def test_pop_size_overrides_the_ini(train):
    """speciation.csv: one row per generation, species sizes summing to the population size."""
    run_dir = run(train, generations=2)
    rows = read_rows(run_dir / "speciation.csv")
    assert len(rows) == 2
    for row in rows:
        assert sum(int(x) for x in row) == POP_SIZE


def test_one_statistics_row_and_one_best_genome_per_generation(train):
    run_dir = run(train, generations=3)
    assert len(read_rows(run_dir / "fitness_history.csv")) == 3
    assert len(load_pickle(run_dir / "most_fit_genomes.pkl")) == 3


def test_winner_is_the_best_genome_of_the_run(train):
    run_dir = run(train, generations=3)
    winner = load_pickle(run_dir / "winner.pkl")
    best = max(load_pickle(run_dir / "most_fit_genomes.pkl"), key=lambda g: g.fitness)
    assert isinstance(winner, neat.DefaultGenome)
    assert winner.fitness == best.fitness
    best_column = [float(row[0]) for row in read_rows(run_dir / "fitness_history.csv")]
    assert winner.fitness == pytest.approx(max(best_column), rel=0, abs=1e-12)


def test_fixed_base_file_reaches_the_saved_config(train):
    """A variant is a file: fixed trunk 1 m up and the toes-path fitness, in the pickle and in the JSON."""
    run_dir = run(train, train_config=FIXED_BASE_CONFIG)
    config = load_pickle(run_dir / "training_config.pkl")
    assert config.robot_spec.use_fixed_base is True
    assert config.robot_spec.start_height == pytest.approx(1.0)
    assert config.fitness_function == FitnessFunction.TOES_PATH

    saved = json.loads((run_dir / "training_config.json").read_text(encoding="utf-8"))
    assert saved["robot_specification"]["use_fixed_base"] is True
    assert saved["fitness_function"] == "TOES_PATH"


def test_command_line_parses(tmp_path):
    """The tests above call main() with a ready Namespace, so they never build the argparse parser.
    Running the script with --help builds it: a wrong add_argument fails here, before any training."""
    script = Path(__file__).resolve().parents[2] / "scripts" / "train.py"
    result = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert "--train_config" in result.stdout and "--neat_config" in result.stdout
    assert "--series" in result.stdout


def test_missing_series_is_refused_before_training(tmp_path):
    """Without --series argparse stops with an error (exit code 2); no results directory appears.
    A copy of the script in tmp_path/scripts/ is run (its PROJECT_ROOT is tmp_path), so a train.py
    that does not require --series cannot write into the real results/; it fails on the missing
    configs instead, quickly."""
    script = tmp_path / "scripts" / "train.py"
    script.parent.mkdir()
    shutil.copy2(TRAIN_PATH, script)
    result = subprocess.run([sys.executable, str(script), "--name", "x", "--generations", "1"],
                            capture_output=True, text=True, cwd=tmp_path, timeout=120, check=False)
    assert result.returncode == 2, result.stderr
    assert "--series" in result.stderr
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("train_config", [TRAIN_CONFIG, FIXED_BASE_CONFIG])
def test_saved_winner_reevaluates_to_its_saved_fitness(train, train_config):
    """Everything replay.py needs is in the run directory, and the result is bit-identical,
    also for the fixed-base experiment (robot spec and fitness come from the saved config)."""
    run_dir = run(train, generations=2, train_config=train_config)
    winner = load_pickle(run_dir / "winner.pkl")
    config = load_pickle(run_dir / "training_config.pkl")
    neat_config = load_neat_config(Path(config.neat_config_path))
    evaluation._worker.clear()
    evaluation.init_worker(config)
    try:
        assert evaluation.eval_genome(winner, neat_config) == winner.fitness
    finally:
        p.disconnect(evaluation._worker["client"])
        evaluation._worker.clear()


# ---------------------------------------------------------------- checkpoints


def test_checkpoints_go_to_the_run_directory(train):
    """With interval 10, an 11-generation run writes checkpoint 10, and only in the run directory."""
    run_dir = run(train, generations=11, pop_size=POP_SIZE)
    assert any(f.name.endswith("checkpoint-10") for f in run_dir.iterdir())
    assert list(Path.cwd().iterdir()) == [], "files written to the current working directory"


# ---------------------------------------------------------------- serial vs parallel


@pytest.fixture
def spawn():
    """Forces the Windows start method on every platform for the duration of one test."""
    previous = mp.get_start_method(allow_none=True)
    mp.set_start_method("spawn", force=True)
    yield
    mp.set_start_method(previous, force=True)


@pytest.mark.parametrize("serial_workers", [0, 1])
def test_serial_and_parallel_runs_are_identical(train, spawn, serial_workers):
    serial = run(train, name="serial", seed=11, workers=serial_workers)
    parallel = run(train, name="parallel", seed=11, workers=2)
    for name in ("fitness_history.csv", "speciation.csv", "species_fitness.csv"):
        assert (serial / name).read_text() == (parallel / name).read_text(), name
    assert (
        load_pickle(serial / "winner.pkl").fitness
        == load_pickle(parallel / "winner.pkl").fitness
    )
