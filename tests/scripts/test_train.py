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
- (2026-12-08) --restore <path relative to RESULTS_PATH> starts a NEW run (own directory, own YAML,
  own .ini, own seed, all statistics) from the population of a checkpoint of another run; run_data.json
  records the path ("restored_from", None for a run from scratch). A missing checkpoint fails before
  the run directory is created. restore_population(checkpoint, neat_config, seed): generation 0; the
  genomes and species (members, representatives) of the checkpoint; the new NEAT config, also for
  the species (compatibility_threshold); species forget their fitness history (fitness_history empty,
  created and last_improved 0, fitness None), because it was measured with the old fitness
  function; innovation numbers and node keys continue after those of the checkpoint; the random state
  comes from --seed, not from the checkpoint (same seed = same run); a .ini with other num_inputs,
  num_outputs or feed_forward is refused (ValueError). --pop_size acts from the second generation
  on: the first one is the population of the checkpoint.

The script is not a package module, so it is loaded from its file path. RESULTS_PATH,
TRAIN_CONFIG_PATH and NEAT_CONFIG_PATH are replaced in the loaded module: results go to a temporary
directory, and the configs come from temporary train/ and neat/ folders with copies of
configs/train/train_config.yaml (only episode_time lowered to 1.35 s) and configs/neat/a1.ini, so the
tests stay fast.
"""

import argparse
import csv
import gzip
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
        train_config=TRAIN_CONFIG, neat_config=NEAT_CONFIG, series="s", restore=None) -> Path:
    """Runs main() and returns the new run directory (looked for in RESULTS_PATH/<series>/).
    Defaults match train.py's argparse defaults (--series has none: "s" here)."""
    results = train.RESULTS_PATH / series
    before = set(results.iterdir()) if results.exists() else set()
    args = argparse.Namespace(
        name=name, seed=seed, generations=generations, workers=workers, pop_size=pop_size,
        train_config=train_config, neat_config=neat_config, series=series, restore=restore,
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
    assert data["restored_from"] is None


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
    assert "--restore" in result.stdout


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


# ---------------------------------------------------------------- restore (2026-12-08)

CHECKPOINT_GENERATIONS = 6
OLD_FITNESS = 100.0  # far above anything the episodes give: a kept history would mark every species stagnant


def _fake_fitness(genomes, config):
    """Deterministic and cheap: no simulation is needed to make a checkpoint."""
    for _, genome in genomes:
        genome.fitness = OLD_FITNESS + sum(c.weight for c in genome.connections.values()) % 1.0


def make_checkpoint(directory: Path, ini: Path, seed: int = 0) -> Path:
    """A run of CHECKPOINT_GENERATIONS generations with a fake fitness, checkpointed every generation."""
    directory.mkdir(parents=True, exist_ok=True)
    config = load_neat_config(ini)
    population = neat.Population(config, seed=seed)
    population.add_reporter(neat.Checkpointer(1, filename_prefix=f"{directory!s}/neat-checkpoint-"))
    population.run(_fake_fitness, CHECKPOINT_GENERATIONS)
    return directory / f"neat-checkpoint-{CHECKPOINT_GENERATIONS}"


def read_checkpoint(path: Path):
    with gzip.open(path) as f:
        return pickle.load(f)


@pytest.fixture
def checkpoint(train):
    """Checkpoint of a 6-member population (small.ini) inside RESULTS_PATH; returns (relative, absolute)."""
    path = make_checkpoint(train.RESULTS_PATH / "old" / "run_1", train.NEAT_CONFIG_PATH / "small.ini")
    return str(path.relative_to(train.RESULTS_PATH)).replace("\\", "/"), path


def restored(train, path: Path, seed: int = 5, ini: str = NEAT_CONFIG, edit=None):
    config = load_neat_config(train.NEAT_CONFIG_PATH / ini)
    if edit is not None:
        edit(config)
    return train.restore_population(path, config, seed), config


def test_restore_is_a_new_run_starting_from_the_checkpoint_population(train, checkpoint):
    relative, path = checkpoint
    saved_keys = set(read_checkpoint(path)[2])
    run_dir = run(train, generations=2, restore=relative, series="new")
    assert run_dir.parent.name == "new"
    assert EXPECTED_FILES <= {f.name for f in run_dir.iterdir()}
    data = json.loads((run_dir / "run_data.json").read_text(encoding="utf-8"))
    assert data["restored_from"] == relative
    best = load_pickle(run_dir / "most_fit_genomes.pkl")
    assert best[0].key in saved_keys          # generation 0 = the genomes of the checkpoint
    rows = read_rows(run_dir / "speciation.csv")
    assert sum(int(x) for x in rows[0]) == 6  # the checkpoint population (small.ini)...
    assert sum(int(x) for x in rows[1]) == POP_SIZE  # ...then --pop_size of the new run


def test_restored_run_scores_with_its_own_fitness(train, checkpoint):
    """The genomes come with the fake fitness (>= 100) of the old run: the new run re-evaluates them."""
    relative, _ = checkpoint
    run_dir = run(train, generations=1, restore=relative)
    assert load_pickle(run_dir / "winner.pkl").fitness < OLD_FITNESS


def test_missing_checkpoint_fails_before_the_run_directory_is_made(train):
    with pytest.raises(FileNotFoundError):
        run(train, restore="old/none/neat-checkpoint-10")
    assert not (train.RESULTS_PATH / "s").exists()


def test_restored_population_starts_at_generation_zero_with_the_saved_genomes(train, checkpoint):
    _, path = checkpoint
    generation, _, genomes, species_set, _ = read_checkpoint(path)
    assert generation == CHECKPOINT_GENERATIONS
    population, _ = restored(train, path)
    assert population.generation == 0
    assert set(population.population) == set(genomes)
    assert set(population.species.species) == set(species_set.species)


def test_species_forget_the_fitness_history_of_the_old_run(train, checkpoint):
    _, path = checkpoint
    assert any(s.fitness_history for s in read_checkpoint(path)[3].species.values())
    population, _ = restored(train, path)
    for species in population.species.species.values():
        assert species.fitness_history == []
        assert (species.created, species.last_improved) == (0, 0)
        assert species.fitness is None and species.adjusted_fitness is None
        assert species.members                  # members and representative are kept
        assert species.representative is not None


def test_species_use_the_new_neat_config(train, checkpoint):
    _, path = checkpoint
    population, _ = restored(train, path, edit=lambda c: setattr(c.species_set_config, "compatibility_threshold", 9.5))
    assert population.species.species_set_config.compatibility_threshold == 9.5


def test_node_keys_and_innovations_continue_after_the_checkpoint(train, checkpoint):
    _, path = checkpoint
    _, saved_config, genomes, _, _ = read_checkpoint(path)
    population, config = restored(train, path)
    assert config.genome_config.get_new_node_key({}) > max(max(g.nodes) for g in genomes.values())
    saved_counter = saved_config.genome_config.innovation_tracker.global_counter
    assert saved_counter > 0
    assert population.reproduction.innovation_tracker.global_counter == saved_counter
    assert config.genome_config.innovation_tracker is population.reproduction.innovation_tracker


def _evolve(train, path, seed):
    population, _ = restored(train, path, seed=seed)
    population.run(_fake_fitness, 2)
    return sorted((k, round(sum(c.weight for c in g.connections.values()), 12)) for k, g in population.population.items())


def test_the_seed_of_the_new_run_decides_its_randomness(train, checkpoint):
    """Same seed: the same continuation; another seed: another one (the random state of the
    checkpoint is not used)."""
    _, path = checkpoint
    assert _evolve(train, path, 5) == _evolve(train, path, 5)
    assert _evolve(train, path, 5) != _evolve(train, path, 6)


@pytest.mark.parametrize("key, value", [("num_inputs", 34), ("num_outputs", 13), ("feed_forward", False)])
def test_a_neat_config_that_does_not_fit_the_genomes_is_refused(train, checkpoint, key, value):
    _, path = checkpoint
    with pytest.raises(ValueError, match=key):
        restored(train, path, edit=lambda c: setattr(c.genome_config, key, value))
