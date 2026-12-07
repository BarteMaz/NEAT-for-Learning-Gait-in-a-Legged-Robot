"""Loading the saved data of training runs (results/<series>/<run>/) for analysis.

A run directory written by scripts/train.py holds everything needed here: the copy of the NEAT
.ini, training_config.pkl, run_data.json, fitness_history.csv (best and mean fitness of every
generation), speciation.csv (species sizes of every generation) and most_fit_genomes.pkl (the
best genome of every generation).
"""

import csv
import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path

import neat

from neat_walking_robot.neat_setup import load_neat_config
from neat_walking_robot.training.config import TrainingConfig, load_pickle

REQUIRED_FILES = (
    "run_data.json",
    "training_config.pkl",
    "fitness_history.csv",
    "speciation.csv",
    "most_fit_genomes.pkl",
)


@dataclass(frozen=True)
class RunData:
    path: Path
    name: str  # --name given to train.py: the same for all seeds of one variant
    seed: int
    training_config: TrainingConfig
    neat_config: neat.Config
    best_fitness: list[float]  # best fitness of every generation
    mean_fitness: list[float]  # mean fitness of the population in every generation
    species_count: list[int]  # number of species in every generation
    best_genomes: list  # best genome of every generation
    runtime: float  # seconds

    @property
    def generations(self) -> int:
        return len(self.best_fitness)

    @property
    def label(self) -> str:
        return f"{self.name} (seed {self.seed})"


def read_csv_rows(path: Path) -> list[list[str]]:
    """Rows of a CSV file without the empty ones (StatisticsReporter writes an empty row after
    every row on Windows, because it opens the file without newline="")."""
    with open(path, newline="", encoding="utf-8") as f:
        return [row for row in csv.reader(f) if row]


def load_run(run_dir: Path) -> RunData:
    run_dir = Path(run_dir)
    missing = [name for name in REQUIRED_FILES if not (run_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"{run_dir.name}: missing {', '.join(missing)} (unfinished run?)")

    run_data = json.loads((run_dir / "run_data.json").read_text(encoding="utf-8"))
    training_config: TrainingConfig = load_pickle(run_dir / "training_config.pkl")
    # the .ini copied into the run directory, as in load_run_config
    neat_config = load_neat_config(run_dir / Path(str(training_config.neat_config_path)).name)

    fitness_rows = read_csv_rows(run_dir / "fitness_history.csv")
    best_fitness = [float(row[0]) for row in fitness_rows]
    mean_fitness = [float(row[1]) for row in fitness_rows]
    species_count = [
        sum(1 for size in row if size.strip() and int(size) > 0)
        for row in read_csv_rows(run_dir / "speciation.csv")
    ]
    best_genomes = load_pickle(run_dir / "most_fit_genomes.pkl")

    lengths = {len(best_fitness), len(species_count), len(best_genomes)}
    if len(lengths) != 1:
        raise ValueError(
            f"{run_dir.name}: generation counts differ (fitness {len(best_fitness)}, "
            f"species {len(species_count)}, genomes {len(best_genomes)})"
        )

    return RunData(
        path=run_dir,
        name=run_data["name"],
        seed=training_config.seed,
        training_config=training_config,
        neat_config=neat_config,
        best_fitness=best_fitness,
        mean_fitness=mean_fitness,
        species_count=species_count,
        best_genomes=best_genomes,
        runtime=float(run_data["runtime"]),
    )


def find_runs(series_dirs: list[Path], patterns: list[str]) -> list[Path]:
    """Run directories in the series directories (results/<series>/) whose names match any of the
    glob patterns, sorted by name.

    A pattern that matches nothing in all the series together is an error, and so is a series
    directory that does not exist: a typo must not silently drop a variant from a plot.
    Runs of different series trained with the same --name end up in one group (group_runs).
    """
    directories = []
    for series_dir in series_dirs:
        series_dir = Path(series_dir)
        if not series_dir.is_dir():
            raise FileNotFoundError(f"no series directory {series_dir}")
        directories.extend(d for d in series_dir.iterdir() if d.is_dir())
    found = []
    for pattern in patterns:
        matched = [d for d in directories if fnmatch.fnmatch(d.name, pattern)]
        if not matched:
            searched = ", ".join(str(d) for d in series_dirs)
            raise FileNotFoundError(f"no run directory in {searched} matches {pattern!r}")
        found.extend(d for d in matched if d not in found)
    return sorted(found, key=lambda d: d.name)


def group_runs(runs: list[RunData]) -> dict[str, list[RunData]]:
    """Runs grouped by name (one group = one variant), groups and seeds in sorted order."""
    groups: dict[str, list[RunData]] = {}
    for run in sorted(runs, key=lambda r: (r.name, r.seed)):
        groups.setdefault(run.name, []).append(run)
    return groups


def last_improvement(best_fitness: list[float]) -> int:
    """Generation of the last increase of the best fitness (0 if it never increased)."""
    last = 0
    for generation in range(1, len(best_fitness)):
        if best_fitness[generation] > best_fitness[generation - 1]:
            last = generation
    return last
