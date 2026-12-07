"""Tests for loading runs, replaying the best genomes and the figures (analysis/runs.py,
analysis/replay.py, analysis/plots.py, scripts/plot_runs.py).

Contract (agreed 2026-12-03):
- load_run reads a run directory written by train.py: name from run_data.json, seed from the
  TrainingConfig, best and mean fitness per generation from fitness_history.csv (empty rows,
  as written on Windows, are skipped), species count per generation from speciation.csv, the best
  genome of every generation; a missing file fails and names it; differing generation counts fail,
- find_runs matches glob patterns on directory names; a pattern matching nothing fails,
  (2026-12-05) runs live in series directories results/<series>/<run>/: find_runs searches the
  given series directories together and fails on a series directory that does not exist,
- group_runs groups by run name, seeds in order,
- replay_best_genomes re-simulates every best genome (each key once); on the same machine the
  replayed fitness equals the saved one exactly; the records are cached in best_metrics.csv and
  the cache is reused only if it lists the same genome keys,
- the figures: one fitness panel per variant, shared panels for structure and replay; at most
  8 variants; save_figure writes PDF and PNG; summary has one row per run; the shared-axis fitness
  figure (2026-12-04) only for variants with the same fitness function, else ValueError,
- scripts/plot_runs.py takes the runs from --series (one or more) and writes the files into figures/<out>/.
A real run is made once per module with train.py (6 genomes, 3 generations, 0.5 s episodes).
"""

import argparse
import importlib.util
import shutil
from pathlib import Path

import pybullet as p
import pytest
import yaml

from neat_walking_robot.analysis import plots, replay
from neat_walking_robot.analysis.runs import (
    find_runs,
    group_runs,
    last_improvement,
    load_run,
    read_csv_rows,
)
from neat_walking_robot.training import evaluation
from neat_walking_robot.training.fitness import FitnessFunction

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATIONS = 3
SERIES = "s1"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def results(tmp_path_factory) -> Path:
    """results/ with two real runs in series SERIES: variant "a" (fitness distance_x_survival) seeds 1 and 2."""
    root = tmp_path_factory.mktemp("project")
    neat_dir, train_dir = root / "configs" / "neat", root / "configs" / "train"
    neat_dir.mkdir(parents=True)
    train_dir.mkdir()
    ini = (REPO_ROOT / "configs" / "neat" / "a1_02.ini").read_text()
    ini = "\n".join("pop_size = 6" if line.startswith("pop_size") else line for line in ini.splitlines())
    (neat_dir / "small.ini").write_text(ini)
    raw = yaml.safe_load((REPO_ROOT / "configs" / "train" / "tconfig_F1.yaml").read_text(encoding="utf-8"))
    raw["episode"]["episode_time"] = 0.5
    (train_dir / "short.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")

    train = _load_script("train")
    train.RESULTS_PATH = root / "results"
    train.TRAIN_CONFIG_PATH = train_dir
    train.NEAT_CONFIG_PATH = neat_dir
    for seed in (1, 2):
        args = argparse.Namespace(name="a", seed=seed, generations=GENERATIONS, workers=0, pop_size=None,
                                  train_config="short.yaml", neat_config="small.ini", series=SERIES)
        train.main(args)
        if "client" in evaluation._worker:
            p.disconnect(evaluation._worker["client"])
        evaluation._worker.clear()
    return root / "results"


@pytest.fixture(scope="module")
def runs(results):
    return [load_run(d) for d in find_runs([results / SERIES], ["a_*"])]


# --- runs -----------------------------------------------------------------------------

def test_read_csv_rows_skips_empty_rows(tmp_path):
    path = tmp_path / "f.csv"
    path.write_bytes(b"1.5,0.5\r\n\r\n2.0,0.7\r\n\r\n")
    assert read_csv_rows(path) == [["1.5", "0.5"], ["2.0", "0.7"]]


def test_load_run_reads_every_generation(runs):
    run = runs[0]
    assert (run.name, run.seed, run.generations) == ("a", 1, GENERATIONS)
    assert run.training_config.fitness_function == FitnessFunction.F1
    assert run.best_fitness == [g.fitness for g in run.best_genomes]
    assert len(run.mean_fitness) == len(run.species_count) == GENERATIONS
    assert all(count >= 1 for count in run.species_count)
    assert run.neat_config.pop_size == 6
    assert run.runtime > 0


def test_load_run_names_a_missing_file(results, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "run_data.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="most_fit_genomes.pkl"):
        load_run(broken)


def _copy_run(run, tmp_path) -> Path:
    copy = tmp_path / run.path.name
    shutil.copytree(run.path, copy)
    return copy


def test_species_count_ignores_empty_species_columns(runs, tmp_path):
    """speciation.csv keeps a column for every species ever created; extinct ones hold 0."""
    copy = _copy_run(runs[0], tmp_path)
    (copy / "speciation.csv").write_text("6,0,0\n\n4,2,0\n\n0,3,3\n")
    assert load_run(copy).species_count == [1, 2, 2]


def test_differing_generation_counts_fail(runs, tmp_path):
    copy = _copy_run(runs[0], tmp_path)
    rows = (copy / "fitness_history.csv").read_text().strip().splitlines()
    (copy / "fitness_history.csv").write_text("\n".join(rows[:-1]) + "\n")
    with pytest.raises(ValueError, match="generation counts"):
        load_run(copy)


def test_find_runs_by_pattern_and_fails_on_a_typo(results):
    found = find_runs([results / SERIES], ["a_1_*", "a_*"])
    assert [d.name.split("_")[1] for d in found] == ["1", "2"]  # no duplicates, sorted
    with pytest.raises(FileNotFoundError, match="b_"):
        find_runs([results / SERIES], ["a_*", "b_*"])


def _series(root: Path, layout: dict[str, list[str]]) -> list[Path]:
    """Empty run directories under root/<series>/ (find_runs looks only at names)."""
    for series, names in layout.items():
        for name in names:
            (root / series / name).mkdir(parents=True)
    return [root / series for series in layout]


def test_find_runs_searches_the_given_series_together(tmp_path):
    first, second = _series(tmp_path, {"x": ["F1_1_d", "U_1_d", "U_2_d"], "y": ["F1_2_d", "U_3_d"]})
    _series(tmp_path, {"z": ["U_9_d"]})  # a series not asked for is not searched
    assert [d.name for d in find_runs([first, second], ["U_*"])] == ["U_1_d", "U_2_d", "U_3_d"]
    found = find_runs([first, second], ["F1_*"])
    assert [(d.parent.name, d.name) for d in found] == [("x", "F1_1_d"), ("y", "F1_2_d")]
    # a pattern needs a match in one of the series only
    assert len(find_runs([first, second], ["U_*", "F1_2_*"])) == 4
    # files next to the runs (e.g. baseline_data.json) are not runs
    (first / "notes.json").write_text("{}")
    assert len(find_runs([first], ["*"])) == 3


def test_find_runs_fails_on_a_missing_series(tmp_path):
    (existing,) = _series(tmp_path, {"x": ["U_1_d"]})
    with pytest.raises(FileNotFoundError, match="typo_series"):
        find_runs([existing, tmp_path / "typo_series"], ["U_*"])
    with pytest.raises(FileNotFoundError, match="G_"):
        find_runs([existing], ["G_*"])


def test_group_runs_by_name(runs):
    groups = group_runs(list(reversed(runs)))
    assert list(groups) == ["a"]
    assert [r.seed for r in groups["a"]] == [1, 2]


@pytest.mark.parametrize("history, expected", [
    ([1.0, 1.0, 1.0], 0),
    ([1.0, 2.0, 2.0], 1),
    ([1.0, 2.0, 2.0, 3.0, 3.0], 3),
    ([0.5], 0),
])
def test_last_improvement(history, expected):
    assert last_improvement(history) == expected


# --- replay ---------------------------------------------------------------------------

def test_replay_reproduces_the_saved_fitness_and_caches(runs, monkeypatch):
    run = runs[0]
    (run.path / replay.CACHE_FILE).unlink(missing_ok=True)
    records = replay.replay_best_genomes(run)
    assert [r.generation for r in records] == list(range(GENERATIONS))
    assert [r.genome_key for r in records] == [g.key for g in run.best_genomes]
    assert replay.fitness_mismatches(records) == 0
    assert all(r.duration > 0 and r.max_distance >= 0 for r in records)
    assert (run.path / replay.CACHE_FILE).exists()

    def must_not_simulate(*args, **kwargs):
        raise AssertionError("the cache should have been used")

    monkeypatch.setattr(replay, "simulate_genomes", must_not_simulate)
    assert replay.replay_best_genomes(run) == records


def test_cache_with_other_genome_keys_is_not_used(runs, monkeypatch):
    run = runs[1]
    cache = run.path / replay.CACHE_FILE
    replay.replay_best_genomes(run, use_cache=False)
    cache.write_text(cache.read_text().replace(f",{run.best_genomes[0].key},", ",-999,", 1))
    calls = []
    real = replay.simulate_genomes
    monkeypatch.setattr(replay, "simulate_genomes", lambda *a: calls.append(1) or real(*a))
    replay.replay_best_genomes(run)
    assert calls == [1]


def test_each_genome_key_is_simulated_once(runs, monkeypatch):
    run = runs[0]
    keys = []
    real_run_episode = replay.run_episode

    def counting(*args, **kwargs):
        keys.append(1)
        return real_run_episode(*args, **kwargs)

    monkeypatch.setattr(replay, "run_episode", counting)
    replay.simulate_genomes(run, run.best_genomes + run.best_genomes)
    assert len(keys) == len({g.key for g in run.best_genomes})


def test_replay_on_another_machine_is_reported(runs, monkeypatch, tmp_path):
    """A replay that gives another fitness keeps the saved one and is counted as a mismatch."""
    run = load_run(_copy_run(runs[0], tmp_path))
    real = replay.simulate_genomes

    def shifted(run_, genomes):
        return {key: (metrics, fitness + 1.0) for key, (metrics, fitness) in real(run_, genomes).items()}

    monkeypatch.setattr(replay, "simulate_genomes", shifted)
    records = replay.replay_best_genomes(run, use_cache=False)
    assert [r.saved_fitness for r in records] == run.best_fitness
    assert replay.fitness_mismatches(records) == GENERATIONS


def test_fitness_mismatches_counts_differences():
    def record(saved, replayed):
        return replay.ReplayRecord(0, 1, saved, replayed, 0.0, 1.0, 0.0, "TIME_LIMIT", 0.5, 0)
    assert replay.fitness_mismatches([record(1.0, 1.0), record(1.0, 1.1), record(0.0, 0.0)]) == 1


# --- figures and summary --------------------------------------------------------------

def test_fitness_figure_has_one_panel_per_variant(runs):
    renamed = [r.__class__(**{**r.__dict__, "name": "b"}) for r in runs]
    fig = plots.plot_best_fitness(group_runs(runs + renamed[:1]))
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 2


def test_structure_and_replay_figures_have_their_panels(runs):
    groups = group_runs(runs)
    structure = plots.plot_structure(groups)
    assert len([ax for ax in structure.axes if ax.get_visible()]) == len(plots.STRUCTURE_PANELS)
    replays = {r.path: replay.replay_best_genomes(r) for r in runs}
    replayed = plots.plot_replay(groups, replays)
    assert len([ax for ax in replayed.axes if ax.get_visible()]) == len(plots.REPLAY_PANELS)


def test_shared_fitness_figure_draws_one_median_per_variant(runs):
    renamed = [r.__class__(**{**r.__dict__, "name": "b"}) for r in runs]
    fig = plots.plot_best_fitness_shared(group_runs(runs + renamed))
    best_panel = fig.axes[0]
    assert len(best_panel.get_lines()) == 2  # one median per variant, no seed lines
    assert best_panel.get_shared_y_axes().joined(fig.axes[0], fig.axes[1])


def test_shared_fitness_figure_refuses_different_fitness_functions(runs):
    other = runs[0].training_config.__class__(**{**runs[0].training_config.__dict__,
                                                 "fitness_function": FitnessFunction.DISTANCE})
    renamed = runs[0].__class__(**{**runs[0].__dict__, "name": "b", "training_config": other})
    with pytest.raises(ValueError, match="fitness"):
        plots.plot_best_fitness_shared(group_runs([runs[0], renamed]))


def test_more_variants_than_colors_fail(runs):
    groups = {str(i): runs for i in range(len(plots.COLORS) + 1)}
    with pytest.raises(ValueError):
        plots.plot_structure(groups)


def test_save_figure_writes_pdf_and_png(runs, tmp_path):
    paths = plots.save_figure(plots.plot_best_fitness(group_runs(runs)), tmp_path / "fig")
    assert [p.suffix for p in paths] == [".pdf", ".png"]
    assert all(p.stat().st_size > 1000 for p in paths)


def test_summary_has_one_row_per_run(runs, tmp_path):
    replays = {r.path: replay.replay_best_genomes(r) for r in runs}
    rows = plots.summary_rows(runs, replays)
    assert [(row["name"], row["seed"]) for row in rows] == [("a", 1), ("a", 2)]
    assert rows[0]["best_fitness"] == runs[0].best_fitness[-1]
    assert rows[0]["fitness_mismatches"] == 0
    path = tmp_path / "summary.csv"
    plots.write_summary(rows, path)
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 3


def test_plot_runs_script_writes_into_figures(results, monkeypatch, tmp_path):
    script = _load_script("plot_runs")
    monkeypatch.setattr(script, "RESULTS_PATH", results)
    monkeypatch.setattr(script, "FIGURES_PATH", tmp_path / "figures")
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    with pytest.raises(FileNotFoundError, match="other_series"):
        script.main(argparse.Namespace(series=["other_series"], runs=["a_*"], out="x", replay=False, no_cache=False,
                                       workers=1))
    script.main(argparse.Namespace(series=[SERIES], runs=["a_*"], out="cmp", replay=True, no_cache=False, workers=1))
    names = {f.name for f in (tmp_path / "figures" / "cmp").iterdir()}
    assert names == {"best_fitness.pdf", "best_fitness.png", "best_fitness_shared.pdf", "best_fitness_shared.png",
                     "best_structure.pdf", "best_structure.png", "best_replay.pdf", "best_replay.png",
                     "summary.csv"}
