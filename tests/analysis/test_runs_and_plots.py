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
- (2026-12-07) every record also has the mean trunk height above the ground and the share of
  steps with a body contact (both over the steps run) and the height score H of
  distance_x_height (height_score: the same formula and the run's own height thresholds, so
  D * H equals that fitness); a cache of an older format (other columns) is recomputed; the
  replay figure has three panels in one row (distance, duration, mean height),
- the figures: one fitness panel per variant, shared panels for structure and replay; at most
  8 variants; save_figure writes PDF and PNG; summary has one row per run; the shared-axis fitness
  figure (2026-12-04) only for variants with the same fitness function, else ValueError,
- scripts/plot_runs.py takes the runs from --series (one or more) and writes the files into figures/<out>/.
- (2026-12-10) EpisodeMetrics keeps the path of every toe separately (toes_path_lengths); the record's
  toes_path_length is their total, and the path of every toe has its own column. (2026-12-11) The
  record also keeps goals_reached, the mean goal progress over the steps run and every toe's touchdowns
  and duty factor; the summary adds the goals and the mean goal progress of the last best genome. The best genomes are re-simulated with the run's seed as the goal
  seed, as in training.
A real run is made once per module with train.py (6 genomes, 3 generations, 0.5 s episodes).
"""

import argparse
import dataclasses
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
from neat_walking_robot.training.episode import EndReason, EpisodeMetrics
from neat_walking_robot.training.fitness import (
    FitnessFunction,
    FitnessParams,
    distance_x_height,
)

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
    """results/ with two real runs in series SERIES: variant "a" (fitness distance_x_height) seeds 1 and 2."""
    root = tmp_path_factory.mktemp("project")
    neat_dir, train_dir = root / "configs" / "neat", root / "configs" / "train"
    neat_dir.mkdir(parents=True)
    train_dir.mkdir()
    ini = (REPO_ROOT / "configs" / "neat" / "a1_02.ini").read_text()
    ini = "\n".join("pop_size = 6" if line.startswith("pop_size") else line for line in ini.splitlines())
    (neat_dir / "small.ini").write_text(ini)
    # the settings of the removed tconfig_height.yaml: tconfig_velocity.yaml with the fitness distance_x_height
    raw = yaml.safe_load((REPO_ROOT / "configs" / "train" / "tconfig_velocity.yaml").read_text(encoding="utf-8"))
    raw["fitness"]["function"] = "distance_x_height"
    raw["episode"]["episode_time"] = 0.5
    (train_dir / "short.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")

    train = _load_script("train")
    train.RESULTS_PATH = root / "results"
    train.TRAIN_CONFIG_PATH = train_dir
    train.NEAT_CONFIG_PATH = neat_dir
    for seed in (1, 2):
        args = argparse.Namespace(name="a", seed=seed, generations=GENERATIONS, workers=0, pop_size=None,
                                  train_config="short.yaml", neat_config="small.ini", series=SERIES,
                                  restore=None)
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
    assert run.training_config.fitness_function == FitnessFunction.DH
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


# --- posture: height, body contact, H (2026-12-07) -------------------------------------

def _metrics(heights, contacts, number_of_steps, distance=2.0):
    toes = ("FR_toe", "FL_toe", "RR_toe", "RL_toe")
    return EpisodeMetrics(max_distance=distance, toes_path_lengths=dict.fromkeys(toes, 0.0),
                          duty_factor=dict.fromkeys(toes, 0.5),
                          touchdowns=dict.fromkeys(toes, 0), end_reason=EndReason.TIME_LIMIT, episode_length=1.0,
                          duration=1.0, number_of_steps=number_of_steps,
                          body_contact_detection_list=list(contacts), body_height_list=list(heights),
                          forward_velocity_list=[0.0] * len(heights), radial_velocity_list=[0.0] * len(heights),
                          goal_progress_list=[0.0] * len(heights), goals_reached=0, goals=[])


HEIGHTS = [0.05, 0.13, 0.19, 0.25, 0.40]


@pytest.mark.parametrize("contacts, steps, expected", [
    ([False] * 5, 5, (0 + 0 + 0.5 + 1 + 1) / 5),       # ramp 0.13-0.25, clipped at both ends
    ([False, False, False, False, True], 5, 1.5 / 5),  # a step with a body contact counts 0
    ([False] * 5, 10, 2.5 / 10),                       # early end: the missing steps count 0
])
def test_height_score_values(contacts, steps, expected):
    params = FitnessParams(height_low=0.13, height_high=0.25)
    assert replay.height_score(_metrics(HEIGHTS, contacts, steps), params) == pytest.approx(expected)


def test_height_score_uses_the_given_thresholds():
    params = FitnessParams(height_low=0.05, height_high=0.15)
    expected = (0 + 0.8 + 1 + 1 + 1) / 5
    assert replay.height_score(_metrics(HEIGHTS, [False] * 5, 5), params) == pytest.approx(expected)


@pytest.mark.parametrize("low, high", [(0.13, 0.25), (0.10, 0.25), (0.05, 0.40)])
@pytest.mark.parametrize("contacts", [[False] * 5, [True, False, True, False, False], [True] * 5])
def test_distance_times_height_score_is_the_distance_x_height_fitness(low, high, contacts):
    """The replay's H must be the H of the fitness, not a look-alike."""
    params = FitnessParams(height_low=low, height_high=high)
    m = _metrics(HEIGHTS, contacts, 7, distance=3.5)
    assert 3.5 * replay.height_score(m, params) == pytest.approx(distance_x_height(m, params))


def test_record_averages_height_and_contact_over_the_steps_run():
    """Early end after 4 of 10 steps: mean height and contact share over the 4 steps, H over all 10."""
    params = FitnessParams(height_low=0.13, height_high=0.25)
    m = _metrics([0.10, 0.20, 0.25, 0.30], [True, False, False, False], 10)
    genome = type("G", (), {"key": 7, "fitness": 1.0})()
    r = replay._record(3, genome, m, 1.0, params)
    assert r.mean_height == pytest.approx(0.2125)
    assert r.body_contact_share == pytest.approx(0.25)
    assert r.height_score == pytest.approx((0 + 7 / 12 + 1 + 1) / 10)


def test_replay_uses_the_height_thresholds_of_the_run(runs, tmp_path):
    """Thresholds 0.0-0.01 m: every step without a body contact scores 1, so H = (steps without a
    contact) / number_of_steps; with the default thresholds (0.13-0.25) H would differ."""
    run = load_run(_copy_run(runs[0], tmp_path))
    params = FitnessParams(height_low=0.0, height_high=0.01)
    run = dataclasses.replace(run, training_config=dataclasses.replace(run.training_config, fitness_params=params))
    results = replay.simulate_genomes(run, run.best_genomes[-1:])
    metrics, _ = results[run.best_genomes[-1].key]
    expected = sum(not c for c in metrics.body_contact_detection_list) / metrics.number_of_steps
    records = replay.replay_best_genomes(run, use_cache=False)
    assert records[-1].height_score == pytest.approx(expected)
    assert expected != pytest.approx(replay.height_score(metrics, FitnessParams()))


def test_replay_records_the_posture(runs):
    records = replay.replay_best_genomes(runs[0], use_cache=False)
    for r in records:
        assert 0.05 < r.mean_height < 0.5  # between lying (0.06 m) and above the rest pose (0.31 m)
        assert 0.0 <= r.body_contact_share <= 1.0
        assert 0.0 <= r.height_score <= 1.0
    cached = replay.replay_best_genomes(runs[0])
    assert cached == records  # the new fields survive the cache


def test_cache_of_an_older_format_is_recomputed(runs, monkeypatch):
    run = runs[0]
    replay.replay_best_genomes(run, use_cache=False)
    cache = run.path / replay.CACHE_FILE
    lines = cache.read_text().splitlines()
    n_old = len(replay.RECORD_FIELDS) - 3  # the format before 2026-12-07
    cache.write_text("\n".join(",".join(line.split(",")[:n_old]) for line in lines) + "\n")
    calls = []
    real = replay.simulate_genomes
    monkeypatch.setattr(replay, "simulate_genomes", lambda *a: calls.append(1) or real(*a))
    records = replay.replay_best_genomes(run)
    assert calls == [1]
    assert all(r.mean_height > 0 for r in records)


def test_fitness_mismatches_counts_differences():
    def record(saved, replayed):
        return replay.ReplayRecord(generation=0, genome_key=1, saved_fitness=saved, replayed_fitness=replayed,
                                   max_distance=0.0, duration=1.0, toes_path_length=0.0, fr_toe_path=0.0,
                                   fl_toe_path=0.0, rr_toe_path=0.0, rl_toe_path=0.0, end_reason="TIME_LIMIT",
                                   mean_duty_factor=0.5, touchdowns=0, mean_height=0.3, body_contact_share=0.0,
                                   height_score=1.0, goals_reached=0, mean_goal_progress=0.0, fr_touchdowns=0,
                                   fl_touchdowns=0, rr_touchdowns=0, rl_touchdowns=0, fr_duty_factor=0.5,
                                   fl_duty_factor=0.5, rr_duty_factor=0.5, rl_duty_factor=0.5)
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
    assert len([ax for ax in replayed.axes if ax.get_visible()]) == len(plots.REPLAY_PANELS) == 3
    assert len(replayed.axes) == 3  # one row, no hidden fourth panel
    assert "mean_height" in plots.REPLAY_PANELS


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
    # posture columns come from the LAST generation: make the earlier records differ on purpose
    records = replays[runs[0].path]
    marked = [dataclasses.replace(r, mean_height=-1.0, body_contact_share=-1.0, height_score=-1.0)
              for r in records[:-1]] + [records[-1]]
    row = plots.summary_rows(runs[:1], {runs[0].path: marked})[0]
    last = records[-1]
    assert (row["best_mean_height"], row["best_body_contact_share"], row["best_height_score"]) == \
        (last.mean_height, last.body_contact_share, last.height_score)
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


def test_record_keeps_the_toes_and_the_goals():
    metrics = dataclasses.replace(_metrics(HEIGHTS, [False] * 5, 5),
                                  toes_path_lengths={"FR_toe": 1.0, "FL_toe": 2.0, "RR_toe": 3.5, "RL_toe": 4.0},
                                  touchdowns={"FR_toe": 3, "FL_toe": 4, "RR_toe": 5, "RL_toe": 6},
                                  duty_factor={"FR_toe": 0.1, "FL_toe": 0.2, "RR_toe": 0.3, "RL_toe": 0.4},
                                  goal_progress_list=[0.1, 0.2, 0.3, 0.4, 0.5], goals_reached=2)
    genome = argparse.Namespace(key=7, fitness=1.0)
    record = replay._record(0, genome, metrics, 1.0, FitnessParams())
    assert record.toes_path_length == pytest.approx(10.5)
    assert (record.fr_toe_path, record.fl_toe_path, record.rr_toe_path, record.rl_toe_path) == (1.0, 2.0, 3.5, 4.0)
    assert (record.fr_touchdowns, record.fl_touchdowns, record.rr_touchdowns, record.rl_touchdowns) == (3, 4, 5, 6)
    assert (record.fr_duty_factor, record.fl_duty_factor, record.rr_duty_factor, record.rl_duty_factor) == \
        (0.1, 0.2, 0.3, 0.4)
    assert (record.goals_reached, record.mean_goal_progress) == (2, pytest.approx(0.3))


def test_replay_uses_the_run_seed_as_the_goal_seed(runs, monkeypatch):
    run = runs[0]
    seen = []
    real_run_episode = replay.run_episode

    def spy(*args, goal_seed=0, **kwargs):
        seen.append(goal_seed)
        return real_run_episode(*args, goal_seed=goal_seed, **kwargs)

    monkeypatch.setattr(replay, "run_episode", spy)
    replay.simulate_genomes(run, run.best_genomes[-1:])
    assert seen == [run.training_config.seed]
    assert run.training_config.seed != 0  # the default would hide a missing argument
