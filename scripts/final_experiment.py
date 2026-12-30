"""Tables and figures of the final series (2026-12-27, supervisor's recommendations 1-7).

For every run of a series (one winner per seed):
    saturation.csv  share of saturated outputs (|output| > 0.9) and of joints at their limits, generation 0 (the whole
                    population, rebuilt from the seed) and the best genome of the last generation
    comparison.csv  best genome: trunk height, time to the end, distance, steps of every leg, goals; once with the end
                    rules of its own training (rules = own) and once with the strict ones, the same for all (strict)
    vibration.csv   best genome: commands turning back in consecutive actions, spectrum above 10 Hz, and the same
                    episode with the commands behind a 5 Hz low-pass filter
    reference.csv   saturation of new networks for other activations and initial weights: where a high one comes from
    saturation.pdf/.png, comparison.pdf/.png

Runs trained with --restore are refused: their generation 0 cannot be rebuilt from the seed.

Example (from the repository root):
    uv run python scripts/final_experiment.py --series final_2026-12-27 --workers 12
"""

import argparse
import csv
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from neat_walking_robot.analysis import find_runs, load_run, save_figure
from neat_walking_robot.analysis.control_quality import (
    CUTOFF,
    SATURATED,
    at_limit_share,
    first_generation,
    high_frequency_share,
    reversal_share,
    saturated_share,
    strict,
    trace_genomes,
)
from neat_walking_robot.analysis.plots import (
    COLORS,
    SEED_WIDTH,
    TEXT,
    TEXT_SECONDARY,
    _style,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BINS = np.linspace(-1.0, 1.0, 41)
TOES = ("FR", "FL", "RR", "RL")
# order and Polish labels of the variants in the figures; other names keep their own
LABELS = {
    "F_before": "przed\nzmianami",
    "F_before_strict": "przed, ostry\nwar. upadku",
    "F_pos": "po zmianach\n(12 wyjść)",
    "F_pos_noclock": "po zmianach\nbez zegara",
    "F_leg": "po zmianach\n(moduł nogi)",
}


def episode_row(run, rules: str, metrics) -> dict:
    heights = metrics.body_height_list
    return {
        "variant": run.name, "seed": run.seed, "rules": rules,
        "goals": metrics.goals_reached,
        "distance": round(float(metrics.max_distance), 3),
        "duration": round(metrics.duration, 3),
        "end_reason": metrics.end_reason.name,
        "mean_height": round(float(np.mean(heights)), 4),
        "min_height": round(float(np.min(heights)), 4),
        "progress_speed": round(float(np.mean(metrics.goal_progress_list)), 4),
        "body_contact_share": round(float(np.mean(metrics.body_contact_detection_list)), 4),
        **{f"steps_{toe}": metrics.touchdowns[f"{toe}_toe"] for toe in TOES},
        **{f"duty_{toe}": round(float(metrics.duty_factor[f"{toe}_toe"]), 3) for toe in TOES},
    }


def analyse(run_dir: Path) -> dict:
    run = load_run(run_dir)
    if json.loads((run_dir / "run_data.json").read_text(encoding="utf-8")).get("restored_from"):
        raise ValueError(f"{run_dir.name}: trained with --restore, generation 0 cannot be rebuilt from the seed")
    config, best = run.training_config, run.best_genomes[-1]
    action_time = config.episode_params.k * config.simulation_data.dt
    goal_seed = config.seed  # fixed goals, straight ahead: the same route as in training

    population = trace_genomes(config, run.neat_config, first_generation(run.neat_config, run.seed), goal_seed)
    own = trace_genomes(config, run.neat_config, [best], goal_seed)[0]
    common = trace_genomes(strict(config), run.neat_config, [best], goal_seed)[0]
    filtered = trace_genomes(config, run.neat_config, [best], goal_seed, cutoff=CUTOFF)[0]

    id_ = {"variant": run.name, "seed": run.seed}
    outputs_0 = np.concatenate([t.outputs for t in population])
    angles_0 = np.concatenate([t.angles for t in population])
    saturation = [
        {**id_, "genomes": "generation 0", "saturated": saturated_share(outputs_0),
         # every genome counts the same, however long it stood
         "saturated_mean_of_genomes": float(np.mean([saturated_share(t.outputs) for t in population])),
         "joints_at_limit": at_limit_share(angles_0, own.limits),
         "full_episodes": float(np.mean([t.metrics.end_reason.name == "TIME_LIMIT" for t in population]))},
        {**id_, "genomes": f"best of generation {run.generations - 1}", "saturated": saturated_share(own.outputs),
         "saturated_mean_of_genomes": saturated_share(own.outputs),
         "joints_at_limit": at_limit_share(own.angles, own.limits),
         "full_episodes": float(own.metrics.end_reason.name == "TIME_LIMIT")},
    ]
    vibration = {
        **id_, "reversal_share": reversal_share(own.outputs),
        "high_frequency_share": high_frequency_share(own.outputs, action_time),
        "distance": own.metrics.max_distance, "distance_filtered": filtered.metrics.max_distance,
        "goals": own.metrics.goals_reached, "goals_filtered": filtered.metrics.goals_reached,
        "duration": own.metrics.duration, "duration_filtered": filtered.metrics.duration,
        "end_reason_filtered": filtered.metrics.end_reason.name,
    }
    return {
        "variant": run.name, "seed": run.seed, "saturation": saturation, "vibration": vibration,
        "comparison": [episode_row(run, "own", own.metrics), episode_row(run, "strict", common.metrics)],
        "histograms": [np.histogram(np.clip(o, -1, 1), BINS)[0] / o.size for o in (outputs_0, own.outputs)],
        "replayed_fitness_differs": not math.isclose(best.fitness, _fitness(config, own.metrics), rel_tol=1e-9),
    }


def _fitness(config, metrics) -> float:
    from neat_walking_robot.training import FITNESS
    return FITNESS[config.fitness_function](metrics, config.fitness_params)


def reference_rows(run_dir: Path) -> list[dict]:
    """Saturation of a new network without hidden nodes for several activations and initial weights, on the
    observations of generation 0 of a run: shows where a high saturation at the start comes from.

    An output of such a network is activation(bias + sum of weight * input), weights and bias from N(0, sigma)."""
    run = load_run(run_dir)
    config = run.training_config
    genomes = first_generation(run.neat_config, run.seed)[:20]
    observations = np.concatenate([t.observations for t in trace_genomes(config, run.neat_config, genomes, config.seed)])
    observations = observations[::10]
    rng = np.random.default_rng(run.seed)
    rows = []
    for connections, share in (("partial 0.25", 0.25), ("full", 1.0)):
        for sigma in (0.1, 1.0):
            sums = []
            for _ in range(100):
                weights = rng.normal(0, sigma, (observations.shape[1], 12))
                weights *= rng.random(weights.shape) < share
                sums.append(observations @ weights + rng.normal(0, sigma, 12))
            z = np.abs(np.concatenate(sums))
            for name, largest in (("sigmoid(5 z), built-in", math.log(19) / 5),  # outside [0.05, 0.95]
                                  ("tanh(2.5 z), built-in", math.atanh(SATURATED) / 2.5),
                                  ("tanh(z), plain_tanh", math.atanh(SATURATED)),
                                  ("tanh(0.5 z), soft_tanh", math.atanh(SATURATED) / 0.5)):
                rows.append({"inputs": observations.shape[1], "connections": connections, "initial_sigma": sigma,
                             "activation": name, "saturated": float((z > largest).mean())})
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ordered(results: list[dict]) -> list[str]:
    names = {r["variant"] for r in results}
    return [n for n in LABELS if n in names] + sorted(names - set(LABELS))


def plot_saturation(results: list[dict]) -> Figure:
    """Histograms of the outputs, one column per variant; generation 0 above, the best genomes below."""
    names = ordered(results)
    fig = Figure(figsize=(2.3 * len(names), 4.8), layout="constrained")
    axes = fig.subplots(2, len(names), squeeze=False, sharex=True, sharey="row")
    centres = (BINS[:-1] + BINS[1:]) / 2
    for column, name in enumerate(names):
        mine = [r for r in results if r["variant"] == name]
        for row, title in enumerate(("pokolenie 0", "najlepsze osobniki")):
            ax = axes[row, column]
            share = 100 * np.mean([r["histograms"][row] for r in mine], axis=0)
            edge = np.abs(centres) > SATURATED
            ax.bar(centres[~edge], share[~edge], width=0.044, color=COLORS[0])
            ax.bar(centres[edge], share[edge], width=0.044, color=COLORS[1])
            saturated = 100 * np.mean([r["saturation"][row]["saturated"] for r in mine])
            at_limit = 100 * np.mean([r["saturation"][row]["joints_at_limit"] for r in mine])
            ax.set_title((f"{LABELS.get(name, name)}\n" if row == 0 else "")
                         + f"nasycone: {saturated:.1f}%\nstawy na limicie: {at_limit:.1f}%".replace(".", ","),
                         fontsize=8, loc="left")
            _style(ax)
            ax.xaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
            if column == 0:
                ax.set_ylabel(f"{title}\nudział wyjść [%]", fontsize=8, color=TEXT)
            if row == 1:
                ax.set_xlabel("wyjście sieci", fontsize=8, color=TEXT)
    fig.suptitle("Pomarańczowe słupki: |wyjście| > 0,9. Średnia po ziarnach.", fontsize=8, color=TEXT_SECONDARY)
    return fig


def plot_comparison(results: list[dict]) -> Figure:
    """Every seed a dot, the median a line. The strict end of the episode for all variants, except for the trunk height:
    under the strict end a crawling robot stops while its trunk is still falling, so its height there means little."""
    names = ordered(results)
    panels = (("mean_height", "Średnia wysokość tułowia [m]\n(warunki końca z treningu)"), ("duration", "Czas do końca epizodu [s]"),
              ("distance", "Przebyta droga [m]"), ("fewest_steps", "Liczba kroków najmniej aktywnej nogi"))
    fig = Figure(figsize=(9.0, 6.0), layout="constrained")
    for ax, (field, title) in zip(fig.subplots(2, 2).flat, panels):
        for i, name in enumerate(names):
            rows = [r["comparison"][0 if field == "mean_height" else 1] for r in results if r["variant"] == name]
            values = [min(r[f"steps_{t}"] for t in TOES) if field == "fewest_steps" else r[field] for r in rows]
            ax.plot([i] * len(values), values, "o", color=COLORS[0], markersize=6, clip_on=False, zorder=3, markeredgecolor="white",
                    markeredgewidth=SEED_WIDTH)
            ax.hlines(np.median(values), i - 0.25, i + 0.25, color=TEXT, linewidth=1.5)
        ax.set_xticks(range(len(names)), [LABELS.get(n, n) for n in names])
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(0, 1.08 * max(ax.get_ylim()[1], 1e-3))
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
        ax.set_title(title, fontsize=9, loc="left")
        _style(ax)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("Najlepszy osobnik każdego ziarna, ostry warunek upadku (poza wysokością); kreska: mediana ziaren",
                 fontsize=8, color=TEXT_SECONDARY)
    return fig


def main(arguments) -> None:
    run_dirs = find_runs([PROJECT_ROOT / "results" / arguments.series], arguments.runs)
    if arguments.workers > 1:
        with Pool(min(arguments.workers, len(run_dirs))) as pool:
            results = pool.map(analyse, run_dirs, chunksize=1)
    else:
        results = [analyse(d) for d in run_dirs]
    order = ordered(results)
    results.sort(key=lambda r: (order.index(r["variant"]), r["seed"]))

    out = PROJECT_ROOT / "figures" / (arguments.out or arguments.series)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "saturation.csv", [row for r in results for row in r["saturation"]])
    write_csv(out / "comparison.csv", [row for r in results for row in r["comparison"]])
    write_csv(out / "vibration.csv", [r["vibration"] for r in results])
    write_csv(out / "reference.csv", reference_rows(run_dirs[0]))
    save_figure(plot_saturation(results), out / "saturation")
    save_figure(plot_comparison(results), out / "comparison")

    for r in results:
        zero, best = r["saturation"]
        own, common = r["comparison"]
        v = r["vibration"]
        print(f"{r['variant']:16s} {r['seed']}  saturated {zero['saturated']:6.1%} -> {best['saturated']:6.1%}  "
              f"at limits {best['joints_at_limit']:5.1%}  strict: h {common['mean_height']:.3f} m, "
              f"{common['duration']:5.1f} s, {common['distance']:5.2f} m ({common['end_reason']})  own: "
              f"{own['distance']:5.2f} m  reversals {v['reversal_share']:.1%}  5 Hz: {v['distance_filtered']:5.2f} m")
        if r["replayed_fitness_differs"]:
            print("    WARNING: the replay differs from the training (another machine or PyBullet build)")
    print(f"written: {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", required=True, help="subdirectory of results/")
    parser.add_argument("--runs", nargs="+", default=["*"], help="glob patterns of run directory names")
    parser.add_argument("--out", default=None, help="subdirectory of figures/ (default: the name of the series)")
    parser.add_argument("--workers", type=int, default=1, help="processes (one run each)")
    main(parser.parse_args())
