"""Figures comparing training runs, grouped by variant (run name), and a summary table.

Figures are built on matplotlib.figure.Figure directly (no pyplot state, no GUI backend), so they
can be made in scripts, in worker processes and in tests alike.

Design rules (also for the thesis):
- fitness values of different fitness functions have different units and scales, so the best
  fitness is drawn in small multiples: one panel per variant, never on one shared y-axis;
- structure and physical metrics share units across variants, so the variants are drawn together,
  one fixed color per variant;
- every seed is a thin, light line; the median of the seeds is the thick line; step lines, because
  the best genome changes in jumps.
"""

import csv
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from neat_walking_robot.analysis.replay import ReplayRecord, fitness_mismatches
from neat_walking_robot.analysis.runs import RunData, last_improvement
from neat_walking_robot.analysis.structure import STRUCTURE_FIELDS, structure_history

# categorical palette, fixed order (validated: the first three pass all-pairs color-vision checks)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e3e3e3"
MEDIAN_WIDTH = 1.5  # pt, about 2 px
SEED_WIDTH = 0.75
SEED_ALPHA = 0.35

STRUCTURE_PANELS = {
    "hidden_nodes": "Neurony ukryte (wszystkie geny)",
    "enabled_connections": "Włączone połączenia",
    "effective_connections": "Połączenia efektywne (wejście → wyjście)",
    "connected_outputs": "Wyjścia osiągalne z wejść",
}
REPLAY_PANELS = {
    "max_distance": "Dystans D najlepszego genomu [m]",
    "duration": "Czas epizodu T najlepszego genomu [s]",
    "mean_height": "Średnia wysokość korpusu nad podłożem [m]",
}


def _group_colors(groups: dict) -> dict[str, str]:
    if len(groups) > len(COLORS):
        raise ValueError(f"{len(groups)} variants; at most {len(COLORS)} fit one figure, split them")
    return {name: COLORS[i] for i, name in enumerate(groups)}


def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(TEXT_SECONDARY)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT, labelsize=8, width=0.6)
    ax.grid(True, axis="y", color=GRID, linewidth=0.6, linestyle="-")
    ax.set_axisbelow(True)
    ax.title.set_color(TEXT)


def _stack(series: list[list[float]]) -> np.ndarray:
    """Seeds x generations; runs of different length are cut to the shortest."""
    n = min(len(s) for s in series)
    return np.array([s[:n] for s in series], dtype=float)


def _draw_seeds_and_median(ax, values: np.ndarray, color: str, linestyle: str = "-") -> None:
    generations = np.arange(values.shape[1])
    for row in values:
        ax.step(generations, row, where="post", color=color, linewidth=SEED_WIDTH,
                alpha=SEED_ALPHA, linestyle=linestyle)
    ax.step(generations, np.median(values, axis=0), where="post", color=color,
            linewidth=MEDIAN_WIDTH, linestyle=linestyle)


def _grid(n_panels: int, max_cols: int = 3) -> tuple[int, int]:
    cols = min(n_panels, max_cols)
    return (n_panels + cols - 1) // cols, cols


def plot_best_fitness(groups: dict[str, list[RunData]], show_mean: bool = True) -> Figure:
    """Best fitness of every generation; one panel per variant (scales differ between variants)."""
    colors = _group_colors(groups)
    rows, cols = _grid(len(groups))
    fig = Figure(figsize=(3.6 * cols, 2.9 * rows + 0.6), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False, sharex=True)
    for ax, (name, runs) in zip(axes.flat, groups.items()):
        _draw_seeds_and_median(ax, _stack([r.best_fitness for r in runs]), colors[name])
        if show_mean:
            _draw_seeds_and_median(ax, _stack([r.mean_fitness for r in runs]), colors[name], "--")
        function = runs[0].training_config.fitness_function.value
        ax.set_title(f"{name}: {function}  (n = {len(runs)})", fontsize=9, loc="left")
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("pokolenie", fontsize=8, color=TEXT)
        ax.set_ylabel("fitness", fontsize=8, color=TEXT)
        ax.set_ylim(bottom=min(0.0, ax.get_ylim()[0]))
        _style(ax)
    for ax in list(axes.flat)[len(groups):]:
        ax.set_visible(False)

    handles = [
        Line2D([], [], color=TEXT_SECONDARY, linewidth=MEDIAN_WIDTH, label="najlepszy, mediana ziaren"),
        Line2D([], [], color=TEXT_SECONDARY, linewidth=SEED_WIDTH, alpha=0.6, label="pojedyncze ziarna"),
    ]
    if show_mean:
        handles.insert(1, Line2D([], [], color=TEXT_SECONDARY, linewidth=MEDIAN_WIDTH, linestyle="--",
                                 label="średni populacji, mediana ziaren"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), fontsize=8, frameon=False)
    return fig


def plot_best_fitness_shared(groups: dict[str, list[RunData]]) -> Figure:
    """Best and mean fitness of all variants on shared axes (medians of the seeds only).

    Only meaningful when every variant uses the same fitness function, so that is required.
    """
    functions = {r.training_config.fitness_function for runs in groups.values() for r in runs}
    if len(functions) != 1:
        raise ValueError(f"variants use different fitness functions {sorted(f.value for f in functions)}; "
                         "their fitness values cannot share an axis")
    colors = _group_colors(groups)
    fig = Figure(figsize=(9.0, 3.4), layout="constrained")
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    for ax, attribute, title in zip(axes, ("best_fitness", "mean_fitness"),
                                    ("Najlepszy fitness (mediana ziaren)", "Średni fitness populacji (mediana ziaren)")):
        for name, runs in groups.items():
            values = _stack([getattr(r, attribute) for r in runs])
            ax.step(np.arange(values.shape[1]), np.median(values, axis=0), where="post",
                    color=colors[name], linewidth=MEDIAN_WIDTH)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("pokolenie", fontsize=8, color=TEXT)
        ax.set_ylim(bottom=0)
        _style(ax)
    axes[0].set_ylabel(f"fitness ({functions.pop().value})", fontsize=8, color=TEXT)
    handles = [Line2D([], [], color=colors[name], linewidth=MEDIAN_WIDTH, label=f"{name} (n = {len(runs)})")
               for name, runs in groups.items()]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 4), fontsize=8, frameon=False)
    return fig


def _plot_shared_panels(groups: dict[str, list[RunData]], panels: dict[str, str],
                        values_of, ylims: dict | None = None, max_cols: int = 2) -> Figure:
    """Panels with all variants together (same units); values_of(run, field) -> list per generation."""
    colors = _group_colors(groups)
    rows, cols = _grid(len(panels), max_cols=max_cols)
    fig = Figure(figsize=(4.2 * cols, 2.8 * rows + 0.5), layout="constrained")
    axes = fig.subplots(rows, cols, squeeze=False, sharex=True)
    for ax, (field, title) in zip(axes.flat, panels.items()):
        for name, runs in groups.items():
            _draw_seeds_and_median(ax, _stack([values_of(r, field) for r in runs]), colors[name])
        ax.set_title(title, fontsize=9, loc="left")
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("pokolenie", fontsize=8, color=TEXT)
        if ylims and field in ylims:
            ax.set_ylim(*ylims[field])
        else:
            ax.set_ylim(bottom=0)
        _style(ax)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [
        Line2D([], [], color=colors[name], linewidth=MEDIAN_WIDTH,
               label=f"{name}: {runs[0].training_config.fitness_function.value} (n = {len(runs)})")
        for name, runs in groups.items()
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 3), fontsize=8,
               frameon=False, title="grube linie: mediana ziaren, cienkie: pojedyncze ziarna",
               title_fontsize=7)
    return fig


def plot_structure(groups: dict[str, list[RunData]]) -> Figure:
    """Structure of the best genome of every generation, all variants together."""
    histories = {id(run): structure_history(run) for runs in groups.values() for run in runs}
    n_outputs = max(run.neat_config.genome_config.num_outputs for runs in groups.values() for run in runs)

    def values_of(run, field):
        return [getattr(s, field) for s in histories[id(run)]]

    panels = dict(STRUCTURE_PANELS)
    panels["connected_outputs"] = f"{STRUCTURE_PANELS['connected_outputs']} (z {n_outputs})"
    return _plot_shared_panels(groups, panels, values_of,
                               ylims={"connected_outputs": (0, n_outputs + 0.5)})


def plot_replay(groups: dict[str, list[RunData]], replays: dict[Path, list[ReplayRecord]]) -> Figure:
    """Distance, episode duration and mean trunk height of the best genome of every generation
    (simulated again), in one row."""
    def values_of(run, field):
        return [getattr(r, field) for r in replays[run.path]]

    return _plot_shared_panels(groups, REPLAY_PANELS, values_of, max_cols=len(REPLAY_PANELS))


def save_figure(fig: Figure, base_path: Path, dpi: int = 200) -> list[Path]:
    """Saves the figure as PDF (vector, for the thesis) and PNG; returns both paths."""
    paths = [base_path.with_suffix(".pdf"), base_path.with_suffix(".png")]
    for path in paths:
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return paths


SUMMARY_FIELDS = [
    "name", "seed", "fitness_function", "generations", "runtime_min",
    "best_fitness", "last_improvement", "mean_fitness_last", "species_max", "species_last",
    *[f"best_{field}" for field in STRUCTURE_FIELDS],
    "best_max_distance", "best_duration", "best_end_reason",
    "best_mean_height", "best_body_contact_share", "best_height_score", "best_goals_reached",
    "best_mean_goal_progress", "fitness_mismatches",
]


def summary_rows(runs: list[RunData], replays: dict[Path, list[ReplayRecord]] | None = None) -> list[dict]:
    """One row per run: final values of the run and of its last best genome."""
    rows = []
    for run in sorted(runs, key=lambda r: (r.name, r.seed)):
        structure = structure_history(run)[-1]
        row = {
            "name": run.name,
            "seed": run.seed,
            "fitness_function": run.training_config.fitness_function.value,
            "generations": run.generations,
            "runtime_min": round(run.runtime / 60, 2),
            "best_fitness": run.best_fitness[-1],
            "last_improvement": last_improvement(run.best_fitness),
            "mean_fitness_last": run.mean_fitness[-1],
            "species_max": max(run.species_count),
            "species_last": run.species_count[-1],
            **{f"best_{field}": getattr(structure, field) for field in STRUCTURE_FIELDS},
        }
        if replays is not None:
            records = replays[run.path]
            row.update(
                best_max_distance=records[-1].max_distance,
                best_duration=records[-1].duration,
                best_end_reason=records[-1].end_reason,
                best_mean_height=records[-1].mean_height,
                best_body_contact_share=records[-1].body_contact_share,
                best_height_score=records[-1].height_score,
                best_goals_reached=records[-1].goals_reached,
                best_mean_goal_progress=records[-1].mean_goal_progress,
                fitness_mismatches=fitness_mismatches(records),
            )
        rows.append(row)
    return rows


def write_summary(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
