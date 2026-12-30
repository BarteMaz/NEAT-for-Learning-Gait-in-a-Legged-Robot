"""Does a network turn towards the goals and correct its direction? (2026-12-27, curriculum K1)

One genome per run: the last generation for a run with fixed goals; for a run with new goals every generation the best
one of the last --last generations on 20 validation routes with the run's own turn angle (as scripts/validate.py). It
is then tested on --paths other routes for every angle of --angles, twice:
    normal   the network sees the direction to the goal
    blind    the sideways part of that direction is always 0: the network does not know on which side the goal is
If normal reaches the goals and blind does not, the network steers by the goal and does not only run straight.

Written to figures/<out>/: turning.csv (one row per run, angle and mode) and turning.pdf/.png. A turn counts as made
when the goal after it was reached; a goal still ahead when the time ran out is not counted at all.

Example (from the repository root):
    uv run python scripts/turning_test.py --series curriculum_K1_2026-12-27 final_2026-12-27 --runs "K1_*" "F_leg_*" --out curriculum_K1_2026-12-27 --workers 12
"""

import argparse
import csv
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pybullet as p
from matplotlib.figure import Figure

from neat_walking_robot.analysis import (
    best_candidate,
    find_runs,
    load_run,
    save_figure,
    validate_genomes,
)
from neat_walking_robot.analysis.plots import COLORS, TEXT, TEXT_SECONDARY, _style
from neat_walking_robot.analysis.replay import create_network
from neat_walking_robot.analysis.validation import VALIDATION_SEED_BASE, with_turn_angle
from neat_walking_robot.environments import create_environment
from neat_walking_robot.robot import Robot
from neat_walking_robot.simulation import prepare_simulation
from neat_walking_robot.training import EndReason, make_policy, run_episode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SELECTION_PATHS = 20
TEST_SEED_BASE = VALIDATION_SEED_BASE + 1000  # routes used neither in training nor to choose the genome
SMALL_TURN = math.radians(5)  # smaller turns are not counted as left or right
SIDEWAYS = 31  # index of the sideways part of the goal direction in the observation


def turns(goals: list, reached: int, ended_early: bool) -> list[tuple[float, bool]]:
    """(turn [rad], left > 0; made) for every turn tried: the goals after the first one, up to the last reached one,
    and the next one too when the robot fell on the way to it."""
    points = [(0.0, 0.0), *goals]
    tried = reached + (1 if ended_early else 0)
    result = []
    for i in range(1, min(tried, len(goals))):
        before = math.atan2(points[i][1] - points[i - 1][1], points[i][0] - points[i - 1][0])
        after = math.atan2(points[i + 1][1] - points[i][1], points[i + 1][0] - points[i][0])
        result.append((math.remainder(after - before, 2 * math.pi), i < reached))
    return result


def chosen_generation(run, last: int) -> int:
    n = len(run.best_genomes)
    if not run.training_config.episode_params.goal.new_goals_every_generation:
        return n - 1
    return best_candidate(validate_genomes(run, list(range(max(0, n - last), n)), paths=SELECTION_PATHS)).generation


def analyse(job: tuple[Path, list[float], int, int]) -> list[dict]:
    run_dir, angles, paths, last = job
    run = load_run(run_dir)
    generation = chosen_generation(run, last)
    network = create_network(run.best_genomes[generation], run.neat_config)
    rows = []
    for angle in angles:
        config = with_turn_angle(run, math.radians(angle)).training_config
        params, dt = config.episode_params, config.simulation_data.dt
        policy = make_policy(network, params)

        def blind(observation, policy=policy):
            observation = observation.copy()
            observation[SIDEWAYS] = 0.0
            return policy(observation)

        client = p.connect(p.DIRECT)
        try:
            prepare_simulation(config.simulation_data, client)
            env = create_environment(config.env_type, config.env_data, client, config.seed)
            robot = Robot(config.robot_spec, env.get_starting_pos(), client)
            # without turns every route is the same
            seeds = [TEST_SEED_BASE + k for k in range(paths if angle > 0 else 1)]
            for mode, controller in (("normal", policy), ("blind", blind)):
                episodes = [run_episode(robot, env, controller, dt, params, seed) for seed in seeds]
                tried = [t for m in episodes
                         for t in turns(m.goals, m.goals_reached, m.end_reason is not EndReason.TIME_LIMIT)]
                left, right = ([made for turn, made in tried if turn * side > SMALL_TURN] for side in (1, -1))
                rows.append({
                    "variant": run.name, "seed": run.seed, "generation": generation, "angle": angle, "mode": mode,
                    "paths": len(seeds),
                    "goals": round(float(np.mean([m.goals_reached for m in episodes])), 3),
                    "progress_speed": round(float(np.mean([np.mean(m.goal_progress_list) for m in episodes])), 4),
                    "full_episodes": round(float(np.mean([m.end_reason is EndReason.TIME_LIMIT for m in episodes])), 3),
                    "duration": round(float(np.mean([m.duration for m in episodes])), 2),
                    "mean_height": round(float(np.mean([np.mean(m.body_height_list) for m in episodes])), 4),
                    "left_turns": len(left), "left_made": round(float(np.mean(left)), 3) if left else "",
                    "right_turns": len(right), "right_made": round(float(np.mean(right)), 3) if right else "",
                })
        finally:
            p.disconnect(physicsClientId=client)
    return rows


def plot(rows: list[dict], angles: list[float]) -> Figure:
    """Goals per route: every seed a dot, the median a line; one panel per turn angle."""
    names = list(dict.fromkeys(r["variant"] for r in rows))
    fig = Figure(figsize=(max(3.0 * len(angles), 6.0), 3.6), layout="constrained")
    for ax, angle in zip(fig.subplots(1, len(angles), sharey=True, squeeze=False)[0], angles, strict=True):
        for shift, mode, label, colour in ((-0.17, "normal", "widzi, gdzie jest cel", COLORS[0]),
                                           (0.17, "blind", "bez bocznego kierunku celu", COLORS[1])):
            for i, name in enumerate(names):
                values = [r["goals"] for r in rows if (r["variant"], r["angle"], r["mode"]) == (name, angle, mode)]
                ax.plot([i + shift] * len(values), values, "o" if mode == "normal" else "s", color=colour, markersize=6,
                        markeredgecolor="white", clip_on=False, zorder=3, label=label if i == 0 else None)
                ax.hlines(np.median(values), i + shift - 0.12, i + shift + 0.12, color=TEXT, linewidth=1.5)
        ax.set_xticks(range(len(names)), [n.replace("_", "\n") for n in names])
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(lambda value, _: f"{value:g}".replace(".", ","))
        ax.set_title("na wprost" if angle == 0 else f"zakręty do {angle:g}°", fontsize=9, loc="left")
        _style(ax)
        ax.tick_params(axis="x", labelsize=7)
    fig.axes[0].set_ylabel("cele na trasę", fontsize=8, color=TEXT)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=2, fontsize=8, frameon=False)
    fig.supxlabel("Punkt: ziarno (średnia z tras), kreska: mediana ziaren", fontsize=8, color=TEXT_SECONDARY)
    return fig


def main(arguments) -> None:
    run_dirs = find_runs([PROJECT_ROOT / "results" / series for series in arguments.series], arguments.runs)
    jobs = [(d, arguments.angles, arguments.paths, arguments.last) for d in run_dirs]
    if arguments.workers > 1:
        with Pool(min(arguments.workers, len(jobs))) as pool:
            results = pool.map(analyse, jobs, chunksize=1)
    else:
        results = [analyse(job) for job in jobs]
    rows = [row for part in results for row in part]

    out = PROJECT_ROOT / "figures" / arguments.out
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "turning.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_figure(plot(rows, arguments.angles), out / "turning")
    for r in rows:
        print(f"{r['variant']:15s} {r['seed']} gen {r['generation']:3d}  {r['angle']:3g} deg {r['mode']:6s}  "
              f"goals {r['goals']:5.2f}  full episodes {r['full_episodes']:4.0%}  "
              f"turns made: left {r['left_made']} of {r['left_turns']}, right {r['right_made']} of {r['right_turns']}")
    print(f"written: {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--series", nargs="+", required=True, help="subdirectories of results/")
    parser.add_argument("--runs", nargs="+", default=["*"], help="glob patterns of run directory names")
    parser.add_argument("--out", required=True, help="subdirectory of figures/")
    parser.add_argument("--angles", type=float, nargs="+", default=[0.0, 30.0, 60.0], help="[deg]")
    parser.add_argument("--paths", type=int, default=40, help="test routes per angle")
    parser.add_argument("--last", type=int, default=30, help="generations to choose the genome from")
    parser.add_argument("--workers", type=int, default=1, help="processes (one run each)")
    main(parser.parse_args())
