"""Figures of the clock inputs of the network for the thesis: one period of each signal type.

For every ClockSignal one figure with two panels (input 1 and input 2) over one period t/T in [0, 1]:
the continuous signal and the values the network actually gets, one per action (at the given clock
and control frequency, e.g. 3 Hz and 60 Hz: 20 actions per period). The values come from
clock_observation, the same function the episode loop uses. Labels in Polish (thesis).

Usage (from the repository root):
    uv run python scripts/plot_clock.py
    uv run python scripts/plot_clock.py --frequency 1.5   # 40 actions per period
Output: figures/clock_signals/zegar_<signal>.png (600 dpi) and .pdf (vector).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from neat_walking_robot.training import ClockParams, ClockSignal, clock_observation

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_PATH = PROJECT_ROOT / "figures"

# colours and inks of the validated default palette (light surface)
SERIES = ("#257de0", "#f47230")
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e7e7e7"
LINE_STYLES = ("-", "--")  # second encoding of the input, also for black-and-white print

NAMES = {
    ClockSignal.SIN_COS: ("sinusoidalny", ("sin(2πft)", "cos(2πft)")),
    ClockSignal.SQUARE: ("prostokątny", ("sgn(sin(2πft))", "sgn(cos(2πft))")),
}
FILE_NAMES = {ClockSignal.SIN_COS: "zegar_sin_cos", ClockSignal.SQUARE: "zegar_prostokatny"}


def one_period(signal: ClockSignal, frequency: float, control_frequency: float):
    """Continuous signal and the samples of the actions over one period, against t/T."""
    clock = ClockParams(signal=signal, frequency=frequency)
    period = 1.0 / frequency
    # dense grid over [0, 1) holding the quarter points and points just before them, so the steps of the
    # square signal are drawn vertical; t/T = 1 itself would already be the start of the next period
    eps = 1e-9
    fine = np.sort(np.concatenate([np.linspace(0.0, 1.0, 4001)[:-1], [0.25 - eps, 0.5 - eps, 0.75 - eps, 1.0 - eps]]))
    continuous = np.array([clock_observation(clock, x * period) for x in fine])

    actions = round(control_frequency / frequency)
    # times of the actions as in the episode loop: t_n = n / control_frequency (= n * k * dt)
    sample_x = np.arange(actions) / actions
    samples = np.array([clock_observation(clock, n / control_frequency) for n in range(actions)])
    return fine, continuous, sample_x, samples, actions


def plot_signal(signal: ClockSignal, frequency: float, control_frequency: float, out: Path) -> list[Path]:
    fine, continuous, sample_x, samples, actions = one_period(signal, frequency, control_frequency)
    _, labels = NAMES[signal]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT_SECONDARY, "xtick.color": TEXT_SECONDARY,
                         "ytick.color": TEXT_SECONDARY, "axes.labelcolor": TEXT_PRIMARY, "text.color": TEXT_PRIMARY})
    fig, axes = plt.subplots(2, 1, figsize=(6.3, 3.6), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(fine, continuous[:, i], color=SERIES[i], linestyle=LINE_STYLES[i], linewidth=1.5, zorder=2)
        ax.plot(sample_x, samples[:, i], linestyle="none", marker="o", markersize=4.5, color=SERIES[i],
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.set_ylim(-1.25, 1.25)
        ax.set_yticks([-1, 0, 1])
        ax.set_ylabel("wartość")
        ax.set_title(f"wejście {i + 1}: {labels[i]}", loc="left", fontsize=10, color=TEXT_PRIMARY)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[-1].set_xlim(0, 1)
    axes[-1].set_xticks([0, 0.25, 0.5, 0.75, 1])
    axes[-1].set_xlabel("faza w okresie  t / T")

    sample_handle = Line2D([], [], linestyle="none", marker="o", markersize=4.5, color=TEXT_SECONDARY,
                           markeredgecolor="white", markeredgewidth=0.8)
    # no title in the figure: the caption of the thesis names the signal (here only in the file name)
    sample_label = (f"wartości podawane sieci (f = {frequency:g} Hz, sterowanie {control_frequency:g} Hz: "
                    f"{actions} akcji na okres)")
    fig.legend([sample_handle], [sample_label], loc="lower center", frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))

    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{FILE_NAMES[signal]}.png", out / f"{FILE_NAMES[signal]}.pdf"]
    fig.savefig(paths[0], dpi=600)
    fig.savefig(paths[1])
    plt.close(fig)
    return paths


def main(arguments) -> None:
    actions = arguments.control_frequency / arguments.frequency
    if abs(actions - round(actions)) > 1e-9:
        raise ValueError(f"the period is {actions} actions: use a frequency with a whole number of actions per period")
    out = FIGURES_PATH / arguments.out
    for signal in ClockSignal:
        for path in plot_signal(signal, arguments.frequency, arguments.control_frequency, out):
            print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frequency", type=float, default=3.0, help="clock frequency [Hz]")
    parser.add_argument("--control_frequency", type=float, default=60.0,
                        help="actions per second: physics_frequency / k (480 / 8 = 60 in the training configs)")
    parser.add_argument("--out", type=str, default="clock_signals", help="subdirectory of figures/")
    main(parser.parse_args())
