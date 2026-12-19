"""Standing on fixed kicks: chosen genomes against the zero policy and the joint regulator
(analysis/stand_evaluation.py; 2026-12-19, standing stage of series E2).

Every candidate is run on the same --kicks kicks (validation seeds) at every --velocity, and scored with posture_x_height
with the same --sigma, so runs trained with another kick or sigma are comparable. Results go to
results/stand_check/<name>_<date>/: per_kick.csv (one row per candidate, velocity and kick), summary.csv (one row per
candidate and velocity: fitness, falls, residual deviation of every joint, controlled joints) and arguments.json.

Candidates:
    --genome <series>/<run>[:<generation>]   best genome of that generation (default: the last one)
    --reference zero|regulator               zero actions, or every joint driven back alone, in --reference_config

Example:
    uv run python scripts/stand_check.py --genome stand_2026-12-18/stand_null_p01_1_2026-12-18_21-43-54 --reference zero regulator --velocity 0.10 0.15 --workers 12 --name phase1
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from neat_walking_robot.analysis import load_run
from neat_walking_robot.analysis.stand_evaluation import (
    CONTROLLED_RESIDUAL,
    REFERENCES,
    StandCandidate,
    evaluate,
    summarize,
    write_results,
    write_summary,
)
from neat_walking_robot.training import load_training_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results"
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "train"


def genome_candidate(spec: str) -> StandCandidate:
    """'<series>/<run>[:<generation>]' -> the best genome of that generation (the last one by default)."""
    run_path, _, generation = spec.partition(":")
    run = load_run(RESULTS_PATH / run_path)
    index = len(run.best_genomes) - 1 if not generation else int(generation)
    if not 0 <= index < len(run.best_genomes):
        raise ValueError(f"{run.path.name}: generation {index} outside 0-{len(run.best_genomes) - 1}")
    return StandCandidate(name=f"{run.path.name}:{index}", config=run.training_config,
                          genome=run.best_genomes[index], neat_config=run.neat_config)


def main(arguments) -> None:
    candidates = [genome_candidate(spec) for spec in arguments.genome]
    if arguments.reference:
        config = load_training_config(TRAIN_CONFIG_PATH / arguments.reference_config, seed=1)
        candidates += [StandCandidate(name=r, config=config, reference=r) for r in arguments.reference]
    if not candidates:
        raise SystemExit("nothing to evaluate: give --genome and/or --reference")

    results = evaluate(candidates, arguments.velocity, arguments.kicks, sigma=arguments.sigma,
                       workers=arguments.workers)
    summary = summarize(results)

    out = RESULTS_PATH / "stand_check" / f"{arguments.name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    out.mkdir(parents=True, exist_ok=False)
    write_results(out / "per_kick.csv", results)
    write_summary(out / "summary.csv", summary)
    (out / "arguments.json").write_text(json.dumps(vars(arguments), indent=2), encoding="utf-8")

    print(f"{'candidate':55s} {'kick':>5s} {'fitness':>8s} {'falls':>5s} {'ctrl':>5s}  residual > {CONTROLLED_RESIDUAL} rad")
    for record in summary:
        loose = [key.removeprefix("residual_").removesuffix("_joint") + f" {value:.2f}"
                 for key, value in record.items() if key.startswith("residual_") and value >= CONTROLLED_RESIDUAL]
        print(f"{record['candidate']:55s} {record['velocity']:5.2f} {record['fitness_mean']:8.3f} "
              f"{record['falls']:2d}/{record['kicks']:<2d} {record['controlled_joints']:2d}/12  {', '.join(loose)}")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--genome", nargs="*", default=[], help="<series>/<run>[:<generation>], several allowed")
    parser.add_argument("--reference", nargs="*", default=[], choices=REFERENCES)
    parser.add_argument("--reference_config", type=str, default="tconfig_stand_clock_sc30_c.yaml",
                        help="training YAML (configs/train/) of the world and episode of the references")
    parser.add_argument("--velocity", nargs="+", type=float, default=[0.10], help="kick velocities")
    parser.add_argument("--kicks", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.5, help="posture_sigma of the fitness, the same for all")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--name", type=str, default="stand")
    main(parser.parse_args())
