"""Official gait metrics of chosen genomes and of the hand-made baselines (analysis/gait_evaluation.py,
definitions in analysis/gait_metrics.py; project doc claude/metryki_chodu_i_literatura_1712.md).

Every candidate is simulated on the same --paths validation routes as scripts/validate.py. Results go
to results/gait_metrics/<name>_<date>/: per_route.csv (one row per candidate and route), summary.csv
(mean and std per candidate) and arguments.json.

Candidates:
    --genome <series>/<run>[:<generation>]   best genome of that generation (default: the last one);
                                             choose the generation with scripts/validate.py first
    --baseline trot|stand                    hand-made trot or standing, in the world of --baseline_config

Examples:
    uv run python scripts/gait_metrics.py --baseline trot stand --workers 12 --name baselines
    uv run python scripts/gait_metrics.py --genome flat_stage_2_2026-12-13/GP_a60_2_2026-12-13_17-31-36:259 --baseline trot --max_turn_angle 0 --workers 12 --name stage2_vs_trot
"""

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

from neat_walking_robot.analysis import load_run
from neat_walking_robot.analysis.gait_evaluation import (
    BASELINES,
    Candidate,
    evaluate,
    genome_candidate,
    summarize,
    write_rows,
    write_summary,
)
from neat_walking_robot.training import load_training_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "results"
TRAIN_CONFIG_PATH = PROJECT_ROOT / "configs" / "train"

SHOWN = ["fitness_mean", "goals_reached_mean", "progress_speed_mean", "early_end_share", "mean_height_mean",
         "body_contact_share_mean", "cost_of_transport_mean", "lift_work_per_distance_mean", "com_height_std_mean",
         "stride_frequency_mean", "regularity_mean", "active_joints_mean", "gait_mode"]


def parse_genome(spec: str) -> tuple[Path, int | None]:
    """'<series>/<run>[:<generation>]' -> (run directory, generation or None)."""
    run, _, generation = spec.partition(":")
    return RESULTS_PATH / run, int(generation) if generation else None


def main(arguments) -> None:
    candidates = []
    for spec in arguments.genome:
        run_dir, generation = parse_genome(spec)
        candidates.append(genome_candidate(load_run(run_dir), generation))
    if arguments.baseline:
        config = load_training_config(TRAIN_CONFIG_PATH / arguments.baseline_config, arguments.seed)
        candidates += [Candidate(name=f"baseline_{b}", config=config, baseline=b) for b in arguments.baseline]
    if not candidates:
        raise SystemExit("nothing to evaluate: give --genome and/or --baseline")

    max_turn_angle = None if arguments.max_turn_angle is None else math.radians(arguments.max_turn_angle)
    rows = evaluate(candidates, arguments.paths, max_turn_angle=max_turn_angle,
                    terrain_seed=arguments.terrain_seed, workers=arguments.workers)
    summary = summarize(rows)

    out = RESULTS_PATH / "gait_metrics" / f"{arguments.name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    out.mkdir(parents=True, exist_ok=False)
    write_rows(out / "per_route.csv", rows)
    write_summary(out / "summary.csv", summary)
    (out / "arguments.json").write_text(json.dumps(vars(arguments), indent=2), encoding="utf-8")

    for record in summary:
        print(f"\n{record['candidate']} ({record['paths']} routes)")
        for key in SHOWN:
            value = record[key]
            print(f"  {key:30s} {value:.3f}" if isinstance(value, float) else f"  {key:30s} {value}")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--genome", nargs="*", default=[], help="<series>/<run>[:<generation>], several allowed")
    parser.add_argument("--baseline", nargs="*", default=[], choices=BASELINES)
    parser.add_argument("--baseline_config", type=str, default="tconfig_goal.yaml",
                        help="training YAML (configs/train/) of the world and episode of the baselines")
    parser.add_argument("--seed", type=int, default=1, help="seed of the baselines' world (terrain)")
    parser.add_argument("--paths", type=int, default=40)
    parser.add_argument("--max_turn_angle", type=float, default=None, help="[deg] for all candidates; default: their own")
    parser.add_argument("--terrain_seed", type=int, default=None, help="terrain of another seed (rough terrain only)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--name", type=str, default="gait")
    main(parser.parse_args())
