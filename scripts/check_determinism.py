"""Determinism of genome evaluation inside the evolution process (stage 0: flat, fixed goals).

Question (supervisor, 2026-12-15): does a worker give a genome the same fitness no matter what it
evaluated before? A worker keeps one robot and one environment for the whole run and only resets the
robot between episodes, so its history could leak into the next episode.

D0  finished runs with a fixed task (most_fit_genomes.pkl): a genome that stays the best of its
    population for several generations is evaluated again in every one of them, so its fitness has
    to be the same in all of them. Costs no simulation.
D1  the protocol of the supervisor, inside worker processes: g1, then 5 other genomes, then g1
    again. Fitness and the whole EpisodeMetrics are compared bit for bit (equal pickled bytes).
D2  real evolution (population.run with the ParallelEvaluator set up as in train.py): after every
    generation a random sample of genomes is evaluated a second time, in shuffled order, so on
    another worker after another history. Every genome that survives as an elite is evaluated again
    in the next generation and has to get the same fitness too.
D3  one population evaluated by the parallel workers and one by one in the main process (serial
    mode of train.py); the elites of the checkpoint also carry the fitness they got in the original
    training run, which is compared as well.

Negative control (2026-12-27): --without_flag runs D1 with deterministicOverlappingPairs = 0, switched off in every
worker after init_worker. Differences are the EXPECTED result: they show that D1 can detect a lack of determinism and
that the flag is needed. The flag also changes the simulation itself, so fitness_1 of the two D1 tables may differ:
results can be compared only when all of them were obtained with the same setting.

Nothing in src/ or train.py changes: the script reuses init_worker, eval_genome and restore_population.
The result holds for the machine and the PyBullet build it runs on.

Usage (from the repository root):
    uv run python scripts/check_determinism.py --workers 12
    uv run python scripts/check_determinism.py --workers 12 --without_flag --name control_without_flag
"""
import argparse
import copy
import csv
import json
import os
import pickle
import random
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from time import perf_counter

import neat
import pybullet as p
from train import NEAT_CONFIG_PATH, RESULTS_PATH, TRAIN_CONFIG_PATH, restore_population

from neat_walking_robot.neat_setup import load_neat_config
from neat_walking_robot.training import (
    FITNESS,
    eval_genome,
    init_worker,
    load_training_config,
    make_policy,
    run_episode,
)

# state of a worker process (robot, environment, training config), filled by init_worker
from neat_walking_robot.training.evaluation import _worker

DEFAULT_CHECKPOINT = "flat_stage_0_2026-12-11/flat_stage_GP_1_2026-12-11_14-06-02/neat-checkpoint-300"
# series whose runs have a task that does not change between generations
D0_SERIES = ("flat_stage_0_2026-12-11", "diagnostics_toes_2026-12-10")
TESTS = ("d0", "d1", "d2", "d3")


def as_text(value) -> str:
    """Full precision of a fitness value in the CSV files (repr of numpy 2 scalars adds np.float64(...))."""
    return "" if value is None else repr(float(value))


def evaluate_with_metrics(genome, config) -> tuple[float, bytes]:
    """The calls of eval_genome (training/evaluation.py) in the same order, with fixed goals
    (goal seed = seed of the run), returning the pickled episode metrics as well: equal bytes mean
    bit-for-bit equal metrics."""
    training_config = _worker["config"]
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    metrics = run_episode(_worker["robot"], _worker["env"], make_policy(net, training_config.episode_params), training_config.simulation_data.dt,
                          training_config.episode_params, training_config.seed)
    fitness = FITNESS[training_config.fitness_function](metrics, training_config.fitness_params)
    return fitness, pickle.dumps(metrics)


def init_worker_without_flag(training_config) -> None:
    init_worker(training_config)
    p.setPhysicsEngineParameter(deterministicOverlappingPairs=0, physicsClientId=_worker["client"])


def d1_protocol(task) -> dict:
    genome, others, config = task
    fitness_1, metrics_1 = evaluate_with_metrics(genome, config)
    for other in others:
        evaluate_with_metrics(other, config)
    fitness_2, metrics_2 = evaluate_with_metrics(genome, config)
    return {
        "worker_pid": os.getpid(),
        "genome": genome.key,
        "evaluated_between": " ".join(str(other.key) for other in others),
        "fitness_1": as_text(fitness_1),
        "fitness_2": as_text(fitness_2),
        "abs_diff": abs(fitness_1 - fitness_2),
        "fitness_equal": fitness_1 == fitness_2,
        "metrics_equal": metrics_1 == metrics_2,
    }


def run_d0(series_names: tuple[str, ...]) -> list[dict]:
    rows = []
    for series in series_names:
        series_path = RESULTS_PATH / series
        if not series_path.is_dir():
            print(f"D0: no series {series}, skipped")
            continue
        for run_dir in sorted(series_path.iterdir()):
            path = run_dir / "most_fit_genomes.pkl"
            if not path.is_file():
                continue
            with open(path, "rb") as f:
                best = pickle.load(f)
            for generation in range(1, len(best)):
                previous, current = best[generation - 1], best[generation]
                if previous.key != current.key:
                    continue
                rows.append({
                    "run": f"{series}/{run_dir.name}",
                    "generation": generation,
                    "genome": current.key,
                    "fitness_previous": as_text(previous.fitness),
                    "fitness": as_text(current.fitness),
                    "abs_diff": abs(current.fitness - previous.fitness),
                    "fitness_equal": current.fitness == previous.fitness,
                })
    return rows


def run_d1(genomes: list, neat_config, training_config, protocols: int, others: int, workers: int,
           rng: random.Random, without_flag: bool = False) -> list[dict]:
    tasks = []
    for _ in range(protocols):
        first, *rest = rng.sample(genomes, others + 1)
        tasks.append((first, rest, neat_config))
    initializer = init_worker_without_flag if without_flag else init_worker
    with Pool(workers, initializer=initializer, initargs=(training_config,)) as pool:
        return pool.map(d1_protocol, tasks, chunksize=1)


def run_d2(checkpoint: Path, neat_config, training_config, generations: int, sample: int, workers: int, seed: int,
           rng: random.Random) -> tuple[list[dict], list[dict]]:
    population = restore_population(checkpoint, neat_config, seed)
    population.add_reporter(neat.StdOutReporter(False))
    reevaluations = []
    history: dict[int, list[tuple[int, float]]] = {}

    with neat.ParallelEvaluator(
            num_workers=workers,
            eval_function=eval_genome,
            initializer=init_worker,
            initargs=(training_config,),
            seed=seed,
    ) as evaluator:
        def evaluate(genomes, config):
            # evaluation of the generation exactly as in train.py (fixed goals: goal seed of the run)
            evaluator.evaluate(genomes, config)
            generation = population.generation
            for key, genome in genomes:
                history.setdefault(key, []).append((generation, genome.fitness))

            # the same genomes once more, copied so that the fitness used by the evolution stays untouched
            originals = dict(genomes)
            again = [(key, copy.deepcopy(genome)) for key, genome in rng.sample(list(genomes), sample)]
            rng.shuffle(again)
            evaluator.evaluate(again, config)
            for key, genome in again:
                fitness = originals[key].fitness
                reevaluations.append({
                    "generation": generation,
                    "genome": key,
                    "fitness_1": as_text(fitness),
                    "fitness_2": as_text(genome.fitness),
                    "abs_diff": abs(fitness - genome.fitness),
                    "fitness_equal": fitness == genome.fitness,
                })

        population.run(evaluate, generations)

    elites = []
    for key, evaluations in history.items():
        if len(evaluations) < 2:
            continue
        values = [fitness for _, fitness in evaluations]
        elites.append({
            "genome": key,
            "generations": " ".join(str(generation) for generation, _ in evaluations),
            "fitness_values": " ".join(as_text(value) for value in values),
            "abs_diff": max(values) - min(values),
            "fitness_equal": len(set(values)) == 1,
        })
    return reevaluations, elites


def run_d3(genomes: list, neat_config, training_config, workers: int, seed: int) -> list[dict]:
    in_training = {genome.key: genome.fitness for genome in genomes}

    parallel = [(genome.key, copy.deepcopy(genome)) for genome in genomes]
    with neat.ParallelEvaluator(
            num_workers=workers,
            eval_function=eval_genome,
            initializer=init_worker,
            initargs=(training_config,),
            seed=seed,
    ) as evaluator:
        evaluator.evaluate(parallel, neat_config)

    # serial mode of train.py: one world in the main process for all genomes
    init_worker(training_config)
    serial = {genome.key: eval_genome(copy.deepcopy(genome), neat_config) for genome in genomes}

    rows = []
    for key, genome in parallel:
        training = in_training[key]
        rows.append({
            "genome": key,
            "fitness_parallel": as_text(genome.fitness),
            "fitness_serial": as_text(serial[key]),
            "abs_diff": abs(genome.fitness - serial[key]),
            "fitness_equal": genome.fitness == serial[key],
            "fitness_in_training": as_text(training),
            "equal_to_training": "" if training is None else training == genome.fitness,
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict], *flags: str) -> dict:
    """Number of checks, how many of them are not equal for each flag, and the largest difference."""
    summary = {"checks": len(rows), "max_abs_diff": max((row["abs_diff"] for row in rows), default=0.0)}
    for flag in flags:
        values = [row[flag] for row in rows if row[flag] != ""]
        summary[f"{flag}_failed"] = sum(1 for value in values if not value)
        summary[f"{flag}_checked"] = len(values)
    return summary


def main(arguments) -> None:
    if arguments.without_flag:
        arguments.tests = ["d1"]
    checkpoint = RESULTS_PATH / arguments.checkpoint
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    date = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    results_path = RESULTS_PATH / "determinism" / f"{arguments.name}_{date}"
    results_path.mkdir(parents=True, exist_ok=False)

    training_config = load_training_config(TRAIN_CONFIG_PATH / arguments.train_config, arguments.seed)
    neat_config_path = NEAT_CONFIG_PATH / arguments.neat_config
    genomes = sorted(restore_population(checkpoint, load_neat_config(neat_config_path), arguments.seed)
                     .population.values(), key=lambda genome: genome.key)
    rng = random.Random(arguments.seed)
    summary = {"arguments": vars(arguments), "population": len(genomes)}

    if "d0" in arguments.tests:
        start = perf_counter()
        rows = run_d0(D0_SERIES)
        write_csv(results_path / "d0_best_genomes.csv", rows)
        summary["d0"] = summarize(rows, "fitness_equal") | {"seconds": perf_counter() - start}
        print("D0:", summary["d0"])

    if "d1" in arguments.tests:
        start = perf_counter()
        rows = run_d1(genomes, load_neat_config(neat_config_path), training_config, arguments.d1_protocols,
                      arguments.d1_others, arguments.workers, rng, arguments.without_flag)
        write_csv(results_path / "d1_protocol.csv", rows)
        summary["d1"] = summarize(rows, "fitness_equal", "metrics_equal") | {"seconds": perf_counter() - start}
        print("D1:", summary["d1"])

    if "d2" in arguments.tests:
        start = perf_counter()
        reevaluations, elites = run_d2(checkpoint, load_neat_config(neat_config_path), training_config,
                                       arguments.d2_generations, arguments.d2_sample, arguments.workers,
                                       arguments.seed, rng)
        write_csv(results_path / "d2_reevaluation.csv", reevaluations)
        write_csv(results_path / "d2_elites.csv", elites)
        summary["d2_reevaluation"] = summarize(reevaluations, "fitness_equal")
        summary["d2_elites"] = summarize(elites, "fitness_equal")
        summary["d2_seconds"] = perf_counter() - start
        print("D2 re-evaluation:", summary["d2_reevaluation"])
        print("D2 elites:", summary["d2_elites"])

    if "d3" in arguments.tests:
        start = perf_counter()
        rows = run_d3(genomes, load_neat_config(neat_config_path), training_config, arguments.workers, arguments.seed)
        write_csv(results_path / "d3_serial_parallel.csv", rows)
        summary["d3"] = summarize(rows, "fitness_equal", "equal_to_training") | {"seconds": perf_counter() - start}
        print("D3:", summary["d3"])

    failed = sum(value for part in summary.values() if isinstance(part, dict)
                 for name, value in part.items() if name.endswith("_failed"))
    summary["all_equal"] = failed == 0
    with open(results_path / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\nResults: {results_path}")
    if arguments.without_flag:
        print(f"Negative control: {failed} of the comparisons differ (differences are expected without the flag)")
        return
    print("ALL EQUAL (bit for bit)" if failed == 0 else f"DIFFERENCES FOUND: {failed} checks failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help="relative to results/: <series>/<run>/neat-checkpoint-<n>")
    parser.add_argument("--train_config", type=str, default="tconfig_goal.yaml")
    parser.add_argument("--neat_config", type=str, default="PD25_t18.ini")
    parser.add_argument("--seed", type=int, default=1, help="seed of the run the checkpoint comes from")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--tests", nargs="+", choices=TESTS, default=list(TESTS))
    parser.add_argument("--without_flag", action="store_true",
                        help="negative control: only D1, with deterministicOverlappingPairs = 0")
    parser.add_argument("--d1_protocols", type=int, default=48)
    parser.add_argument("--d1_others", type=int, default=5)
    parser.add_argument("--d2_generations", type=int, default=20)
    parser.add_argument("--d2_sample", type=int, default=20)
    parser.add_argument("--name", type=str, default="stage0_GP_1")
    main(parser.parse_args())
