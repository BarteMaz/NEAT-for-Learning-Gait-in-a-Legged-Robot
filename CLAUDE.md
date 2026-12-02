# CLAUDE.md

Bachelor's thesis project: using the NEAT neuroevolution algorithm (`neat-python`) to teach a quadruped robot (Unitree A1) to walk in a PyBullet simulation. Everything is in Python.

Full context, current state, plan and open decisions live in the Claude project "NEAT usage for learning gait in legged robots", doc `claude/project_context.md` (source of truth; section 8 there lists the other docs). If this file and that doc disagree, ask the user.

## Working mode (most important)

The owner is writing this as an engineering thesis and wants to understand every part of it. He does NOT want the project built for him.

- Act as a mentor. Explain the theory and the reasoning first, then guide him to implement it himself. Ask check questions only after he has done the exercise (at most 4 per block).
- Do not write or rewrite project code (`src/`) unless he explicitly asks. Prefer explanations, small illustrative examples unrelated to the project code, exercises and hints.
- When he asks for a change in his code, change ONLY what he asked for. Do not rewrite or restructure the rest of the file; report other problems in words instead (his decision 2026-11-23).
- Review his code: point out bugs and risks, describe the fix, let him apply it.
- Claude writes the pytest tests after each block (in `tests/`, no commit), checks them with mutations, and verifies file checksums after writing to the repo.
- Raise criticism of the plan or design decisions right away.
- Talk to him in Polish. Code, identifiers, comments and commit messages in English.
- Never commit or push without explicit permission.

## Stack

- Windows 11, PyCharm, `uv` for Python and dependencies, Python 3.11.
- PyBullet via the `pybullet-arm64` package (3.2.8), not the official `pybullet`.
- `neat-python` 2.0.0, numpy, scipy, pandas, matplotlib, pyyaml. Dev: pytest, ruff, jupyter.

## Commands

```
uv sync
uv run pytest
uv run ruff check .
uv run python scripts/train.py --train_config train_config_dt480.yaml --neat_config a1.ini --seed 1 --workers 12 --name <run_name>
uv run python scripts/replay.py --run_name <results_dir_name>
```

## Layout

- `src/neat_walking_robot/simulation`: world configuration (`SimulationData`, `prepare_simulation`)
- `src/neat_walking_robot/environments`: fenced environments (flat, heightfield terrain, ramp), base class and factory
- `src/neat_walking_robot/robot`: `RobotSpec`, `A1_ROBOT_SPEC`, `Robot` (loading, friction, reset, `VELOCITY_CONTROL` actions, 33-value observation)
- `src/neat_walking_robot/training`: episode loop and metrics, fitness functions, evaluation workers, training config loaded from YAML
- `src/neat_walking_robot/neat_setup`: loading the NEAT config with custom activation functions
- `configs/`: NEAT configs (`*.ini`) and training configs (`train_config*.yaml`)
- `scripts/`: `train.py` (training run), `replay.py` (GUI replay of a run's winner)
- `results/`: one folder per training run (configs, statistics, winner); tracked by git except checkpoints
- `physics/`: friction calibration experiment
- `guides/`: guides (URDF, PyBullet, NEAT) and copies of some project docs
- `scratch/`: learning exercises and diagnostics (older ones target the archived position-control API)
- `tests/`: tests for each module and for `train.py`
- Branch `archive/position-control`: state before the 2026-11-27 restart

## Plan (one learning session per stage)

1. DONE: PyBullet basics and three environments.
2. DONE: URDF and robot control (with stage 3: Unitree A1 from `pybullet_data`).
4. DONE: neat-python basics, training scripts, first run.
5. IN PROGRESS: training process. Restarted 2026-11-27 (velocity control, square arena, fitness = distance from start, YAML config, body-ground contact ends the episode, dt = 1/480). Next blocks: environment cleanup, heightfield terrain for the arena, config loading for environments, new fitness functions (episode time, distance, toe path), NEAT configuration experiments.
6. Analytics layer (data for the thesis).
7. IN PROGRESS: tests.
