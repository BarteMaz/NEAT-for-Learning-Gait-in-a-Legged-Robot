"""Tests for the replay script (scripts/replay.py).

Contract (2026-12-05): the run is found at results/<series>/<run_name>/; --series and --run_name
are both required. The GUI episode itself is not tested: main() is stopped right after the run
directory is chosen (load_run_config is replaced by a function that records its argument).
"""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPLAY_PATH = Path(__file__).resolve().parents[2] / "scripts" / "replay.py"


class Stop(Exception):
    pass


def load_replay_module():
    spec = importlib.util.spec_from_file_location("replay_script", REPLAY_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_directory_is_inside_the_series(tmp_path, monkeypatch):
    replay = load_replay_module()
    monkeypatch.setattr(replay, "PROJECT_ROOT", tmp_path)
    seen = []

    def record(run_dir):
        seen.append(run_dir)
        raise Stop

    monkeypatch.setattr(replay, "load_run_config", record)
    with pytest.raises(Stop):
        replay.main(argparse.Namespace(series="neat_series_F1", run_name="U_t18_1_x", delay=1))
    assert seen == [tmp_path / "results" / "neat_series_F1" / "U_t18_1_x"]


@pytest.mark.parametrize("arguments", [["--run_name", "r"], ["--series", "s"]])
def test_series_and_run_name_are_required(tmp_path, arguments):
    result = subprocess.run([sys.executable, str(REPLAY_PATH), *arguments], capture_output=True, text=True,
                            cwd=tmp_path, check=False)
    assert result.returncode == 2
    assert "required" in result.stderr


def test_command_line_parses(tmp_path):
    result = subprocess.run([sys.executable, str(REPLAY_PATH), "--help"], capture_output=True, text=True, cwd=tmp_path, check=False)
    assert result.returncode == 0, result.stderr
    assert "--series" in result.stdout and "--run_name" in result.stdout
