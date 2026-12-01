from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from red_gym_env_v2 import RedGymEnv


@pytest.fixture(params=[(0, 0, 0), (10, 20, 5), (20, 20, 100)])
def env(tmp_path, monkeypatch, request):
    monkeypatch.chdir(Path(__file__).parent)
    initial_state = tmp_path / "initial.state"
    initial_state.write_bytes(b"")
    emulator = MagicMock()
    emulator.memory = bytearray(65536)
    hp, max_hp, level = request.param
    emulator.memory[0xD163] = 1
    emulator.memory[0xD16D] = hp
    emulator.memory[0xD18E] = max_hp
    emulator.memory[0xD18C] = level
    emulator.screen.ndarray = np.zeros((144, 160, 4), dtype=np.uint8)
    with patch("red_gym_env_v2.PyBoy", return_value=emulator):
        yield RedGymEnv({
            "session_path": tmp_path,
            "save_final_state": False,
            "print_rewards": False,
            "headless": True,
            "init_state": initial_state,
            "action_freq": 24,
            "max_steps": 10,
            "save_video": False,
            "fast_video": False,
            "gb_path": "unused.gb",
        })


def test_reset_observation_matches_declared_space(env):
    observation, _ = env.reset()
    assert env.observation_space.contains(observation)


def test_step_observation_matches_declared_space(env):
    env.reset()
    observation, _, _, _, _ = env.step(0)
    assert env.observation_space.contains(observation)
