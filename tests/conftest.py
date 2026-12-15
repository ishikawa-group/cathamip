"""Reduce thread startup and model loading overhead for small structures on the CPU."""

import pytest
import torch

from cathamip import CatHamIPCalculator


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def calc(cpu_threads):
    return CatHamIPCalculator(device="cpu", moment_gate="hard")
