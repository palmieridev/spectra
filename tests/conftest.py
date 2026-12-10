"""Pytest configuration and fixtures."""

import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def configure_torch():
    torch.set_num_threads(2)
    torch.manual_seed(42)
