import pytest
import torch


@pytest.fixture(autouse=True)
def one_thread():
    """One cpu thread, faster for these small tensors, and a seeded global generator."""
    n_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    yield
    torch.set_num_threads(n_threads)
