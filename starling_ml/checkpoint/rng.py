"""Случайные последовательности текущего процесса."""

import random

import torch


def capture_rng():
    state = dict(
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
    )
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    try:
        import numpy as np

        state["numpy_rng"] = np.random.get_state()
    except ImportError:
        pass
    return state


def restore_rng(state):
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if "numpy_rng" in state:
        import numpy as np

        np.random.set_state(state["numpy_rng"])
