"""Случайные последовательности текущего процесса."""

from contextlib import contextmanager
import random

import torch


def capture_rng():
    state = dict(
        python_rng=random.getstate(),
        torch_rng=torch.get_rng_state(),
    )
    if torch.cuda.is_available():
        state["device_rng"] = torch.cuda.get_rng_state()
    try:
        import numpy as np

        state["numpy_rng"] = np.random.get_state()
    except ImportError:
        pass
    return state


def restore_rng(state):
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if "device_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["device_rng"])
    # Старые файлы 0.6 содержат список всех видимых устройств.
    elif "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    if "numpy_rng" in state:
        import numpy as np

        np.random.set_state(state["numpy_rng"])


@contextmanager
def preserve_rng():
    """Вспомогательные вызовы не должны менять следующую аугментацию."""
    state = capture_rng()
    try:
        yield state
    finally:
        restore_rng(state)
