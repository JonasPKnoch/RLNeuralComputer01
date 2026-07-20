"""
example_tasks.py

Small toy task generators used only to sanity-check that the environment,
agent, and training loop all fit together end-to-end. These are NOT meant
to be "the" task suite -- swap this module out for your own task design
while reusing Task/TapeEnvironment/RecurrentAgent as-is.

Each generator returns a list[Task] using a binary alphabet {0, 1}.
"""

from typing import List
import numpy as np

from environment import Task

VOCAB_SIZE = 2  # symbols are 0 or 1


def generate_contains_one_tasks(num_tasks: int, min_len: int = 2, max_len: int = 8,
                                 seed: int = 0) -> List[Task]:
    """Target = 1 if the tape contains at least one '1' symbol, else 0."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(num_tasks):
        length = rng.integers(min_len, max_len + 1)
        tape = rng.integers(0, VOCAB_SIZE, size=length)
        target = int(np.any(tape == 1))
        tasks.append(Task(tape=tape, target=target, name=f"contains_one_{i}"))
    return tasks


def generate_parity_tasks(num_tasks: int, min_len: int = 2, max_len: int = 8,
                           seed: int = 0) -> List[Task]:
    """Target = 1 if the number of '1' symbols on the tape is odd, else 0."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(num_tasks):
        length = rng.integers(min_len, max_len + 1)
        tape = rng.integers(0, VOCAB_SIZE, size=length)
        target = int(np.sum(tape) % 2)
        tasks.append(Task(tape=tape, target=target, name=f"parity_{i}"))
    return tasks


def generate_first_equals_last_tasks(num_tasks: int, min_len: int = 2, max_len: int = 8,
                                      seed: int = 0) -> List[Task]:
    """Target = 1 if the first and last symbols on the tape match, else 0."""
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(num_tasks):
        length = rng.integers(min_len, max_len + 1)
        tape = rng.integers(0, VOCAB_SIZE, size=length)
        target = int(tape[0] == tape[-1])
        tasks.append(Task(tape=tape, target=target, name=f"first_eq_last_{i}"))
    return tasks
