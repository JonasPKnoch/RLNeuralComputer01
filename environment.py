"""
environment.py

Defines the RL environment: a single 1D "tape" of symbols that an agent
moves along, plus the Task container used to specify individual episodes.

Action space (Discrete(4)):
    0 = MOVE_RIGHT  - position += 1
    1 = RESET       - position = 0
    2 = HALT_0      - end episode, output 0
    3 = HALT_1      - end episode, output 1

Observation: the integer symbol at the agent's current tape position.
If the position has moved past the end of the tape, a reserved
BLANK symbol id is returned instead (position - vocab_size).
"""

from dataclasses import dataclass, field
from typing import Optional
from abc import ABC, abstractmethod

import numpy as np

@dataclass
class Task:
    """
    A single training/evaluation instance.

    Attributes:
        tape: 1D array of integer symbol ids, each in [0, vocab_size).
        target: the correct final output, 0 or 1.
        name: optional human-readable identifier, useful for logging
            and for grouping tasks into families during evaluation.
        metadata: optional free-form dict for anything else you want
            to track about the task (e.g. task family, difficulty).
    """

    tape: np.ndarray
    target: int
    name: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.tape = np.asarray(self.tape, dtype=np.int64)
        if self.tape.ndim != 1:
            raise ValueError(f"tape must be 1D, got shape {self.tape.shape}")
        if self.target not in (0, 1):
            raise ValueError(f"target must be 0 or 1, got {self.target}")

    def __len__(self):
        return len(self.tape)
    
    def __str__(self):
        tape_str = "".join([str(e) for e in self.tape])

        return f"TASK NAME: {self.name}, TARGET: {self.target}"


class TapeEnvironment:
    """
    Single-agent environment wrapping one Task at a time.

    Usage:
        env = TapeEnvironment(vocab_size=4, max_steps=200)
        obs = env.reset(task)
        obs, reward, done, info = env.step(action)
    """

    MOVE_RIGHT = 0
    RESET = 1
    HALT_0 = 2
    HALT_1 = 3
    NUM_ACTIONS = 4

    def __init__(self, vocab_size: int, max_steps: int = 200, step_penalty: float = 0.0):
        """
        Args:
            vocab_size: number of distinct real symbols that can appear
                on the tape (symbol ids are expected to be in [0, vocab_size)).
            max_steps: episode is force-terminated (and penalized) after
                this many actions if the agent never halts.
            step_penalty: optional small reward subtracted at every
                non-halting step, to encourage efficient solutions.
                Defaults to 0, matching "reward only for correct final
                output" as originally specified.
        """
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        self.vocab_size = vocab_size
        self.blank_symbol = vocab_size  # reserved id for "off the end of the tape"
        self.max_steps = max_steps
        self.step_penalty = step_penalty

        self.task: Optional[Task] = None
        self.position = 0
        self.t = 0
        self.done = False

    def __str__(self):
        if self.task == None:
            return "NO TASK"
        position_str = " "*self.position + "V"
        tape_str = "".join([str(e) for e in self.task.tape])
        return position_str + "\n" + tape_str

    @property
    def observation_size(self) -> int:
        """Number of distinct observation ids (real symbols + blank)."""
        return self.vocab_size + 1

    def reset(self, task: Task) -> int:
        """Start a new episode on `task`. Returns the initial observation."""
        self.task = task
        self.position = 0
        self.t = 0
        self.done = False
        return self._observe()

    def _observe(self) -> int:
        if self.position < len(self.task.tape):
            return int(self.task.tape[self.position])
        return self.blank_symbol

    def step(self, action: int):
        """
        Apply `action`. Returns (obs, reward, done, info).

        `obs` is None once done is True (there is nothing more to observe).
        `info["output"]` is the agent's produced output (0/1) if it halted,
        or None if it hasn't halted yet, or -1 if it was force-halted by
        the step limit without ever choosing HALT_0/HALT_1.
        """
        if self.done:
            raise RuntimeError("step() called on an already-finished episode; call reset() first")

        self.t += 1
        reward = 0.0
        output = None

        if action == self.MOVE_RIGHT:
            self.position += 1
            reward -= self.step_penalty
        elif action == self.RESET:
            self.position = 0
            reward -= self.step_penalty
        elif action in (self.HALT_0, self.HALT_1):
            output = 0 if action == self.HALT_0 else 1
            self.done = True
            reward = 1.0 if output == self.task.target else -1.0
        else:
            raise ValueError(f"Unknown action: {action}")

        # Force-terminate runaway episodes that never halt.
        if not self.done and self.t >= self.max_steps:
            self.done = True
            output = -1
            reward = -1.0

        obs = None if self.done else self._observe()
        info = {"output": output, "position": self.position, "t": self.t}
        return obs, reward, self.done, info
