"""
utils.py

Small shared helpers: reproducibility seeding and checkpoint save/load.
Kept separate so train.py and evaluate.py can both use them without
duplicating code.
"""

import random
import numpy as np
import torch


def set_seed(seed: int):
    """Seed python, numpy, and torch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path: str, agent, optimizer=None, extra: dict = None):
    """Save agent (and optionally optimizer) state to `path`."""
    payload = {
        "model_state_dict": agent.state_dict(),
        "extra": extra or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, path)


def load_checkpoint(path: str, agent, optimizer=None, map_location="cpu"):
    """Load agent (and optionally optimizer) state from `path`. Returns the 'extra' dict."""
    payload = torch.load(path, map_location=map_location)
    agent.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload.get("extra", {})
