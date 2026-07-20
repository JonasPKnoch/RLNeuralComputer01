# Tape RL

A minimal reinforcement learning project: a single agent moves along a 1D
tape of symbols, reading one symbol at a time, and must eventually halt
with the correct binary output.

## The environment

- The world is a 1D array of integer symbols (`Task.tape`).
- The agent has a position, starting at 0.
- Four actions:
  - `MOVE_RIGHT` (0) — position += 1
  - `RESET` (1) — position = 0
  - `HALT_0` (2) — end the episode, output 0
  - `HALT_1` (3) — end the episode, output 1
- At each step the agent observes the symbol at its current position. If
  the position has moved past the end of the tape, it observes a reserved
  "blank" symbol instead of an error.
- Reward is 0 on every non-halting step (unless you set `step_penalty`),
  and +1 / -1 on the halting step depending on whether the output matched
  `Task.target`. Episodes are also force-ended (with a penalty) after
  `max_steps` if the agent never halts.

## Files

| File | Purpose |
|---|---|
| `environment.py` | `Task` dataclass + `TapeEnvironment` (the world). |
| `agent.py` | `RecurrentAgent`: embedding → GRU cell → policy/value heads. |
| `rollout.py` | `run_episode()`: shared agent-environment interaction loop, used by both training and evaluation. |
| `train.py` | REINFORCE-with-baseline training loop + CLI entry point. |
| `evaluate.py` | Loads a checkpoint and reports accuracy on a task set. |
| `example_tasks.py` | Toy task generators (contains-a-1, parity, first-equals-last) used only to smoke-test the pipeline end-to-end. **Replace with your own task design.** |
| `utils.py` | Seeding + checkpoint save/load helpers. |

## How the pieces fit together

`Task` just holds an input tape and a target output. `TapeEnvironment`
turns a `Task` into an interactive episode. `RecurrentAgent` is a small
GRU-based network: at each timestep it embeds the observed symbol, updates
its hidden state (its "memory" of what it has seen and done so far), and
outputs an action distribution plus a value estimate. `rollout.run_episode`
drives the agent through one full episode, either sampling actions
(training) or acting greedily (evaluation). `train.py` uses REINFORCE with
a learned value baseline (a simple actor-critic) to update the network
from the +1/-1 terminal reward.

## Quick start

```bash
pip install -r requirements.txt

# Train on the built-in demo tasks (contains-a-1 / parity / first-equals-last)
python train.py --num-epochs 200 --checkpoint checkpoint.pt

# Evaluate the trained agent on a held-out sample of the same demo tasks
python evaluate.py --checkpoint checkpoint.pt
```

Useful flags on `train.py`:

- `--num-tasks`, `--num-epochs`, `--batch-size`, `--lr`
- `--max-steps` — action budget per episode before a forced (penalized) timeout
- `--step-penalty` — small per-step cost to encourage efficient solutions (default 0, i.e. pure sparse reward as originally specified)
- `--hidden-dim`, `--embedding-dim` — network size

## Using your own tasks

You don't need `example_tasks.py` at all — it exists purely so the project
runs out of the box. To use your own tasks, just build a `list[Task]`:

```python
from environment import Task
import numpy as np

tasks = [
    Task(tape=np.array([0, 1, 0, 1]), target=1, name="my_task_0"),
    Task(tape=np.array([1, 1, 1, 1]), target=0, name="my_task_1"),
    # ...
]
```

and pass it (along with the right `vocab_size` for your symbols) into
`train.train(agent, tasks, env, ...)` directly, or adapt `build_default_tasks`
in `train.py` to construct your tasks instead of importing from
`example_tasks.py`.

## Design notes / things you may want to tweak

- **Algorithm**: plain REINFORCE with a learned value baseline. This is
  simple and works fine for short episodes with sparse terminal reward,
  but is not the most sample-efficient choice. If training is slow to
  converge on harder tasks, consider an entropy schedule (decay
  `--entropy-coef` over time) or a larger `--batch-size`.
- **Episode length**: `max_steps` bounds how long an episode can run.
  Tasks that require scanning a long tape need `max_steps` comfortably
  larger than the tape length (remember `RESET` lets the agent re-scan).
- **Reward shaping**: `step_penalty` is off by default to match "reward
  only for a correct final output," but a small positive value can help
  discourage the agent from wandering indefinitely before halting.
- **Batching**: episodes run one at a time (`batch_size=1` internally per
  episode) since episode length varies per task; losses are summed over a
  batch of episodes before a single optimizer step, which reduces gradient
  variance without needing padding/masking machinery.

## A note on testing

This was developed in a sandbox without network access, so `environment.py`
and `example_tasks.py` were smoke-tested directly (both run correctly), but
`agent.py`/`train.py`/`evaluate.py` (which require PyTorch) could not be
executed here for lack of a way to install it. They were written carefully
against standard `torch.nn`/`torch.distributions` APIs and reviewed by hand,
but please run a short training job (e.g. `--num-epochs 5`) first to confirm
everything runs cleanly in your environment before a long training run.
