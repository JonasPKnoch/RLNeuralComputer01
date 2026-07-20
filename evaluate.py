"""
evaluate.py

Loads a trained agent checkpoint and evaluates it greedily (no sampling)
on a set of tasks, reporting overall accuracy plus per-task-family
breakdowns and some basic stats about how the agent used the tape
(e.g. average number of steps taken, how often it timed out).
"""

import argparse
from collections import defaultdict

import numpy as np
import torch

from environment import TapeEnvironment
from agent import RecurrentAgent
from rollout import run_episode
from utils import load_checkpoint, set_seed


def evaluate(agent, tasks, env: TapeEnvironment, device: str = "cpu", n_verbose: int = 10):
    """
    Run `agent` greedily on every task in `tasks`.

    Returns a dict with:
        "overall_accuracy": float
        "mean_steps": float, average number of actions taken per episode
        "timeout_rate": float, fraction of episodes that never halted
        "by_family": dict mapping task-name-prefix -> {"accuracy": float, "n": int}
    """
    agent.eval()
    correct = 0
    steps = []
    timeouts = 0
    family_stats = defaultdict(lambda: {"correct": 0, "n": 0})

    with torch.no_grad():
        for index, task in enumerate(tasks):
            verbose = index % n_verbose == 0

            _, _, _, rewards, info = run_episode(agent, env, task, device, greedy=True, verbose=verbose)

            is_correct = info.get("output") == task.target
            is_timeout = info.get("output") == -1

            correct += int(is_correct)
            timeouts += int(is_timeout)
            steps.append(info.get("t", 0))

            family = task.name.rsplit("_", 1)[0] if task.name else "unnamed"
            family_stats[family]["n"] += 1
            family_stats[family]["correct"] += int(is_correct)

    by_family = {
        fam: {"accuracy": s["correct"] / s["n"], "n": s["n"]}
        for fam, s in family_stats.items()
    }

    return {
        "overall_accuracy": correct / len(tasks) if tasks else float("nan"),
        "mean_steps": float(np.mean(steps)) if steps else float("nan"),
        "timeout_rate": timeouts / len(tasks) if tasks else float("nan"),
        "by_family": by_family,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained tape agent.")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pt")
    parser.add_argument("--num-tasks", type=int, default=100, help="number of demo eval tasks")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--n_verbose", type=int, default=10, help="every Nth episode is printed verbosely")
    parser.add_argument("--seed", type=int, default=123, help="use a different seed than training for a held-out set")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    set_seed(args.seed)

    # NOTE: this uses the same demo task generators as train.py, just with
    # a different seed, so it's a held-out sample rather than a true
    # train/test split by task family. Swap in your own eval task set here.
    from example_tasks import (
        generate_contains_one_tasks,
        generate_parity_tasks,
        generate_first_equals_last_tasks,
        VOCAB_SIZE,
    )
    tasks = generate_contains_one_tasks(args.num_tasks, seed=args.seed)

    env = TapeEnvironment(vocab_size=VOCAB_SIZE, max_steps=args.max_steps)
    agent = RecurrentAgent(
        num_symbols=env.observation_size,
        num_actions=TapeEnvironment.NUM_ACTIONS,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    )
    load_checkpoint(args.checkpoint, agent, map_location=args.device)
    agent.to(args.device)

    results = evaluate(agent, tasks, env, device=args.device, n_verbose=args.n_verbose)

    print(f"Overall accuracy: {results['overall_accuracy']:.3f}")
    print(f"Mean steps/episode: {results['mean_steps']:.2f}")
    print(f"Timeout rate: {results['timeout_rate']:.3f}")
    print("By task family:")
    for family, stats in results["by_family"].items():
        print(f"  {family:20s} accuracy={stats['accuracy']:.3f}  n={stats['n']}")


if __name__ == "__main__":
    main()
