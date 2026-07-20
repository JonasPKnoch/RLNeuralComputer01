"""
train.py

Trains the RecurrentAgent on a list of Tasks using REINFORCE with a
learned value baseline (a lightweight actor-critic).

For each episode:
    - roll the agent out on one task until it halts (or times out)
    - compute discounted returns from the per-step rewards
    - policy loss:   -sum( log_prob_t * (return_t - value_t.detach()) )
    - value loss:     sum( (return_t - value_t)^2 )
    - entropy bonus:  encourages exploration early in training
Gradients are accumulated over a small batch of episodes before each
optimizer step, which smooths out the high variance of single-episode
policy gradients without adding much complexity.
"""

import argparse
import random
import wandb

import numpy as np
import torch
import torch.optim as optim

from environment import TapeEnvironment
from agent import RecurrentAgent
from rollout import run_episode
from utils import set_seed, save_checkpoint


def compute_returns(rewards, gamma: float):
    """Discounted return-to-go at each timestep, given a list of per-step rewards."""
    returns = [0.0] * len(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        returns[t] = running
    return returns


def episode_loss(log_probs, values, entropies, rewards, gamma, value_coef, entropy_coef, device):
    """Compute the combined actor-critic loss for a single episode."""
    returns = torch.tensor(compute_returns(rewards, gamma), dtype=torch.float32, device=device)
    values_t = torch.stack(values)
    log_probs_t = torch.stack(log_probs)
    entropies_t = torch.stack(entropies)

    advantages = returns - values_t.detach()
    policy_loss = -(log_probs_t * advantages).sum()
    value_loss = torch.nn.functional.mse_loss(values_t, returns, reduction="sum")
    entropy_bonus = entropies_t.sum()

    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus
    return loss, policy_loss.item(), value_loss.item(), entropy_bonus.item()


def train(
    agent,
    tasks,
    task_name: str,
    env: TapeEnvironment,
    num_epochs: int = 200,
    batch_size: int = 16,
    lr: float = 1e-3,
    gamma: float = 0.99,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    device: str = "cpu",
    log_every: int = 10,
    checkpoint_path: str = None,
    wandb_run: wandb.Run = None,
):
    """
    Train `agent` on `tasks` for `num_epochs` epochs. One epoch = one
    shuffled pass over all tasks, processed in mini-batches of episodes.

    Returns the trained agent (modified in place) and a list of per-epoch
    stats dicts (mean_reward, accuracy) for logging/plotting.
    """
    agent.to(device)
    optimizer = optim.Adam(agent.parameters(), lr=lr)

    history = []

    for epoch in range(1, num_epochs + 1):
        shuffled = tasks[:]
        random.shuffle(shuffled)

        epoch_rewards = []
        epoch_correct = []

        for batch_start in range(0, len(shuffled), batch_size):
            batch_tasks = shuffled[batch_start: batch_start + batch_size]

            optimizer.zero_grad()
            batch_loss = 0.0

            for task in batch_tasks:
                log_probs, values, entropies, rewards, info = run_episode(
                    agent, env, task, device, greedy=False
                )
                loss, p_loss, v_loss, ent = episode_loss(
                    log_probs, values, entropies, rewards,
                    gamma, value_coef, entropy_coef, device,
                )
                batch_loss = batch_loss + loss

                epoch_rewards.append(sum(rewards))
                epoch_correct.append(1 if info.get("output") == task.target else 0)

            # Average over the batch so batch_size doesn't rescale the effective lr.
            batch_loss = batch_loss / len(batch_tasks)
            batch_loss.backward()
            optimizer.step()

        mean_reward = float(np.mean(epoch_rewards))
        accuracy = float(np.mean(epoch_correct))
        history.append({"epoch": epoch, "mean_reward": mean_reward, "accuracy": accuracy})

        if epoch % log_every == 0 or epoch == 1:
            if wandb_run != None:
                wandb_run.log({
                    "task_name": task_name,
                    "train_epoch": epoch, 
                    "train_mean_reward": {mean_reward}, 
                    "train_accuracy": accuracy})
            print(f"epoch {epoch:4d} | mean_reward {mean_reward:+.3f} | accuracy {accuracy:.3f}")

    if checkpoint_path is not None:
        save_checkpoint(checkpoint_path, agent, optimizer, extra={"history": history})
        print(f"Saved checkpoint to {checkpoint_path}")

    return agent, history


def build_default_tasks(num_tasks: int, seed: int):
    """Demo task set (see example_tasks.py). Replace with your own tasks."""
    from example_tasks import (
        generate_contains_one_tasks,
        generate_parity_tasks,
        generate_first_equals_last_tasks,
        VOCAB_SIZE,
    )
    per_family = max(1, num_tasks // 3)
    tasks = generate_contains_one_tasks(num_tasks, seed=seed)
    return tasks, VOCAB_SIZE


def main():
    parser = argparse.ArgumentParser(description="Train the tape agent with REINFORCE + baseline.")
    parser.add_argument("--num-tasks", type=int, default=300, help="number of demo tasks to generate")
    parser.add_argument("--num-epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int, default=64, help="max actions per episode before forced timeout")
    parser.add_argument("--step-penalty", type=float, default=0.0, help="reward subtracted per non-halt action")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--checkpoint", type=str, default="checkpoint.pt")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()

    set_seed(args.seed)

    tasks, vocab_size = build_default_tasks(args.num_tasks, args.seed)

    env = TapeEnvironment(
        vocab_size=vocab_size,
        max_steps=args.max_steps,
        step_penalty=args.step_penalty,
    )
    agent = RecurrentAgent(
        num_symbols=env.observation_size,
        num_actions=TapeEnvironment.NUM_ACTIONS,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
    )

    train(
        agent,
        tasks,
        env,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        gamma=args.gamma,
        value_coef=args.value_coef,
        entropy_coef=args.entropy_coef,
        device=args.device,
        log_every=args.log_every,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
