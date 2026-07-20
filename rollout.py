"""
rollout.py

A single function for running one episode of agent-environment interaction.
Shared by train.py (stochastic rollouts, for learning) and evaluate.py
(greedy rollouts, for measuring performance) so the interaction logic
lives in exactly one place.
"""

import torch

from environment import TapeEnvironment, Task


def run_episode(agent, env: TapeEnvironment, task: Task, device, greedy: bool = False, verbose: bool = False):
    """
    Run one full episode of `agent` acting in `env` on `task`.

    Args:
        agent: a RecurrentAgent (or anything exposing init_hidden/step
            with the same signatures).
        env: a TapeEnvironment.
        task: the Task to reset the environment with.
        device: torch device to place tensors on.
        greedy: if True, always take the argmax action (for evaluation);
            if False, sample from the policy distribution (for training).
        verbose: if True, prints a detailed trace of the episode

    Returns:
        log_probs: list of scalar tensors, log-prob of the action taken
            at each timestep (used for the policy gradient).
        values: list of scalar tensors, the value head's estimate at
            each timestep (used for the baseline/critic loss).
        entropies: list of scalar tensors, policy entropy at each
            timestep (used for an entropy bonus).
        rewards: list of floats, the reward received at each timestep
            (usually all zero except the last, unless a step_penalty
            was configured on the environment).
        info: the info dict returned by the environment on the final step
            (contains "output", "position", "t").
    """
    obs = env.reset(task)
    hidden = agent.init_hidden(batch_size=1, device=device)

    log_probs = []
    values = []
    entropies = []
    rewards = []

    done = False
    info = {}

    if verbose:
        print("-"*20)
        print(task)
        print()

        print(env)
        print(f"OBS:{str(obs)}, POS:{str(env.position)}, REW:N/A, DON:{str(done)}, T:{str(env.t)}")
        print()

    while not done:
        symbol = torch.tensor([obs], dtype=torch.long, device=device)
        logits, value, hidden = agent.step(symbol, hidden)
        dist = torch.distributions.Categorical(logits=logits)

        if greedy:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()

        log_probs.append(dist.log_prob(action).squeeze(0))
        entropies.append(dist.entropy().squeeze(0))
        values.append(value.squeeze(0))

        if verbose:
            action_str = ["MOVE_RIGHT", "RESET", "HALT_0", "HALT_1"][action]
            print(action_str)

        obs, reward, done, info = env.step(int(action.item()))
        rewards.append(reward)

        if verbose:
            print(env)
            print(f"OBS:{str(obs)}, POS:{str(env.position)}, REW:{str(reward)}, DON:{str(done)}, T:{str(env.t)}")
            print()
            

    return log_probs, values, entropies, rewards, info
