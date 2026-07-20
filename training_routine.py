import wandb

import argparse
import random

import numpy as np
import torch
import torch.optim as optim

import tasks
from evaluate import evaluate
from train import train
from environment import TapeEnvironment
from agent import RecurrentAgent
from rollout import run_episode
from utils import set_seed, save_checkpoint

TASK_CORPUS = {
    "2-bit sorted" : tasks.generate_2bit_sorted_tasks,
    "1-bit sorted" : tasks.generate_1bit_sorted_tasks,
    "identical sequences" : tasks.generate_identical_seq_tasks,
    "palindrome" : tasks.generate_palindrome_tasks,
    "first equals last" : tasks.generate_first_equals_last_tasks,
    "parity" : tasks.generate_parity_tasks,
    "contains 1" : tasks.generate_contains_one_tasks,
}

def train_increasing_tasks(
    agent,
    task_name,
    tasks_generator,
    env: TapeEnvironment,
    num_tasks: int = 300,
    initial_task_size: int = 4,
    epochs_per_size: int = 100,
    doublings: int = 5,
    tasks_seed: int = 0,
    batch_size: int = 16,
    lr: float = 1e-3,
    gamma: float = 0.99,
    value_coef: float = 0.5,
    entropy_coef: float = 0.01,
    device: str = "cpu",
    log_every: int = 10,
    checkpoint_path: str = None,
    wandb_run: wandb.Run = None
):
    
    task_max_size = initial_task_size
    history = []

    for _ in range(doublings):
        print(f"training on tasks up to size {task_max_size}")
        tasks = tasks_generator(
            num_tasks=num_tasks, min_len=2, max_len=task_max_size, seed=tasks_seed)
        
        _, size_history = train(
            agent, tasks, task_name, env, epochs_per_size, batch_size, lr, gamma, value_coef,
            entropy_coef, device, log_every, checkpoint_path, wandb_run)
        
        evaluation_tasks = tasks_generator(
            num_tasks=num_tasks, min_len=2, max_len=task_max_size, seed=tasks_seed + 1)
        evaluation = evaluate(agent, evaluation_tasks, env, device, n_verbose=10000)

        if wandb_run != None:
            wandb_run.log({
                "task_name": task_name,
                "max_size": task_max_size,
                "test_overall_accuracy": evaluation["overall_accuracy"],
                "test_mean_steps": evaluation["mean_steps"],
                "test_timeout_rate": evaluation["timeout_rate"],
            })

        history += size_history
        task_max_size *= 2
    
    return agent, history

def main():
    parser = argparse.ArgumentParser(description="Train the tape agent with REINFORCE + baseline.")
    parser.add_argument("--num-tasks", type=int, default=300, help="number of demo tasks to generate")
    parser.add_argument("--task", type=str, default="All", help="the specific task to train (default all)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--initial-task-size", type=int, default=4)
    parser.add_argument("--epochs_per_size", type=int, default=100)
    parser.add_argument("--doublings", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=64, help="max actions per episode before forced timeout")
    parser.add_argument("--step-penalty", type=float, default=0.0, help="reward subtracted per non-halt action")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--use_wandb", type=bool, default=False)
    args = parser.parse_args()

    set_seed(args.seed)

    env = TapeEnvironment(
        vocab_size=tasks.VOCAB_SIZE,
        max_steps=args.max_steps,
        step_penalty=args.step_penalty,
    )
    
    for task_name, task_generator in TASK_CORPUS.items():
        print(f"training a new agent on {task_name} task")
        agent = RecurrentAgent(
            num_symbols=env.observation_size,
            num_actions=TapeEnvironment.NUM_ACTIONS,
            embedding_dim=args.embedding_dim,
            hidden_dim=args.hidden_dim,
        )

        wandbrun = None
        if args.use_wandb:
            wandbrun = wandb.init(
                entity="jpknoch-university-of-crete",
                project="RL_Neural_Computing_01",
                name=f"{task_name}-{random.randint(0, 9999):04d}-TN{args.num_tasks}-{args.epochs_per_size*args.doublings}EP",
                config={
                    "task_name": task_name,
                    "num-tasks": args.num_tasks,
                    "batch-size": args.batch_size,
                    "lr": args.lr,
                    "gamma": args.gamma,
                    "value-coef": args.value_coef,
                    "entropy-coef": args.entropy_coef,
                    "initial-task-size": args.initial_task_size,
                    "epochs_per_size": args.epochs_per_size,
                    "doublings": args.doublings,
                    "max-steps": args.max_steps,
                    "step-penalty": args.step_penalty,
                    "hidden-dim": args.hidden_dim,
                    "embedding-dim": args.embedding_dim,
                    "seed": args.seed,
                    "device": args.device,
                    "log-every": args.log_every,
                },
            )
        
        train_increasing_tasks(
            agent,
            task_name,
            task_generator,
            env,
            num_tasks=args.num_tasks,
            initial_task_size=args.initial_task_size,
            epochs_per_size=args.epochs_per_size,
            doublings=args.doublings,
            tasks_seed=args.seed,
            batch_size=args.batch_size,
            lr=args.lr,
            gamma=args.gamma,
            value_coef=args.value_coef,
            entropy_coef=args.entropy_coef,
            device=args.device,
            log_every=args.log_every,
            checkpoint_path=f"checkpoints\\{task_name}-{args.epochs_per_size*args.doublings}EPOCHS.pt",
            wandb_run=wandbrun,
        )
        wandb.finish()

if __name__ == "__main__":
    main()