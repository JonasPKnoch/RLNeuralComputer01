"""
agent.py

The agent's "brain": a small recurrent network that reads one symbol
per timestep, maintains a hidden state (its memory), and outputs both
an action distribution (policy) and a scalar value estimate (baseline,
used to reduce variance during training).
"""

import torch
import torch.nn as nn


class RecurrentAgent(nn.Module):
    """
    Symbol -> embedding -> GRUCell (recurrent memory) -> {policy, value} heads.

    The network is stepped one timestep at a time via `step()`, which
    makes it natural to use inside an environment loop where the next
    observation depends on the action just taken.
    """

    def __init__(
        self,
        num_symbols: int,
        num_actions: int,
        embedding_dim: int = 16,
        hidden_dim: int = 64,
    ):
        """
        Args:
            num_symbols: size of the observation vocabulary, i.e.
                env.observation_size (real symbols + 1 blank symbol).
            num_actions: size of the action space, i.e. env.NUM_ACTIONS.
            embedding_dim: dimension of the learned symbol embeddings.
            hidden_dim: dimension of the recurrent hidden state.
        """
        super().__init__()
        self.hidden_dim = hidden_dim

        self.embedding = nn.Embedding(num_symbols, embedding_dim)
        self.rnn_cell = nn.GRUCell(embedding_dim, hidden_dim)
        self.policy_head = nn.Linear(hidden_dim, num_actions)
        self.value_head = nn.Linear(hidden_dim, 1)

    def init_hidden(self, batch_size: int = 1, device=None) -> torch.Tensor:
        """Zero-initialized hidden state to use at the start of an episode."""
        return torch.zeros(batch_size, self.hidden_dim, device=device)

    def step(self, symbol: torch.Tensor, hidden: torch.Tensor):
        """
        One recurrent timestep.

        Args:
            symbol: LongTensor of shape (batch,) - current observation ids.
            hidden: FloatTensor of shape (batch, hidden_dim) - previous memory.

        Returns:
            logits: FloatTensor (batch, num_actions), unnormalized action scores.
            value: FloatTensor (batch,), estimated value of the current state.
            new_hidden: FloatTensor (batch, hidden_dim), updated memory.
        """
        emb = self.embedding(symbol)
        new_hidden = self.rnn_cell(emb, hidden)
        logits = self.policy_head(new_hidden)
        value = self.value_head(new_hidden).squeeze(-1)
        return logits, value, new_hidden
