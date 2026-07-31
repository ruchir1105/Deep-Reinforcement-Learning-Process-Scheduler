"""
Shared encoder — the trunk of the dual-head network.

Both Head A (burst predictor) and Head B (PPO policy) read from this
module's output. Auxiliary-task learning works because the SAME trunk
is shaped by two different loss signals (Head A's supervised pinball
loss, Head B's RL loss) — that's what makes the shared representation
richer than either task would produce alone.
"""

import torch
import torch.nn as nn


class SharedEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 128,
                 num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, state_seq: torch.Tensor, hidden=None):
        """
        state_seq : (batch, seq_len, state_dim)
            A window of recent S_t vectors (Section 4 of the README) —
            e.g. the last 32 scheduling decisions for this thread.
        hidden : optional (h_0, c_0) — pass the previous call's returned
            hidden state here during LIVE inference so the LSTM streams
            across calls instead of re-consuming the whole history each
            scheduling tick.

        Returns
        -------
        h_t    : (batch, hidden_dim)  representation at the final timestep
        hidden : (h_n, c_n)           carry this into the next forward() call
        """
        out, hidden = self.lstm(state_seq, hidden)
        h_t = self.norm(out[:, -1, :])
        return h_t, hidden
