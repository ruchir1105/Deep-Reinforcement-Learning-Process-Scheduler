"""
Head A — burst-time predictor (regression).

Algorithm
---------
1. Take h_t from the shared encoder (summarizes recent thread behavior).
2. Regress a single scalar: predicted remaining burst time (ms).
3. Train with an ASYMMETRIC (pinball / quantile) loss, tau > 0.5, so
   underestimating burst time is penalized harder than overestimating.
   This is not cosmetic — it's the safety property Section 9 of the
   README depends on: Head A should err toward "this thread will run
   a bit longer than it really will," never the reverse, because
   Head B's preemption decisions are gated on this number.
4. Softplus on the output enforces burst_time >= 0.
"""

import torch
import torch.nn as nn


class BurstPredictorHead(nn.Module):
    def __init__(self, hidden_dim: int, mlp_hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.ReLU(),
            nn.Linear(mlp_hidden, mlp_hidden // 2),
            nn.ReLU(),
            nn.Linear(mlp_hidden // 2, 1),
            nn.Softplus(),
        )

    def forward(self, h_t: torch.Tensor) -> torch.Tensor:
        """h_t: (batch, hidden_dim) -> predicted_burst: (batch, 1), in ms."""
        return self.net(h_t)


def pinball_loss(y_true: torch.Tensor, y_pred: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
    """
    Asymmetric quantile loss.

    y_true, y_pred : (batch,) or (batch, 1) — squeeze before calling if needed.
    tau : quantile level. tau > 0.5 makes the loss steeper on the
        underestimation side (y_true > y_pred), so the model is pushed
        to predict the tau-th quantile of the burst-time distribution
        rather than its mean — i.e. it learns to lean long on purpose.

    L(y, yhat) = max( tau * (y - yhat), (tau - 1) * (y - yhat) )
    """
    diff = y_true - y_pred
    return torch.mean(torch.maximum(tau * diff, (tau - 1) * diff))
