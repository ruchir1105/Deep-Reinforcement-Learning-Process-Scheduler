"""
Head B — PPO actor-critic policy (Section 7 & 12 of the README).

This is the patent-relevant coupling: Head B's input is the shared
encoder's h_t CONCATENATED with Head A's predicted burst time. That
concatenation — not just a shared trunk — is what turns this into a
genuine prediction-gated control loop rather than generic multi-task
learning.

Design decision worth flagging for your ablation study:
`detach_burst_input` controls whether gradients from Head B's RL loss
are allowed to flow back through Head A's regression head.
  - detach=True  (default): Head A is only ever trained by its own
    pinball loss. Head B just consumes its (frozen-for-this-purpose)
    prediction as a feature. Safer, more stable — RL noise can't
    corrupt Head A's calibration.
  - detach=False: fully end-to-end, Head A's weights are also nudged
    by the RL objective. More "coupled," but riskier to train. This
    is a good knob to sweep in your dual-head vs single-head ablation.
"""

import torch
import torch.nn as nn
from torch.distributions import Categorical


class PPOPolicyHead(nn.Module):
    ACTIONS = [
        "boost_priority", "lower_priority", "extend_quantum",
        "shrink_quantum", "preempt_now", "no_op",
    ]

    def __init__(self, hidden_dim: int, burst_feat_dim: int = 1, mlp_hidden: int = 64):
        super().__init__()
        in_dim = hidden_dim + burst_feat_dim
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.Tanh(),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.Tanh(),
        )
        self.actor_head = nn.Linear(mlp_hidden, len(self.ACTIONS))
        self.critic_head = nn.Linear(mlp_hidden, 1)

    def forward(self, h_t: torch.Tensor, predicted_burst: torch.Tensor,
                detach_burst_input: bool = True):
        burst_feat = predicted_burst.detach() if detach_burst_input else predicted_burst
        x = torch.cat([h_t, burst_feat], dim=-1)
        z = self.trunk(x)
        logits = self.actor_head(z)
        value = self.critic_head(z).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act(self, h_t, predicted_burst):
        """Rollout-time action sampling. Returns action, log_prob, value (all detached)."""
        logits, value = self.forward(h_t, predicted_burst)
        dist = Categorical(logits=logits)
        action = dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value

    def evaluate_actions(self, h_t, predicted_burst, actions):
        """
        Update-time pass — WITH gradients. Recomputes log-probs, entropy,
        and value for actions that were actually taken during rollout,
        under the *current* (not rollout-time) policy parameters.
        """
        logits, value = self.forward(h_t, predicted_burst)
        dist = Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, entropy, value
