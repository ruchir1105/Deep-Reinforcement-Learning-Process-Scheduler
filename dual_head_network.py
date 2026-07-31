"""
DualHeadScheduler — glues the shared encoder to both heads.

    state_seq
        |
        v
  [SharedEncoder]  --------------------------+
        | h_t                                 |
        v                                     |
  [Head A: BurstPredictorHead]                |
        | predicted_burst                     |
        v                                     v
  [Head B: PPOPolicyHead]  <-- concat(h_t, predicted_burst)
        |
        v
  action logits, value
"""

import torch
import torch.nn as nn

from shared_encoder import SharedEncoder
from head_a import BurstPredictorHead
from head_b import PPOPolicyHead

def init_weights(m):
    if isinstance(m, nn.Linear):
        # Orthogonal init for hidden layers
        nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class DualHeadScheduler(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 128,
                 encoder_layers: int = 2, mlp_hidden: int = 64):
        super().__init__()
        self.encoder = SharedEncoder(state_dim, hidden_dim, encoder_layers)
        self.head_a = BurstPredictorHead(hidden_dim, mlp_hidden)
        self.head_b = PPOPolicyHead(hidden_dim, burst_feat_dim=1, mlp_hidden=mlp_hidden)
        
        # Apply orthogonal initialization to all linear layers
        self.apply(init_weights)
        
        # Explicit gains for final policy and value output layers
        nn.init.orthogonal_(self.head_b.actor_head.weight, gain=0.01) # Small initial policy logits
        nn.init.orthogonal_(self.head_b.critic_head.weight, gain=1.0)

    def forward(self, state_seq: torch.Tensor, hidden=None):
        """Shared pass used by both training paths. Returns h_t, predicted_burst, hidden."""
        h_t, hidden = self.encoder(state_seq, hidden)
        predicted_burst = self.head_a(h_t)
        return h_t, predicted_burst, hidden

    @torch.no_grad()
    def act(self, state_seq: torch.Tensor, hidden=None):
        """Single-step rollout call: encoder -> Head A -> Head B -> sampled action."""
        h_t, predicted_burst, hidden = self.forward(state_seq, hidden)
        action, log_prob, value = self.head_b.act(h_t, predicted_burst)
        return action, log_prob, value, predicted_burst, hidden
