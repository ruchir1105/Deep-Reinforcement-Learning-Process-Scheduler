import torch
import torch.nn as nn
from shared_encoder import SharedEncoder
from head_b import PPOPolicyHead

def init_weights(m):
    if isinstance(m, nn.Linear):
        # Orthogonal init for hidden layers
        nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain('relu'))
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)

class SingleHeadScheduler(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 128,
                 encoder_layers: int = 2, mlp_hidden: int = 64):
        super().__init__()
        self.encoder = SharedEncoder(state_dim, hidden_dim, encoder_layers)
        
        # burst_feat_dim = 0 to completely disable the auxiliary head pathway
        self.head_b = PPOPolicyHead(hidden_dim, burst_feat_dim=0, mlp_hidden=mlp_hidden)
        
        # Apply orthogonal initialization to all linear layers
        self.apply(init_weights)
        
        # Explicit gains for final policy and value output layers
        nn.init.orthogonal_(self.head_b.actor_head.weight, gain=0.01) # Small initial policy logits
        nn.init.orthogonal_(self.head_b.critic_head.weight, gain=1.0)

    def forward(self, state_seq: torch.Tensor, hidden=None):
        """Standard pass. Evaluates only the PPO head."""
        h_t, hidden = self.encoder(state_seq, hidden)
        return h_t, hidden

    @torch.no_grad()
    def act(self, state_seq: torch.Tensor, hidden=None):
        """Single-step rollout call: encoder -> Head B -> sampled action."""
        h_t, hidden = self.forward(state_seq, hidden)
        
        # Pass empty tensor for predicted_burst since burst_feat_dim=0
        empty_burst = torch.empty((h_t.shape[0], 0), device=h_t.device)
        action, log_prob, value = self.head_b.act(h_t, empty_burst)
        
        # We return the empty tensor to maintain pipeline shape compatibility
        return action, log_prob, value, empty_burst, hidden
