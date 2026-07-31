"""
Loss functions for Head B (PPO) and the auxiliary Head A term.

PPO algorithm, in words (Schulman et al., 2017)
------------------------------------------------
1. Roll out the CURRENT policy for T steps against the trace-replay
   simulator, storing (state, action, log_prob, value, reward, done).
2. Compute advantages with GAE (see compute_gae below) and returns
   (= advantages + values), using the OLD (rollout-time) value function.
3. For K epochs, over minibatches of the rollout:
     a. Recompute log_probs / entropy / values under the CURRENT
        (being-updated) policy — this is evaluate_actions() in head_b.py.
     b. Form the probability ratio r_t = exp(new_log_prob - old_log_prob).
     c. Clipped surrogate objective (ppo_clip_loss below) bounds how far
        a single update can move the policy, which is what makes PPO
        stable enough to use in a non-stationary environment like a
        live scheduler (Section 7 of the README).
     d. Clipped value loss (value_loss below) — same idea, applied to
        the critic, so one batch of noisy returns can't blow up V(s).
     e. Combine policy_loss + vf_coef * value_loss - entropy_coef * entropy
        into one scalar and step the optimizer once.
4. Discard the rollout, go back to step 1 with the newly-updated policy.
"""

import torch


def ppo_clip_loss(new_log_probs: torch.Tensor, old_log_probs: torch.Tensor,
                   advantages: torch.Tensor, clip_eps: float = 0.2, 
                   normalize_advantages: bool = True) -> torch.Tensor:
    """
    L^CLIP(theta) = E[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]

    Returns the NEGATIVE of that expectation (so it can be minimized
    directly by an optimizer, since PPO maximizes L^CLIP).
    """
    if normalize_advantages and advantages.numel() > 1:
        # Standardize advantages to Mean=0, Std=1
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    ratio = torch.exp(new_log_probs - old_log_probs)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    return -torch.mean(torch.min(unclipped, clipped))


import torch.nn.functional as F

def value_loss(new_values: torch.Tensor, returns: torch.Tensor,
               old_values: torch.Tensor = None, clip_eps: float = 0.2) -> torch.Tensor:
    """
    Huber loss (Smooth L1) for value loss to prevent gradient explosion when value spikes.
    PPO2-style CLIPPED value loss otherwise: prevents the critic from
    moving further than clip_eps from its rollout-time estimate.
    """
    if old_values is None:
        return F.smooth_l1_loss(new_values, returns)

    clipped_values = old_values + torch.clamp(new_values - old_values, -clip_eps, clip_eps)
    loss_unclipped = F.smooth_l1_loss(new_values, returns, reduction='none')
    loss_clipped = F.smooth_l1_loss(clipped_values, returns, reduction='none')
    return torch.mean(torch.max(loss_unclipped, loss_clipped))


def ppo_total_loss(policy_loss: torch.Tensor, vf_loss: torch.Tensor, entropy: torch.Tensor,
                    vf_coef: float = 0.5, entropy_coef: float = 0.01) -> torch.Tensor:
    """
    Total Head-B objective = policy loss + vf_coef * value loss
                              - entropy_coef * entropy (bonus, encourages exploration)
    vf_coef and entropy_coef are exactly the kind of independently-tunable
    knobs your "orthogonalization" principle asks for — sweep one, hold
    the other fixed.
    """
    # FIXED: Smooth adaptive scaling without steep gradient cliffs
    current_entropy = torch.mean(entropy)
    if current_entropy < 0.10:
        # Smoothly scale up as entropy drops below 0.10 (maxing out at 5x coeff, e.g. 0.05)
        scale_factor = 1.0 + 4.0 * ((0.10 - current_entropy.item()) / 0.10)
        dynamic_entropy_coef = entropy_coef * scale_factor
    else:
        dynamic_entropy_coef = entropy_coef
        
    return policy_loss + vf_coef * vf_loss - dynamic_entropy_coef * current_entropy


def compute_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                 discount_factor: float = 0.99, lam: float = 0.95):
    """
    Generalized Advantage Estimation.

    rewards, dones : (T,)      per-step reward / episode-end flag
    values         : (T + 1,)  value estimates, INCLUDING one bootstrap
                                value for the state after the last step
    Returns
    -------
    advantages : (T,)
    returns    : (T,)   (= advantages + values[:T], the value-function targets)
    """
    T = rewards.shape[0]
    advantages = torch.zeros(T, dtype=torch.float32, device=rewards.device)
    gae = 0.0
    for t in reversed(range(T)):
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + discount_factor * values[t + 1] * next_nonterminal - values[t]
        gae = delta + discount_factor * lam * next_nonterminal * gae
        advantages[t] = gae
    returns = advantages + values[:T]
    return advantages, returns
