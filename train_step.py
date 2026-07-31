"""
One optimizer step for the dual-head network, given one minibatch
sampled from a rollout collected against the trace-replay simulator
(Roadmap item 1 in the README — not built yet, this is what feeds it).

Expected `batch` dict (all tensors, batch-first):
    state_seq     : (B, seq_len, state_dim)  window of S_t vectors
    actions       : (B,)         action indices actually taken during rollout
    old_log_probs : (B,)         log pi_old(a|s), stored at rollout time
    old_values    : (B,)         V_old(s), stored at rollout time
    advantages    : (B,)         from compute_gae, already normalized (see below)
    returns       : (B,)         from compute_gae
    true_bursts   : (B,)         ground-truth burst time from the trace
                                  (this is the label for Head A — it's known
                                  after the fact, from the trace, even though
                                  Head A only sees history *before* the decision)
"""

import torch

from losses import ppo_clip_loss, value_loss, ppo_total_loss
from head_a import pinball_loss


def dual_head_update_step(model, optimizer, batch,
                           clip_eps: float = 0.2,
                           vf_coef: float = 0.5,
                           entropy_coef: float = 0.01,
                           aux_coef: float = 1.0,
                           pinball_tau: float = 0.7,
                           max_grad_norm: float = 0.5):
    # --- Entropy Regularization Floor ---
    # Enforce minimum entropy coefficient to prevent exploration collapse
    entropy_coef = max(0.01, entropy_coef)
    
    # --- forward pass through the shared trunk + both heads ---
    h_t, predicted_burst, _ = model(batch["state_seq"])
    new_log_probs, entropy, new_values = model.head_b.evaluate_actions(
        h_t, predicted_burst, batch["actions"]
    )

    # --- Head B: PPO loss ---
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    # Normalize returns functionally to maintain Critic variance targets and scaling
    returns = batch["returns"]
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    policy_loss = ppo_clip_loss(new_log_probs, batch["old_log_probs"], advantages, clip_eps)
    vf_loss = value_loss(new_values, returns, batch["old_values"], clip_eps)
    rl_loss = ppo_total_loss(policy_loss, vf_loss, entropy, vf_coef, entropy_coef)

    # --- Head A: asymmetric supervised loss ---
    aux_loss = pinball_loss(batch["true_bursts"], predicted_burst.squeeze(-1), pinball_tau)

    # --- combined dual-head objective ---
    total_loss = rl_loss + aux_coef * aux_loss

    optimizer.zero_grad()
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()

    # --- calculate tracking metrics ---
    with torch.no_grad():
        log_ratio = new_log_probs - batch["old_log_probs"]
        approx_kl = (-log_ratio).mean().item()
        clip_fraction = (torch.exp(log_ratio).sub(1.0).abs() > clip_eps).float().mean().item()
        explained_variance = (1 - (returns - new_values).var() / (returns.var() + 1e-8)).item()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss": vf_loss.item(),
        "entropy": entropy.mean().item(),
        "aux_loss (pinball)": aux_loss.item(),
        "total_loss": total_loss.item(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "explained_variance": explained_variance,
    }
