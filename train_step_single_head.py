import torch
from losses import ppo_clip_loss, value_loss, ppo_total_loss

def single_head_update_step(model, optimizer, batch,
                           clip_eps: float = 0.2,
                           vf_coef: float = 0.5,
                           entropy_coef: float = 0.01,
                           max_grad_norm: float = 0.5):
    # Enforce minimum entropy coefficient to prevent exploration collapse
    entropy_coef = max(0.01, entropy_coef)
    
    # Forward pass: Single Head strictly reads from the backbone
    h_t, _ = model(batch["state_seq"])
    
    # We pass an empty tensor to bypass burst_feat in PPOPolicyHead concatenation
    empty_burst = torch.empty((h_t.shape[0], 0), device=h_t.device)
    new_log_probs, entropy, new_values = model.head_b.evaluate_actions(
        h_t, empty_burst, batch["actions"]
    )

    # --- Head B: PPO loss ---
    advantages = batch["advantages"]
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    
    # Normalize returns functionally to maintain Critic variance targets and scaling
    returns = batch["returns"]
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    policy_loss = ppo_clip_loss(new_log_probs, batch["old_log_probs"], advantages, clip_eps)
    vf_loss = value_loss(new_values, returns, batch["old_values"], clip_eps)
    
    # As requested: Total Loss = Policy Loss + (vf_coef * Value Loss) - (entropy_coef * Entropy)
    total_loss = ppo_total_loss(policy_loss, vf_loss, entropy, vf_coef, entropy_coef)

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
        "aux_loss (pinball)": 0.0, # Purposely zeroed for ablation comparison
        "total_loss": total_loss.item(),
        "approx_kl": approx_kl,
        "clip_fraction": clip_fraction,
        "explained_variance": explained_variance,
    }
