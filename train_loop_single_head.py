import torch
import numpy as np
from losses import compute_gae
from train_step_single_head import single_head_update_step

def collect_rollout(envs, model, rollout_steps=200, device="cpu"):
    """
    Simulate the agent interacting with multiple environments (vectorized) for `rollout_steps`.
    `envs` is a list of N MockSchedulerEnv instances.
    """
    num_envs = len(envs)
    
    # Storage arrays will have dimension (rollout_steps, num_envs, ...)
    state_seqs = []
    actions = []
    log_probs = []
    values = []
    rewards = []
    dones = []
    true_bursts = []
    
    # Initialize all envs
    current_states = [env.reset() for env in envs]
    
    for _ in range(rollout_steps):
        # Stack environments' states: shape (num_envs, seq_len, state_dim)
        state_tensor = torch.stack(current_states).to(device)
        
        # Batched forward pass without carrying hidden state
        with torch.no_grad():
            action_batch, log_prob_batch, value_batch, predicted_burst_batch, hidden = model.act(state_tensor, hidden=None)
            
        action_np = action_batch.cpu().numpy()
        
        next_states = []
        step_rewards = []
        step_dones = []
        step_bursts = []
        step_gates = []
        step_eval_waits = []
        step_eval_ctxs = []
        
        for i, env in enumerate(envs):
            next_state, reward, done, true_burst, info = env.step(action_np[i])
            if done:
                next_state = env.reset()
            next_states.append(next_state)
            step_rewards.append(reward)
            step_dones.append(1.0 if done else 0.0)
            step_bursts.append(true_burst)
            
            step_gates.append(1.0 if info.get("gate_passed", True) else 0.0)
            step_eval_waits.append(info.get("wait_time", 0.0))
            step_eval_ctxs.append(info.get("ctx_switches", 0.0))
            
        state_seqs.append(state_tensor.cpu()) # Store CPU copy for processing
        actions.append(action_batch.cpu())
        log_probs.append(log_prob_batch.cpu())
        values.append(value_batch.cpu())
        rewards.append(torch.tensor(step_rewards, dtype=torch.float32))
        dones.append(torch.tensor(step_dones, dtype=torch.float32))
        true_bursts.append(torch.tensor(step_bursts, dtype=torch.float32))
        
        # We can store metrics globally for the rollout batch
        if not hasattr(collect_rollout, "gates"): collect_rollout.gates = []
        if not hasattr(collect_rollout, "waits"): collect_rollout.waits = []
        if not hasattr(collect_rollout, "ctxs"): collect_rollout.ctxs = []
        
        collect_rollout.gates.extend(step_gates)
        collect_rollout.waits.extend(step_eval_waits)
        collect_rollout.ctxs.extend(step_eval_ctxs)
        
        current_states = next_states
        
    # Bootstrap value for the last state
    state_tensor = torch.stack(current_states).to(device)
    with torch.no_grad():
        _, _, next_value_batch, _, _ = model.act(state_tensor, hidden=None)
    values.append(next_value_batch.cpu())
    
    # Calculate GAE per environment
    rewards_t = torch.stack(rewards) # (T, N)
    dones_t = torch.stack(dones)     # (T, N)
    values_t = torch.stack(values)   # (T+1, N)
    
    advantages_list = []
    returns_list = []
    for n in range(num_envs):
        r_n = rewards_t[:, n]
        d_n = dones_t[:, n]
        v_n = values_t[:, n]
        adv_n, ret_n = compute_gae(r_n, v_n, d_n)
        advantages_list.append(adv_n)
        returns_list.append(ret_n)
        
    advantages_t = torch.stack(advantages_list, dim=1) # (T, N)
    returns_t = torch.stack(returns_list, dim=1)       # (T, N)
    
    # Flatten the (T, N, ...) tensors to (T*N, ...)
    def flatten(list_of_tensors):
        return torch.stack(list_of_tensors).view(-1, *list_of_tensors[0].shape[1:])
        
    batch = {
        "state_seq": flatten(state_seqs),
        "actions": flatten(actions),
        "old_log_probs": flatten(log_probs),
        "old_values": values_t[:-1].flatten(),
        "rewards": rewards_t.flatten(),
        "dones": dones_t.flatten(),
        "true_bursts": flatten(true_bursts),
        "advantages": advantages_t.flatten(),
        "returns": returns_t.flatten(),
        # Track satisficing metrics
        "eval_gate_pass_rate": np.mean(collect_rollout.gates) if hasattr(collect_rollout, 'gates') and collect_rollout.gates else 1.0,
        "eval_wait_time": np.mean(collect_rollout.waits) if hasattr(collect_rollout, 'waits') and collect_rollout.waits else 0.0,
        "eval_ctx_switches": np.mean(collect_rollout.ctxs) if hasattr(collect_rollout, 'ctxs') and collect_rollout.ctxs else 0.0
    }
    
    # Clear arrays for next call
    collect_rollout.gates = []
    collect_rollout.waits = []
    collect_rollout.ctxs = []
    
    return batch


def ppo_epoch(model, optimizer, batch, batch_size=32, epochs=4, device="cpu"):
    """
    Optimize the dual-head network over K epochs using minibatches.
    """
    dataset_size = len(batch["actions"])
    epoch_stats = []
    
    # Iterate for K epochs
    for _ in range(epochs):
        indices = np.random.permutation(dataset_size)
        
        for start_idx in range(0, dataset_size, batch_size):
            end_idx = min(start_idx + batch_size, dataset_size)
            mb_inds = indices[start_idx:end_idx]
            
            # Slice rollout memory and move to device
            mb = {
                "state_seq": batch["state_seq"][mb_inds].to(device),
                "actions": batch["actions"][mb_inds].to(device),
                "old_log_probs": batch["old_log_probs"][mb_inds].to(device),
                "old_values": batch["old_values"][mb_inds].to(device),
                "advantages": batch["advantages"][mb_inds].to(device),
                "returns": batch["returns"][mb_inds].to(device),
                "true_bursts": batch["true_bursts"][mb_inds].to(device),
            }
            
            # Call the single train step
            stats = single_head_update_step(model, optimizer, mb)
            epoch_stats.append(stats)
            
    avg_stats = {}
    if epoch_stats:
        for key in epoch_stats[0].keys():
            avg_stats[key] = sum(s[key] for s in epoch_stats) / len(epoch_stats)
            
    return avg_stats
