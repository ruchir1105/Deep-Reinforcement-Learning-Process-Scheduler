import torch
from dual_head_network import DualHeadScheduler
from train_step import dual_head_update_step
from losses import compute_gae

torch.manual_seed(0)

STATE_DIM = 10
SEQ_LEN = 16
BATCH = 32

model = DualHeadScheduler(state_dim=STATE_DIM, hidden_dim=64, mlp_hidden=32)
optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)

# --- 1. fake a rollout-time forward pass (act()) ---
dummy_seq = torch.randn(4, SEQ_LEN, STATE_DIM)
action, log_prob, value, predicted_burst, hidden = model.act(dummy_seq)
print("act() ok -> action:", action.shape, "log_prob:", log_prob.shape,
      "value:", value.shape, "predicted_burst:", predicted_burst.shape)

# --- 2. fake GAE over a length-20 trajectory ---
rewards = torch.randn(20)
values = torch.randn(21)   # includes bootstrap value
dones = torch.zeros(20)
advantages, returns = compute_gae(rewards, values, dones)
print("compute_gae ok -> advantages:", advantages.shape, "returns:", returns.shape)

# --- 3. fake a training minibatch and run one full update step ---
batch = {
    "state_seq": torch.randn(BATCH, SEQ_LEN, STATE_DIM),
    "actions": torch.randint(0, 6, (BATCH,)),
    "old_log_probs": torch.randn(BATCH) * 0.1,
    "old_values": torch.randn(BATCH),
    "advantages": torch.randn(BATCH),
    "returns": torch.randn(BATCH),
    "true_bursts": torch.rand(BATCH) * 50.0,  # ms
}

stats_before = dual_head_update_step(model, optimizer, batch)
print("dual_head_update_step ok ->", stats_before)

# check gradients actually reached the shared encoder (not just Head B)
encoder_grad_norm = sum(p.grad.norm().item() for p in model.encoder.parameters() if p.grad is not None)
head_a_grad_norm = sum(p.grad.norm().item() for p in model.head_a.parameters() if p.grad is not None)
print(f"encoder grad norm: {encoder_grad_norm:.4f}, head_a grad norm: {head_a_grad_norm:.4f}")
assert encoder_grad_norm > 0, "shared encoder got no gradient!"
assert head_a_grad_norm > 0, "Head A got no gradient!"

print("\nALL SMOKE TESTS PASSED")
