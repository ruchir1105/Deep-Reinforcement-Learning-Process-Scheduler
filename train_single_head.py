import torch
import torch.optim as optim
from torch.optim.lr_scheduler import LinearLR
import argparse
import sys
import os
from single_head_network import SingleHeadScheduler
from environment import MockSchedulerEnv, GoogleClusterEnv
from train_loop_single_head import collect_rollout, ppo_epoch
from db_logger import SQLiteLogger

def main():
    parser = argparse.ArgumentParser(description="Vectorized DRL Process Scheduler Pipeline")
    
    # Environment arguments
    parser.add_argument("--use_google_cluster", action="store_true", help="Use Google Cluster Dataset")
    parser.add_argument("--parquet_path", type=str, default="Dataset Google/google_cluster_2019_100gb_sample.parquet", help="Path to parquet dataset")
    parser.add_argument("--num_envs", type=int, default=8, help="Number of vectorized environments")
    
    # PPO/Hyperparameters per user specs matrix
    parser.add_argument("--rollout_steps", type=int, default=25, help="Steps per env per rollout")
    parser.add_argument("--iterations", type=int, default=40, help="Training iterations")
    parser.add_argument("--batch_size", type=int, default=32, help="Minibatch size for PPO epoch")
    parser.add_argument("--epochs", type=int, default=4, help="PPO Optimization Epochs")
    parser.add_argument("--learning_rate", type=float, default=3e-4, help="Adam LR")
    
    # Dynamic Loss tracking
    parser.add_argument("--clip_eps", type=float, default=0.2, help="PPO clipping epsilon")
    parser.add_argument("--vf_coef", type=float, default=0.5, help="Value Loss Coef")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy Coef")
    parser.add_argument("--aux_coef", type=float, default=0.1, help="Pinball Aux Loss Coef")
    parser.add_argument("--pinball_tau", type=float, default=0.7, help="Pinball Tau (quantile)")
    
    # Safety Gates limits
    parser.add_argument("--t_max_wait", type=float, default=500.0, help="Hard Cap: max wait time (ms)")
    parser.add_argument("--dt_max", type=float, default=5.0, help="Hard Cap: max Ctx switches per sec")
    
    args = parser.parse_args()

    print("--------------------------------------------------")
    print("Initializing Vectorized DRL Process Scheduler Pipeline...")
    
    # Device scaling
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Hyperparameters
    STATE_DIM = 10
    SEQ_LEN = 16
    HIDDEN_DIM = 64
    MLP_HIDDEN = 32
    
    # 2. Pipeline Initialization
    base_dir = os.path.dirname(os.path.abspath(__file__))
    abs_parquet_path = os.path.join(base_dir, args.parquet_path) if not os.path.isabs(args.parquet_path) else args.parquet_path
    
    if args.use_google_cluster:
        print(f"Loading Google Cluster Parquet: {abs_parquet_path}")
        envs = [GoogleClusterEnv(
            parquet_path=abs_parquet_path,
            seq_len=SEQ_LEN, state_dim=STATE_DIM, 
            split="train", T_max_wait=args.t_max_wait, dt_max=args.dt_max
        ) for _ in range(args.num_envs)]
    else:
        print("Loading Synthetic MockSchedulerEnv")
        envs = [MockSchedulerEnv(seq_len=SEQ_LEN, state_dim=STATE_DIM) for _ in range(args.num_envs)]
        
    model = SingleHeadScheduler(state_dim=STATE_DIM, hidden_dim=HIDDEN_DIM, mlp_hidden=MLP_HIDDEN).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    
    
    # Learning Rate Annealing Simulator
    scheduler = LinearLR(optimizer, start_factor=1.0, end_factor=0.05, total_iters=args.iterations)
    
    # Initialize Database Logger
    db = SQLiteLogger()
    
    print("\nStarting Training Loop...")
    
    # 3. Main Loop
    for iteration in range(1, args.iterations + 1):
        # Phase 1: Vectorized Rollout (Collect)
        batch = collect_rollout(envs, model, rollout_steps=args.rollout_steps, device=device)
        
        avg_reward = batch["rewards"].mean().item()
        
        gate_pass_rate = batch.get("eval_gate_pass_rate", 1.0)
        eval_wait_time = batch.get("eval_wait_time", 0.0)
        eval_ctx_switches = batch.get("eval_ctx_switches", 0.0)
        
        # Phase 2: PPO Minibatch Updates (Train)
        stats = ppo_epoch(model, optimizer, batch, batch_size=args.batch_size, epochs=args.epochs, device=device)
        
        # 4. Logging extended stats
        print(f"\n--- Iteration {iteration:02d}/{args.iterations} ---")
        print(f"Average Reward:          {avg_reward:.4f}")
        print(f"Entropy:                 {stats.get('entropy', 0):.4f}")
        print(f"Head A Aux Loss:         {stats.get('aux_loss (pinball)', 0):.4f}")
        print(f"Head B Policy Loss:      {stats.get('policy_loss', 0):.4f}")
        print(f"Head B Value Loss:       {stats.get('value_loss', 0):.4f}")
        print(f"Approx KL Divergence:    {stats.get('approx_kl', 0):.4f}")
        print(f"Clip Fraction:           {stats.get('clip_fraction', 0):.4f}")
        print(f"Critic Expl. Variance:   {stats.get('explained_variance', 0):.4f}")
        print(f"--- Satisficing Gates (Eval Baseline) ---")
        print(f"Gate Pass Rate:          {gate_pass_rate*100.0:.2f}%")
        print(f"Avg Wait Time(ms):       {eval_wait_time:.3f} / {args.t_max_wait}")
        print(f"Avg Ctx Switches/s:      {eval_ctx_switches:.3f} / {args.dt_max}")
        
        # Write exact metrics directly to SQLite
        try:
            db_data = {
                'avg_reward': avg_reward,
                'entropy': stats.get('entropy', 0),
                'aux_loss': stats.get('aux_loss (pinball)', 0),
                'policy_loss': stats.get('policy_loss', 0),
                'value_loss': stats.get('value_loss', 0),
                'approx_kl': stats.get('approx_kl', 0),
                'clip_fraction': stats.get('clip_fraction', 0),
                'explained_variance': stats.get('explained_variance', 0),
                'gate_pass_rate': gate_pass_rate,
                'eval_wait_time': eval_wait_time,
                'eval_ctx_switches': eval_ctx_switches
            }
            db.log_iteration(iteration, 'single_head', db_data)
        except Exception as e:
            print(f"Database logging failed: {e}")
        
        # Intermediate Checkpointing
        if iteration % 100 == 0:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            chk_dir = os.path.join(base_dir, "Single_Head Saved_models", "checkpoints")
            os.makedirs(chk_dir, exist_ok=True)
            chk_path = os.path.join(chk_dir, f"scheduler_iter_{iteration}.pt")
            
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
            }, chk_path)
            print(f"[*] Intermediate checkpoint successfully saved to: {chk_path}")
            
        scheduler.step() # Decay learning rate smoothly at each iteration

    print("\nTraining Pipeline Completed Successfully.")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    final_dir = os.path.join(base_dir, "Single_Head Saved_models")
    os.makedirs(final_dir, exist_ok=True)
    checkpoint_path = os.path.join(final_dir, "drl_scheduler_final.pt")
    
    torch.save({
        'iteration': args.iterations,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, checkpoint_path)
    print(f"\n Success! Model checkpoint successfully saved to: {checkpoint_path}")

if __name__ == "__main__":
    main()
