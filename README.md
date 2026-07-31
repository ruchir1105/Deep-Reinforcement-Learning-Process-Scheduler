# DRL-Driven Dynamic Process Scheduler & CPU Cache Prefetcher

![Architecture Status](https://img.shields.io/badge/Architecture-Dual--Head%20PPO-blue)
![Platform](https://img.shields.io/badge/Platform-Windows%20Kernel-lightgrey)
![Status](https://img.shields.io/badge/Status-Offline%20Training%20Pipeline%20Active-brightgreen)

A dual-head deep learning system for Windows that learns to make process scheduling decisions, benchmarked against classical schedulers (CFS, Round Robin, FCFS) and the stock Windows scheduler.

## 1. Problem Statement
Classical OS schedulers (CFS, Round Robin, FCFS, Windows' own scheduler) use fixed, hand-tuned rules to decide which thread runs next. They don't learn from a process's actual historical behavior. 

This project replaces that fixed policy with a learned one: a neural network observes real-time thread/process telemetry and issues scheduling decisions (priority boosts, quantum adjustments, preemption) aimed at minimizing wait time and context-switch overhead, without violating hard safety invariants.

## 2. System Architecture

### 2.1 Live Inference Pipeline (runs on Windows)
```text
Windows kernel sensors (ETW events + memory/page-fault proxies)
              |
              v
   Feature extraction service  ---->  builds state vector S_t
              |
              v
        Dual-head agent network
   +-----------------------------+
   |  Head A: burst predictor    |----> predicted burst time --+
   |  (LSTM regression)          |                             |
   +-----------------------------+                             v
   |  Head B: RL policy (PPO)    |  <--------------------------+
   +-----------------------------+
              |
              v
   Deterministic safety guard (invariant checks, hard cap)
              |
              v
        Action layer (Windows scheduler APIs)
              |
              v
   Windows kernel <---- (loop: new state observed next switch)
```

### 2.2 Offline Training & Evaluation Pipeline
We evaluate using two separate baseline comparisons — never conflate them:
1. **Offline:** dual-head agent vs. simulated CFS/RR/FCFS, on the same cluster-trace dev/test split.
2. **Live:** dual-head agent vs. unmodified stock Windows scheduler, computed against synthetic workload stress sets.

## 3. The Dual-Head Network & Ablation

The core model is a shared-trunk, dual-head architecture built on auxiliary task learning:
- **Shared encoder:** an LSTM ingests the recent history of state vectors.
- **Head A (Burst-Time Predictor):** a regression head trained with an asymmetric Pinball Loss (penalizing underestimation harder than overestimation).
- **Head B (RL policy, PPO):** an actor-critic head that consumes both the shared encoder's representation and Head A's burst prediction to execute an Action.

### Single-Head Ablation Baseline
Included is an explicit Ablation baseline (`single_head_network.py` / `train_single_head.py`) that strictly removes Head A while preserving mathematically identical hidden dimensions in Head B. This proves empirical justification for the Dual-Head coupling mechanism against native single-head PPO execution.

## 4. Multi-Objective Reward Function

```math
Reward = -( α * context_switch_overhead + β * avg_wait_time + γ * starvation_penalty )
```
- **Orthogonal Weighting:** Parameters α, β, and γ scale dynamically based on strict normalization windows.
- **Safety Fallback:** Absolute hard-caps (`T_max_wait`, `dt_max_ctx_switches`) gate the reward function asynchronously and forcefully eject failing executions to absolute maximum penalties.

## 5. Execution Flags & Commands

### Running Dual-Head Primary Pipeline:
```bash
python main.py \
    --use_google_cluster \
    --parquet_path "Dataset Google/google_cluster_2019_100gb_sample.parquet" \
    --iterations 1000 \
    --num_envs 16 \
    --rollout_steps 200 \
    --batch_size 128 \
    --epochs 10 \
    --learning_rate 3e-4 \
    --clip_eps 0.2 \
    --vf_coef 0.5 \
    --entropy_coef 0.01 \
    --t_max_wait 500.0 \
    --dt_max 5.0
```

### Running Single-Head Ablation Baseline:
```bash
python train_single_head.py \
    [... Use the exact same hyperparameters ...]
```

## 6. Logs & Persistent Database

The metrics (Average Reward, Entropy, Expl. Variance, Aux Loss) are securely written out structurally at the end of every epoch into a local SQLite database: `training_metrics.sqlite`. Data from both `main.py` and `train_single_head.py` safely isolate side-by-side using the `run_type` key, allowing seamless graphing via pandas:
```python
import pandas as pd, sqlite3
pd.read_sql("SELECT * FROM training_logs", sqlite3.connect("training_metrics.sqlite"))
```
Model `.pt` blocks will routinely dump into both `/checkpoints/` and `/saved_models/` depending on your execution environment.
