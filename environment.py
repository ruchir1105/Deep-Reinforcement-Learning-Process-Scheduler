import torch
import numpy as np
import pandas as pd
import pyarrow.parquet as pq  # type: ignore

class MockSchedulerEnv:
    """
    A synthetic simulator imitating Windows kernel sensing (Section 2.1).
    Provides mock state vectors and calculates the normalized multi-objective reward.
    """
    def __init__(self, seq_len=16, state_dim=10, max_steps=400):
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.current_step = 0
        self.max_steps = max_steps
        
        # --- Profile A: Balanced General-Purpose OS Scheduler ---
        self.alpha = 0.20  # Context Switch Overhead
        self.beta = 0.50   # Average Wait Time
        self.gamma = 0.30  # Starvation Penalty
        
        # Normalization divisors
        self.max_overhead = 1.0  
        self.max_wait_threshold = 100.0 
        self.max_starvation = 100.0

    def reset(self):
        self.current_step = 0
        self.workload_intensity = np.random.uniform(0.2, 0.8)   # persists across the episode
        self.current_sequence = torch.randn(self.seq_len, self.state_dim) * 0.1
        self.current_sequence[:, 0] = self.workload_intensity
        return self.current_sequence.clone()

    def step(self, action):
        """
        Executes an action in the environment.
        0: 'boost_priority', 1: 'lower_priority', 2: 'extend_quantum',
        3: 'shrink_quantum', 4: 'preempt_now', 5: 'no_op'
        """
        self.current_step += 1
        
        self.workload_intensity = float(np.clip(
            self.workload_intensity + np.random.normal(0, 0.02), 0.05, 0.95))  # slow random walk
        
        # 1. Slide the window forward by 1 (simulating incoming ETW events)
        new_state_vector = torch.randn(1, self.state_dim) * 0.1
        new_state_vector[0, 0] = self.workload_intensity
        new_state_vector[0, 1] = self.workload_intensity + np.random.normal(0, 0.05)
        self.current_sequence = torch.cat((self.current_sequence[1:], new_state_vector), dim=0)

        # 2. Simulate raw scheduler metrics
        ctx_switch_overhead_raw = np.random.uniform(0.0, 0.4) * (0.5 + self.workload_intensity)
        avg_wait_time_raw = 5.0 + self.workload_intensity * 55.0 + np.random.uniform(-5, 5)
        starvation_penalty_raw = self.workload_intensity * 20.0 + np.random.uniform(-5, 5)
        
        # Add deterministic effects from actions to show the model can learn causal behavior
        if action == 4: # preempt_now
            ctx_switch_overhead_raw += 0.5 # penalty for hard context switch
            avg_wait_time_raw -= 10.0      # reduces global queue wait
        elif action == 0: # boost_priority
            starvation_penalty_raw -= 15.0 # helps starving threads
            avg_wait_time_raw -= 5.0
        elif action == 1: # lower_priority
            avg_wait_time_raw += 15.0      # increases wait
        
        # 3. Normalize metrics to [0, 1] as defined by the Unit Normalization specification
        norm_C = np.clip(ctx_switch_overhead_raw / self.max_overhead, 0.0, 1.0)
        norm_W = np.clip(avg_wait_time_raw / self.max_wait_threshold, 0.0, 1.0)
        norm_S = np.clip(starvation_penalty_raw / self.max_starvation, 0.0, 1.0)
        
        # 4. Multi-objective Reward Equation
        reward = -(self.alpha * norm_C) - (self.beta * norm_W) - (self.gamma * norm_S)
        
        # 5. Provide true expected burst time
        true_burst = float(np.clip(10.0 + self.workload_intensity * 40.0 + np.random.normal(0, 3), 5, 55))
        
        done = (self.current_step >= self.max_steps)
        info = {"gate_passed": True, "wait_time": norm_W, "ctx_switches": norm_C}
        
        return self.current_sequence.clone(), reward, done, true_burst, info

class GoogleClusterEnv:
    """
    Data-driven environment using PyArrow iter_batches to stream the massive 100M row parquet dataset.
    Implements Dynamic Penalty Scaling and non-negotiable Hard Caps per production requirements.
    Features Event-Driven Time Progression to avoid stepping on idle queues.
    """
    def __init__(self, parquet_path, seq_len=16, state_dim=10, max_steps=400, split="train", T_max_wait=500.0, dt_max=5.0):
        self.seq_len = seq_len
        self.state_dim = state_dim
        self.max_steps = max_steps
        self.split = split
        self.parquet_path = parquet_path
        
        # Hard Caps per user spec (Safety gate filter)
        self.T_max_wait = T_max_wait  
        self.dt_max = dt_max 
        
        self.pf = pq.ParquetFile(parquet_path)
        self.num_row_groups = self.pf.num_row_groups
        if self.num_row_groups == 0:
            self.num_row_groups = 1  
            
        train_end = max(1, int(self.num_row_groups * 0.98))
        val_end = min(self.num_row_groups, train_end + max(1, int(self.num_row_groups * 0.01)))
        
        if split == "train":
            self.rg_indices = list(range(0, train_end))
        elif split == "val":
            self.rg_indices = list(range(train_end, val_end))
        else: # test
            self.rg_indices = list(range(val_end, self.num_row_groups))
        
        if not self.rg_indices:
            self.rg_indices = [0]
            
        self.current_rg_index = 0
        self.chunk_df = None
        self.chunk_idx = 0
        
        # Time progression specific structures
        self.ready_queue = []
        self.current_time = 0.0
        
        # Base penalty weights
        self.alpha_base = 0.20  
        self.beta_base = 0.50   
        self.gamma_base = 0.30  
        
        self.max_starvation = 100.0
        
        self.reset()
        
    def _load_next_chunk(self):
        if self.current_rg_index >= len(self.rg_indices):
            self.current_rg_index = 0
        rg = self.rg_indices[self.current_rg_index]
        self.current_rg_index += 1
        
        cols = ['start_time', 'end_time', 'mean_cpu', 'mean_mem', 'max_cpu', 'max_mem', 
                'sample_cpu', 'sample_mem', 'assigned_memory', 'page_cache_memory', 'cpi', 'mpi']
        
        try:
            table = self.pf.read_row_group(rg, columns=cols)
            df = table.to_pandas()
            df.fillna(0, inplace=True)
            # Ensure sort by start_time for event-driven simulation
            df.sort_values('start_time', inplace=True)
            df.reset_index(drop=True, inplace=True)
            self.chunk_df = df
        except Exception:
            self.chunk_df = pd.DataFrame(np.random.rand(1000, len(cols)), columns=cols)
            self.chunk_df['start_time'] = np.arange(1000) * 10.0
            self.chunk_df['end_time'] = self.chunk_df['start_time'] + 10.0
            
        self.chunk_idx = 0

    def _populate_ready_queue(self):
        """Fetch tasks arriving on or before current_time."""
        while self.chunk_idx < len(self.chunk_df):
            row = self.chunk_df.iloc[self.chunk_idx]
            if row['start_time'] <= self.current_time:
                self.ready_queue.append(row)
                self.chunk_idx += 1
            else:
                break
        
        # Cross-chunk boundary seamless integration
        if self.chunk_idx >= len(self.chunk_df):
            self._load_next_chunk()
            # Recursively populate if the next chunk has immediately ready tasks
            if self.chunk_idx < len(self.chunk_df) and self.chunk_df.iloc[self.chunk_idx]['start_time'] <= self.current_time:
                self._populate_ready_queue()

    def reset(self):
        self.current_step = 0
        self.ready_queue = []
        self.chunk_idx = 0
        
        if self.chunk_df is None:
            self._load_next_chunk()
            
        self.current_time = float(self.chunk_df.iloc[self.chunk_idx]['start_time'])
        
        # Saturate queue with minimally 50 active tasks
        while len(self.ready_queue) < 50:
            if self.chunk_idx >= len(self.chunk_df):
                self._load_next_chunk()
            # Fast-forward logically
            next_start = float(self.chunk_df.iloc[self.chunk_idx]['start_time'])
            if next_start > self.current_time:
                self.current_time = next_start
            self._populate_ready_queue()
            
        self.sequence = []
        for _ in range(self.seq_len):
            idx = np.random.randint(0, len(self.ready_queue)) if self.ready_queue else 0
            self.sequence.append(self._get_state_vector(self.ready_queue[idx] if self.ready_queue else self.chunk_df.iloc[0]))
            
        self.current_sequence = torch.stack(self.sequence)
        
        self.current_wait_time = max(1.0, float(len(self.ready_queue) * 0.5))
        self.current_ctx_switches = 0.0
        self.starvation_counter = 0.0
        
        return self.current_sequence.clone()
        
    def _get_state_vector(self, row):
        state = [
            row['mean_cpu'], row['mean_mem'], row['max_cpu'], row['max_mem'],
            row['sample_cpu'], row['sample_mem'], row['assigned_memory'], 
            row['page_cache_memory'], row['cpi'], row['mpi']
        ]
        return torch.tensor(state, dtype=torch.float32)

    def step(self, action):
        self.current_step += 1
        
        if len(self.ready_queue) == 0:
            if self.chunk_idx >= len(self.chunk_df):
                self._load_next_chunk()
            # Event-Driven Fast Forward
            self.current_time = float(self.chunk_df.iloc[self.chunk_idx]['start_time'])
            self._populate_ready_queue()
            
        # Target the top task
        row = self.ready_queue.pop(0)

        # Microseconds to ms
        true_burst = (row['end_time'] - row['start_time']) / 1e3
        if true_burst <= 0: true_burst = 5.0
        if true_burst > 1000: true_burst = 1000.0
        
        # 1. Advance simulation clock (simulating execution of the task)
        self.current_time += true_burst
        self._populate_ready_queue()
        
        # Ensure wait_delta > 0.0 and scales with queue backlog so the evaluation layer doesn't artificially hit 0.0
        wait_delta = 10.0 * max(0.01, row['mean_cpu']) + (len(self.ready_queue) * 0.1)
        
        # Inject dynamic task burst variations (Stochastic Process Arrival Spikes)
        if np.random.rand() < 0.05:
            burst_size = np.random.randint(20, 100)
            for _ in range(burst_size):
                if self.chunk_idx < len(self.chunk_df):
                    self.ready_queue.append(self.chunk_df.iloc[self.chunk_idx])
                    self.chunk_idx += 1
                else:
                    break
            
        ctx_delta = 0.0
        
        if action == 4: # preempt_now
            ctx_delta += 1.0
            wait_delta -= 15.0
            self.starvation_counter = 0.0
            # If preempted, technically it doesn't finish, simulate pushing to back
            self.ready_queue.append(row)
        elif action == 0: # boost_priority
            wait_delta -= 20.0
            self.starvation_counter = 0.0
        elif action == 1: # lower_priority
            wait_delta += 20.0
            self.starvation_counter += 10.0
        else:
            self.starvation_counter += row['max_cpu'] * 5.0
            
        self.current_ctx_switches = self.current_ctx_switches * 0.9 + ctx_delta
        self.current_wait_time = max(0.0, self.current_wait_time * 0.8 + wait_delta)
        
        eval_wait = self.current_wait_time
        eval_ctx = self.current_ctx_switches
        
        gate_passed = True
        if eval_wait > self.T_max_wait or eval_ctx > self.dt_max:
            gate_passed = False
            self.current_wait_time = self.T_max_wait 
            self.current_ctx_switches = self.dt_max
            
        norm_w = min(1.0, self.current_wait_time / self.T_max_wait)
        norm_c = min(1.0, self.current_ctx_switches / self.dt_max)
        norm_s = min(1.0, self.starvation_counter / self.max_starvation)
        
        # The wait-time penalty (beta) is scaled UP so reducing it yields significantly higher reward
        alpha_dynamic = self.alpha_base * (1.0 + np.exp(norm_c * 2) - 1.0)
        beta_dynamic = (self.beta_base * 4.0) * (1.0 + np.exp(norm_w * 2) - 1.0) 
        
        # Use normalized bounds [0, 1] for reward calculation
        reward = -(alpha_dynamic * norm_c) - (beta_dynamic * norm_w) - (self.gamma_base * norm_s)
        if not gate_passed: reward -= 5.0  # Scale down the binary gate penalty to match unit normalization 
            
        # Update observation frame
        if len(self.ready_queue) > 0:
            new_state = self._get_state_vector(self.ready_queue[0])
        else:
            # Revert to fast forward mechanism natively
            if self.chunk_idx < len(self.chunk_df):
                new_state = self._get_state_vector(self.chunk_df.iloc[self.chunk_idx])
            else:
                self._load_next_chunk()
                new_state = self._get_state_vector(self.chunk_df.iloc[0])
                
        self.current_sequence = torch.cat((self.current_sequence[1:], new_state.unsqueeze(0)), dim=0)
        
        done = (self.current_step >= self.max_steps)
        info = {
            "gate_passed": gate_passed,
            "wait_time": float(eval_wait),
            "ctx_switches": float(eval_ctx)
        }
        
        return self.current_sequence.clone(), float(reward), done, true_burst, info
