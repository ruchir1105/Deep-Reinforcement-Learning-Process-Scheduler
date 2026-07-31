DRL-Driven Dynamic Process Scheduler & CPU Cache
Prefetcher
A dual-head deep learning system for Windows that learns to make process scheduling
decisions, benchmarked against classical schedulers (CFS, Round Robin, FCFS) and the
stock Windows scheduler.
1. Problem statement
Classical OS schedulers (CFS, Round Robin, FCFS, Windows' own scheduler) use ﬁxed,
hand-tuned rules to decide which thread runs next. They don't learn from a process's actual
historical behavior. This project replaces that ﬁxed policy with a learned one: a neural
network observes real-time thread/process telemetry and issues scheduling decisions
(priority boosts, quantum adjustments, preemption) aimed at minimizing wait time and
context-switch overhead, without violating hard safety invariants.
2. System architecture
2.1 Live inference pipeline (runs on Windows)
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
2.2 Offline training & evaluation pipeline
Two separate baseline comparisons — never conﬂate them:
Offline: dual-head agent vs. simulated CFS/RR/FCFS, on the same cluster-trace
dev/test split.
Live: dual-head agent vs. unmodiﬁed stock Windows scheduler, on the same
synthetic workload (HeavyLoad + DiskSpd).Cluster trace datasets (Google / Alibaba)
              |
              v
      Trace replay simulator
        /              \
       v                v
Baseline schedulers   Agent training
(CFS / RR / FCFS)     (PPO + LSTM dual-head)
       \                /
        v              v
     Evaluation & comparison
   (wait time, macro-F1, weighted error)
3. Tech stack
Layer Choice Notes
Kernel sensingETW (Event Tracing for Windows) via TraceEvent
library
(Microsoft.Diagnostics.Tracing.TraceEvent)Subscribes to
ThreadCSwitch and
ThreadReadyThread
kernel events; low
overhead, no polling
Memory/cache
proxyPSAPI / GetProcessMemoryInfo (Working Set
Delta, Page Fault Rate)Replaces live PMU
access — see Section 6
Scheduling
actionsSetThreadPriority, SetPriorityClass,
SetThreadPriorityBoostDiscrete action space, no
kernel driver required
ML frameworkPyTorch (or TensorFlow) Dual-head network:
LSTM + PPO
RL frameworkStable-Baselines3 (PPO implementation) or custom
PPO loopCustom loop
recommended if you
need to inject Head A's
output into Head B's
state
Simulation
environmentCustom Gym-style environment replaying cluster
tracesNeeded for Phase 1
offline validation
Live
benchmarking
toolsHeavyLoad (CPU stress), DiskSpd (I/O stress) Windows-native,
replaces Linux
sysbench/SPEC CPU
Backend
serviceC# (.NET) for ETW sensing + action layer; Python for
ML training/inference (via IPC or ONNX export)Keep sensing and ML
code decoupled for
testability
Database PostgreSQL or SQLite Stores logged traces,
evaluation runs, ablation
results
Dashboard
(optional)React frontend showing live scheduling decisions and
metricsNot required for core
contribution, useful for
demos
4. State vector (S_t)
Real-time features extracted per scheduling decision:
CPU usage ratio (derived from ETW CSwitch timestamps directly — not a separate
perf-counter poll)
Working Set Delta (memory locality proxy)
Ready-to-run queue time (from ReadyThread event deltas)
I/O priority / ﬁle I/O count (from ETW Kernel-File provider, ﬁltered per-PID)
Thread quantum remaining (from CSwitch event payload)
Cache-intensity category (static lookup from offline PMU proﬁling — see Section 6)
5. Action space
Discrete, not continuous (more stable PPO training):
{ boost_priority, lower_priority, extend_quantum, shrink_quantum, preempt_now, no_op 
}
Mapped to Windows APIs: SetThreadPriority (7 relative levels), SetPriorityClass (6
classes), SetThreadPriorityBoost (enable/disable automatic boost after wait — a genuinely
Windows-speciﬁc action with no direct Linux "nice" equivalent).
6. PMU counter alternative (avoiding live hardware-counter overhead)
Live PMU/MSR access on Windows requires driver-level access and adds real per-decision
overhead. Replacement:
1. Runtime: Working Set Delta + Page Fault Rate (already collected via PSAPI) act as a
cheap proxy for cache-unfriendly behavior.
2. Offline (optional): run Intel PCM once against a ﬁxed benchmark suite to bucket
workload types into cache-intensity categories. Bake this into a static lookup table.
The live system only tags a process by category — it never touches PMU at runtime.
This lets you cite real hardware-counter-derived data in your methodology without
any live cost.
7. The dual-head network — ML algorithm
The core model is a shared-trunk, dual-head architecture built on auxiliary task learning,
a technique where a supervised side-task provides a denser training signal than a sparse RL
reward alone (used in agents like DeepMind's UNREAL).
Shared encoder: an LSTM (or small Transformer) ingests the recent history of state
vectors and produces a shared representation of recent process behavior.
Head A (burst-time predictor): a regression head on top of the shared encoder,
trained with an asymmetric loss (pinball-style, penalizing underestimation harder
than overestimation) to predict how long the current thread will run before it needs to
pause.
Head B (RL policy, PPO): an actor-critic head that consumes both the shared
encoder's representation and Head A's burst-time prediction as an explicit input, and
outputs a scheduling action from the discrete action space above. Feeding Head A's
output explicitly into Head B — not just sharing lower layers — is what makes this a
genuine prediction-gated control loop rather than generic multi-task learning, and it's
the architectural detail your patent claim should center on.
Why PPO: it handles discrete action spaces well, is comparatively stable to train versus
DQN in non-stationary environments (scheduling decisions change the environment
they're being evaluated in), and has strong existing tooling (Stable-Baselines3) to build on
rather than implementing from scratch.
Mandatory ablation: train an identical-capacity single-head baseline (no auxiliary burst-
prediction task) alongside the dual-head version. Report the performance delta. This is
what turns "two heads seemed more novel" into an empirically justiﬁed design choice —
and it's your actual patent-supporting evidence.
8. Reward function
α, β, γ are weights you tune independently (orthogonalization: each should be
adjustable without affecting the others' meaning).
starvation_penalty should scale sharply (e.g. quadratically) once a process's wait
time crosses a threshold — this discourages the agent from ever trading one process's
starvation for average-case gains.
Watch for reward hacking: an agent can learn to minimize avg_wait_time by
excessive context-switching. The context_switch_overhead term exists speciﬁcally to
prevent this — don't drop it even if early results look good without it.
9. Safety & fallback architecture (simpliﬁed, two-layer)
Rather than a four-part scheme, two mechanisms cover the critical failure modes:
1. Asymmetric loss + hard quantum cap: Head A is trained to err toward
overestimating burst times (safe direction); Head B can never allocate more than
Δt_max regardless of Head A's prediction.
2. Deterministic invariant guard (non-ML, rule-based): any process waiting longer
than T_max_wait is forced to top priority, overriding the agent entirely. A context-
switch rate limiter caps switches per millisecond to prevent thrashing.
Implemented as a user-mode high-priority monitoring thread with a high-resolution
timer (not a kernel driver — full kernel-level enforcement via a custom driver is out of scope
for this timeline; this is a deliberate, documented scoping decision, not an oversight).
Optional future work: conﬁdence-weighted ensembles (Head A outputting predictive
variance, dynamically throttling its inﬂuence on Head B when uncertain) — real technique,reward = -( α · context_switch_overhead + β · avg_wait_time + γ · starvation_penalty  
)
but adds a second uncertainty-estimation subsystem. Worth mentioning as a natural
extension in your report rather than building it now.
10. Evaluation methodology (ML rigor checklist)
Optimizing metric: macro-F1 (or weighted wait-time reduction) — pick one and state
it explicitly.
Satisﬁcing metrics: inference latency ceiling, context-switch overhead ceiling,
minimum recall on rare "starvation-risk" cases.
Dataset split: chronological, ~98/1/1 given trace scale (millions of events); same
distribution for dev/test.
Weighted error metric: penalize missed-starvation false negatives more heavily than
false positives.
Human-level/baseline performance: use CFS/RR/FCFS (offline) and stock Windows
scheduler (live) as your reference points — report the gap explicitly in both directions.
Error analysis: bucket failures by workload type (bursty vs. steady, I/O-heavy vs.
CPU-heavy) and report the proportion of total error each bucket accounts for.
11. Roadmap (in order — do not skip ahead)
1. Validate the dual-head PPO agent offline against simulated CFS/RR/FCFS on cluster
traces.
2. Build and verify the ETW sensing harness in isolation.
3. Build the feature extraction service (decoupled, unit-testable against recorded logs).
4. Resolve the PMU/cache-proxy question (Section 6) — time-box this.
5. Wire the action layer via Windows scheduler APIs; test each action manually ﬁrst.
6. Benchmark the stock Windows scheduler live (HeavyLoad + DiskSpd) as your live
baseline.
7. Deploy the trained agent live; run the single-head vs. dual-head ablation.
8. Error analysis + full documentation (dated lab notebook) for the patent ﬁling.
12. Patent-relevant core claim
Not "an RL scheduler" (prior art exists — e.g. Google's Decima). The defensible, narrow
claim is the coupled dual-head mechanism: Head A's burst-time prediction explicitly
gating Head B's preemption decisions, combined with the asymmetric-loss + hard-cap
safety design that makes this coupling safe to deploy. Document the ablation study proving
this coupling improves scheduling performance over a single-head baseline — that
empirical result is the core evidence your faculty needs to scope the actual patent claims
precisely.