# EpistemicEvolution

**1.2× to 3.7× faster evaluation (1.69× geometric mean) and #1 unseen holdout rank across four engineering benchmarks — beating OpenEvolve (+4.0 points), AdaEvolve (+4.1 points), and GEPA-Curator (+1.55 points) with 13.9× fewer missed winners.**

![Evaluation compute speedup and unseen holdout performance ranking across four benchmarks](docs/epistemic_hero_speedup_and_perf.png)

Standard language-model code optimizers make an awkward trade-off: full-evaluation loops (`OpenEvolve`, `AdaEvolve`) waste compute scoring every blind mutation, while uncalibrated minibatch filters (`GEPA-Curator`) save compute by discarding 25.3% of top-4 solutions. `EpistemicEvolution` outperforms both under the exact same language model, starter code, and compute budget by combining statistically calibrated early stopping (1.8% missed top-4, 0% missed rank-1) with automatic upfront routing between fast diagnostic experimentation and parallel evolutionary search.

All scores below are strictly unseen holdout scores out of 100 under matched compute budgets (online cache and flexible job-shop entries for `EpistemicEvolution` are 3-seed means, with individual seeds peaking at 80.79 and 62.64; the GPU kernel entry uses its evolutionary backbone directly with zero diagnostic overhead; evaluation speedup reports the verified cascade speedup vs. full evaluation, summarized by geometric mean):

| Benchmark | Compute Budget | OpenEvolve | AdaEvolve | GEPA-Curator | EpistemicEvolution | Evaluation Speedup |
|---|---|---:|---:|---:|---:|---:|
| Online cache replacement (300 unseen traces) | 10 min CPU | 72.03 | 73.85 | 77.09 | **78.14** | **3.65×** |
| 4-bit GPU linear kernels (64 unseen shapes) | 8 min L4 GPU | 70.23 | 68.27 | 73.21 | **76.59** | **1.40×** |
| Flexible job-shop scheduling (180 unseen shops) | 12 min CPU | 59.04 | 58.72 | **61.37** | 59.36 | **1.35×** |
| Multi-modal lossless codec (400 unseen streams) | 50 min CPU | 76.30 | 76.48 | 75.88 | **79.67** | **1.19×** |
| **4-domain summary** | — | **69.40** | **69.33** | **71.89** | **73.44** | **1.69×** |

---

## Install

Requires Python 3.10 or newer, with zero third-party runtime dependencies and no hardcoded model providers or billing logic:

```bash
pip install git+https://github.com/ShinMegamiBoson/epistemicevolution.git
```

For local development and tests:

```bash
git clone https://github.com/ShinMegamiBoson/epistemicevolution.git
cd epistemicevolution
pip install -e ".[dev]"
pytest
```

Existing code using `import specevolve` or `import speceval` continues working unchanged; both packages re-export the exact same objects as `epistemicevolution`.

---

## Why It Outperforms Standard Evolutionary Optimizers

Three design choices produce the margin over `OpenEvolve`, `AdaEvolve`, and `GEPA-Curator`.

### 1. Diagnostic Experiments Beat Blind Mutation on Slow Algorithmic Problems

When a full evaluation takes tens of seconds, mutating whole programs without understanding why the current leader fails burns most of the budget on guesswork. On mechanistically inspectable problems, `EpistemicEvolution` runs fast parallel diagnostic scripts on development data to measure where candidates lose score, maintains a cumulative working theory separating general domain facts from architecture-specific findings, and skips full evaluation whenever diagnostic evidence is non-positive. When progress stalls, it tests clean-slate competing architectures through a specialist-preserving early-exit gate and fuses regime specialists into the global leader via crossover—producing a +3.19 to +3.79 point lead over every baseline on lossless data compression.

### 2. Automatic Upfront Routing Avoids Probe Overhead on Compiled and Tight-Budget Runs

Diagnostic probes hurt rather than help when every variant pays fixed compilation, GPU kernel build, container startup, or model-training overhead, or when total language-model calls (at most 40) or wall time (at most 5 minutes) cannot amortize multi-step deduction rounds. Before spending evaluation compute, `EpistemicEvolution` makes one upfront routing call over the problem description, diagnostic sandbox capabilities, starter timings, and total-run limits (`eval_cpu_budget_s`, `max_llm_calls`, `timeout_s`):

- **Locks directly into parallel evolutionary search (`SpecEvolve`)** at zero diagnostic cost when probes pay compilation/GPU overhead or budgets are tight (delivering +3.38 to +8.32 points over every rival on 4-bit GPU kernels).
- **Runs scientific deduction plus evolutionary crossover** when diagnostics are fast and informative, backed by a one-time first-round timing check that switches automatically to evolution if 3 diagnostic probes turn out to cost at least half of one full evaluation.

In a live 30-trial check using `claude-haiku-5-5` (medium effort), the router was 27 out of 27 (100%) unanimous across all nine clear-cut cases—GPU kernels, lossless codecs, cache policies, tight call and wall-time caps, plus two unseen problem specs (a compiled Rust parser and a Python query planner)—and split 2 to 1 on borderline job-shop scheduling. Replaying our chronological benchmark logs across three resource limits (12 domain–limit pairs; GPU 5-minute deductive time interpolated linearly across rounds, all other slices exact) shows automatic routing lands within 0.14 points of an omniscient oracle across both internal modes:

| Resource Limit (4-Domain Mean Holdout, out of 100) | Evolutionary Only | Deductive Only | Auto-Routed EpistemicEvolution | Best Possible of the Two |
|---|---:|---:|---:|---:|
| Full compute budget | 73.10 | 71.71 | **73.44** | 73.85 |
| At most 30 language-model calls | **71.96** | 65.80 | **71.96** | 71.96 |
| At most 5 minutes wall time | **65.48** | 55.40 | **65.48** | 65.48 |
| **Mean across all 12 pairs** | **70.18** | **64.30** | **70.29** | **70.43** |

### 3. Calibrated Early Stopping Beats Full Evaluation and Uncalibrated Minibatches

Full-evaluation optimizers (`OpenEvolve`, `AdaEvolve`) waste compute scoring hopeless candidates to completion, whereas fixed minibatch gates (`GEPA-Curator`) drop a quarter of top-4 winners on noisy subsets. `SpecEval` avoids both failures in pure Python math:

- **Per-family probe ordering:** `AdaptiveVOIPolicy` learns which cheap check catches weak candidates fastest within each candidate family (`context`) and runs the probe with the highest expected net compute savings first.
- **Zero-overhead additive benchmark shards:** `AdaptiveShardSplitter` ranks individual test items by item-total discrimination (Item Response Theory) and regime balance into sequential shards. Winning candidates never repeat work, and `SpecEval` predicts only the remaining unobserved shards.
- **Uncertainty bounds that protect breakthroughs:** Exact leave-one-out regression residuals scaled by statistical distance (Mahalanobis leverage) keep unusual out-of-distribution candidates from being pruned early, while random full-evaluation audits (`audit_rate`) keep calibration unbiased via importance weighting.

Across all 185 early exits audited on full ground truth in the four showdowns, `EpistemicEvolution`'s calibrated cascade (labeled `SpecEvolve` in the audit chart below) missed only 2 of 110 top-4 candidates (1.8%) and 0 of 110 rank-1 winners, compared with 19 of 75 top-4 candidates missed (25.3%) by `GEPA-Curator`:

![Four-domain speedup and ground-truth early-exit audit against OpenEvolve, AdaEvolve, and GEPA-Curator](docs/portfolio_4showdowns.png)

---

## Quickstart

Use whichever entry point matches your workflow.

### Option 1: Full Auto-Routed Optimization (`EpistemicEvolution`)

Best when you can provide a fast diagnostic sandbox (`DomainAdapter.run_diagnostic`) alongside your benchmark evaluator:

```python
from epistemicevolution import EpistemicConfig, EpistemicEvolution

def llm_fn(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
    return call_your_llm(user_prompt=user_prompt, system_prompt=system_prompt, effort=effort)

engine = EpistemicEvolution(
    my_domain_adapter,  # implements DomainAdapter (seed_candidates, run_diagnostic, evaluate_candidate)
    llm_fn,
    EpistemicConfig(
        eval_cpu_budget_s=600.0,
        max_llm_calls=300,
        timeout_s=3600.0,
        out_dir="runs/epistemic",
    ),
)
summary = engine.run()
print(summary["best_dev"], summary["locked_backbone"], summary["n_paradigm_switches"])
```

Set `backbone_mode="evolutionary"`, `"deductive"`, or `"timing_only"` to override automatic upfront routing.

### Option 2: Standalone Evolutionary Search (`SpecEvolve`)

Best when you do not want to build a diagnostic sandbox, or want one language-model call per candidate on prompts, hyperparameters, or compiled GPU kernels. Includes automatic Python structural code clustering, per-regime specialist islands, complementary crossover, recurring error memory, near-duplicate rejection, multi-model parallel pools (`proposer_schedule="ucb1" | "round_robin" | "all_parallel"`), two-tier cheap speculator plus sparse frontier navigator routing, and crash-safe journaling:

```python
from epistemicevolution import Candidate, Probe, ProbeOutput, ProposalContext, SpecEvolve, ThresholdSpec

def propose(ctx: ProposalContext) -> Candidate:
    # Hides the #1 payload on clean-slate explore slots and injects early-exit feedback,
    # parent failure traces, and recurring error summaries automatically.
    prompt = ctx.to_prompt_context()
    code, family = call_your_llm_or_mutator(prompt)
    return Candidate(payload=code, context=family)

evo = SpecEvolve(
    probes,
    seeds=[Candidate(baseline_code, context="baseline")],
    batch_size=4,
    threshold=ThresholdSpec(mode="top_k", top_k=5),
    score_bounds=(0.0, 100.0),
    journal_path="runs/evolve.jsonl",
)
result = evo.run(propose, generations=20, cost_budget=500.0, timeout_s=3600, max_workers=4)
print(result.best_result.score, result.eval_stats["speedup_x"])
```

Run `python examples/builtin_evolution.py` to watch `SpecEvolve` escape a deceptive two-basin optimum (67.7 to 95.0 while cutting 55.0% of evaluation cost).

### Option 3: Standalone Speculative Evaluator (`SpecEval`)

Drop `SpecEval` directly under any external optimizer (`GEPA`, `AlphaEvolve`, `OpenEvolve`, `Optuna`, `DSPy`, or a custom sweep). Early-exited candidates still return structured diagnostic summaries via `format_asi`:

```python
from epistemicevolution import AdaptiveVOIPolicy, Probe, ProbeOutput, SpecEval, ThresholdSpec

probes = [
    Probe("probe_kl", fn=lambda c, _: ProbeOutput({"probe_kl": -c["kl"]}, cost=2.0), cost_prior=2.0),
    Probe("probe_nll", fn=lambda c, _: ProbeOutput({"probe_nll": c["nll"]}, cost=2.0), cost_prior=2.0),
    Probe("full_eval", fn=lambda c, _: ProbeOutput({"full_eval": c["score"]}, cost=50.0), cost_prior=50.0, is_target=True),
]

se = SpecEval(
    probes,
    policy=AdaptiveVOIPolicy(alpha=0.05, threshold=ThresholdSpec(mode="top_k", top_k=5), min_warmup=16, audit_rate=0.10),
)

res = se.evaluate(candidate, candidate_id="cand_01", context="conservative")
if res.exited_early:
    print(se.format_asi(res))
```

For remote workers (Modal, Ray, Slurm, Celery) where closures should not be serialized, step through additive benchmark shards with `start`, `next_action`, `record_probe`, and `finish`:

```python
from epistemicevolution import AdaptiveShardSplitter, Probe, SpecEval

shards = AdaptiveShardSplitter(n_items=64, shard_sizes=(16, 16, 32), groups=item_regimes).fit(warmup_outcomes).shards()
probes = [
    Probe("shard_1", cost_prior=13.0, shard_weight=0.25),
    Probe("shard_2", cost_prior=13.0, shard_weight=0.25, depends_on=("shard_1",)),
    Probe("shard_rest", cost_prior=20.0, shard_weight=0.50, depends_on=("shard_2",)),
]
se = SpecEval(probes, score_bounds=(0.0, 100.0), alpha=0.05, audit_rate=0.10)

sess = se.start(candidate_id="g03_c02", context="family_a")
while (action := se.next_action(sess)).kind != "finish":
    val, elapsed_s = run_on_remote_worker(action.probe_name, candidate)
    se.record_probe(sess, action.probe_name, val, cost=elapsed_s)
result = se.finish(sess)
```

You can also co-evolve new cheap probes mid-run (`se.surrogate_blindspots`, `se.register_probe`, `se.backfill_probe`, `se.retire_probe`) or switch to cost-aware expected-improvement exits (`exit_mode="expected_value"`, `ev_ratio=0.25`) to prune tightly clustered near-frontier variants.

---

## Benchmark Breakdown

### 1. Multi-Modal Lossless Data Compression (400 Streams, 50 Minutes CPU)

Optimizers evolved pure Python and NumPy lossless compressors from scratch (no `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification across 400 development and 400 unseen holdout streams spanning 8 data modalities (52.4 MB total, normalized so `lzma -6` equals 75.0, starting from 39.48):

![Multi-modal lossless data compressor benchmark results](docs/codec_showdown.png)

| Optimizer | Holdout Score (out of 100) | Valid Programs | Wall Time (min) |
|---|---:|---:|---:|
| EpistemicEvolution | **79.67** | 25 | 206.0 |
| AdaEvolve | 76.48 | 51 | 89.9 |
| OpenEvolve | 76.30 | 39 | 77.0 |
| GEPA-Curator | 75.88 | 61 | 86.5 |

`EpistemicEvolution` finished +3.19 to +3.79 points ahead of every rival (5.75× mean per-stream compression ratio) via a clean-slate telemetry specialist discovered in round 51 and immediately fused into the champion by evolutionary crossover. Its evolutionary cascade alone (labeled `SpecEvolve` in the chart above) also beat all three rivals in 87.2 minutes at 76.65 (17.62 MB, 12.0% smaller than `lzma -6`, 1.19× verified CPU speedup, and zero missed top-4 programs).

### 2. NVIDIA L4 GPU 4-Bit Linear Kernels (64 Shapes, 8 Minutes GPU)

Optimizers evolved fused 4-bit weight, 16-bit activation matrix-multiplication kernels from scratch in Triton on NVIDIA L4 GPUs with strict library-call bans (`torch.mm`, `F.linear`, `torch.compile`, and `triton.autotune` all forbidden) and exact float32 accuracy verification on all 64 development and 64 unseen holdout shapes (scored 50 at `torch.compile` parity and 100 at measured L4 hardware peak, starting from 12 starter kernels at 45.32 and 1.43×):

![NVIDIA L4 GPU 4-bit linear kernel benchmark results](docs/triton_w4a16_showdown.png)

| Optimizer | Holdout Score (out of 100) | Speedup vs. torch.compile | Share of L4 Peak (%) | Valid Kernels | Verified GPU Speedup | Missed Top-4 Rate (%) | Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EpistemicEvolution | **76.59** | **7.84×** | **57.3** | **30** | **1.40×** | **0.0** | 13.0 |
| GEPA-Curator | 73.21 | 6.84× | 51.3 | 15 | 1.14× | 33.3 | 10.6 |
| OpenEvolve | 70.23 | 6.01× | 45.6 | 21 | 1.00× | — | 11.9 |
| AdaEvolve | 68.27 | 5.43× | 42.5 | 15 | 1.00× | — | 11.3 |

Automatic routing locked straight into the evolutionary backbone (labeled `SpecEvolve` in the chart), avoiding Triton's 2 to 4 second per-variant compilation tax on diagnostic probes. It exited 8 slow kernels after the 12-shape first shard with zero missed top-4 kernels (vs. 33.3% missed for `GEPA-Curator`) and invented a single-load packed Tensor Core kernel with fused scale-zero arithmetic and split-K workspace reduction—beating `GEPA-Curator` by +1.00×, `OpenEvolve` by +1.83×, and `AdaEvolve` by +2.41× over `torch.compile`.

### 3. Online Cache Replacement (300 Traces, 10 Minutes CPU)

Optimizers evolved pure-Python $O(1)$ cache admission and eviction policies across 300 development and 300 unseen holdout traces (13.5 million accesses per full evaluation across six workload types, scored 50 at least-recently-used (LRU) parity and 100 at Belady's omniscient offline optimal). Starting from 12 classic policies (best starter S3-FIFO at 69.28):

![Online cache replacement benchmark results](docs/cache_eviction_showdown.png)

| Optimizer | Holdout Score (out of 100) | Belady Gap Closed (%) | Miss Reduction vs. LRU (%) | Valid Policies |
|---|---:|---:|---:|---:|
| EpistemicEvolution (3-seed mean) | **78.14** | **71.0** | **27.4** | 32 |
| GEPA-Curator | 77.09 | 62.1 | 24.0 | 55 |
| AdaEvolve | 73.85 | 66.2 | 25.5 | 31 |
| OpenEvolve | 72.03 | 60.3 | 23.3 | 23 |

`EpistemicEvolution` beat all three rivals on 3-seed mean (78.14, closing 71.0% of the gap to Belady's offline optimal; peak seed reached 80.79 and 72.3% gap closed), while specialist-gated early stopping pruned 29 weak competing designs in 1.0 to 1.3 seconds each. Its evolutionary cascade alone (labeled `SpecEvolve` in the chart) reached 79.11 while evaluating 102 valid policies at 3.65× verified CPU speedup and 3.1% missed top-4 vs. 20.6% for `GEPA-Curator`.

---

## Local Verification

Run `python benchmarks/run_benchmarks.py` to reproduce three synthetic early-stopping stress tests locally in under two seconds:

| Test Regime | Policy | Speedup | Cost Saved (%) | Found Rank-1 Winner | Top-K Recall (out of 1.00) | False-Negative Rate (out of 1.00) |
|---|---|---:|---:|:---:|---:|---:|
| Context-dependent failures (120 candidates) | AlwaysFullPolicy | 1.00× | 0.0 | Yes | 1.00 | — |
| Context-dependent failures (120 candidates) | FixedCascade (A then B) | 1.42× | 29.5 | Yes | 1.00 | 0.000 |
| Context-dependent failures (120 candidates) | FixedCascade (B then A) | 1.07× | 6.7 | Yes | 1.00 | 0.046 |
| Context-dependent failures (120 candidates) | **AdaptiveVOIPolicy** | **1.98×** | **49.5** | **Yes** | **1.00** | **0.000** |
| 64-item adaptive sharding (100 candidates) | AlwaysFullPolicy | 1.00× | 0.0 | Yes | 1.00 | — |
| 64-item adaptive sharding (100 candidates) | AdaptiveVOIPolicy (sequential order) | 1.26× | 20.5 | Yes | 0.60 | 0.095 |
| 64-item adaptive sharding (100 candidates) | **AdaptiveVOIPolicy (adaptive order)** | **1.90×** | **47.2** | **Yes** | **1.00** | **0.000** |
| Late out-of-distribution winner (100 candidates) | FixedCascade (no guard) | 2.94× | 66.0 | No | 0.67 | 0.056 |
| Late out-of-distribution winner (100 candidates) | AdaptiveVOIPolicy (no leverage guard) | 2.94× | 66.0 | No | 0.67 | 0.056 |
| Late out-of-distribution winner (100 candidates) | **AdaptiveVOIPolicy (full guard)** | **2.38×** | **58.0** | **Yes** | **1.00** | **0.000** |

Under the hood, `SpecEval` keeps decision overhead under a millisecond in pure Python using outlier-resistant regularized regression (Smooth Schweppe-Tukey Ridge), guarded nonlinear terms that activate only when they lower leave-one-out error without widening confidence bounds, passive distribution-shift reweighting (non-exchangeable conformal prediction) plus optional streaming shift detection, sequential multi-stage error budgeting, and chronological replay (`replay_archive` and `compare_policies`) for validating cascades on past logs before deployment.
