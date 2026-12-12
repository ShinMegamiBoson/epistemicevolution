# EpistemicEvolution

**1.2× to 3.7× faster per-candidate evaluation, 2.1× to 4.2× faster time-to-quality, and #1 unseen holdout rank on 3 of 4 engineering benchmarks — beating OpenEvolve and AdaEvolve on all 4 domains and GEPA-Curator on 3 of 4 with 13.9× fewer missed winners, now upgraded in v0.13.0 with a recursively self-improved asynchronous portfolio backbone (+2.78 to +12.37 held-out Anytime score over v0.12.0 across 160 sealed unseen runs).**

![Evaluation compute speedup, unseen holdout ranking, and time-to-quality across four benchmarks](docs/epistemic_hero_speedup_and_perf.png)

Standard language-model code optimizers are stuck in a messy compromise: full-evaluation loops (`OpenEvolve`, `AdaEvolve`) waste compute scoring every blind mutation, while uncalibrated minibatch filters (`GEPA-Curator`) save compute by throwing away 25.3% of top-4 solutions. `EpistemicEvolution` beats both under the exact same language model, starter code, and compute budget by combining statistically calibrated early stopping (1.8% missed top-4, 0% missed rank-1), automatic upfront routing between fast diagnostic experimentation and asynchronous portfolio evolution, and zero-barrier steady-state scheduling.

All numbers below are strictly unseen holdout scores out of 100 under matched compute budgets (online cache and flexible job-shop entries for `EpistemicEvolution` are 3-seed means, with individual seeds peaking at 80.79 and 62.64; the GPU kernel entry uses its evolutionary backbone directly with zero diagnostic overhead; time-to-quality is how much faster `EpistemicEvolution` matched each baseline's final score, using the 3-seed median for cache vs. `AdaEvolve`, peak seed for cache vs. `GEPA-Curator`, and seed 42 for job-shop):

| Benchmark | Compute Budget | OpenEvolve | AdaEvolve | GEPA-Curator | EpistemicEvolution | Evaluation Speedup | Faster to Beat Full-Eval | Faster to Beat GEPA-Curator |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Online cache replacement (300 unseen traces) | 10 min CPU | 72.03 | 73.85 | 77.09 | **78.14** | **3.65×** | **3.2×** | **3.1×** |
| 4-bit GPU linear kernels (64 unseen shapes) | 8 min L4 GPU | 70.23 | 68.27 | 73.21 | **76.59** | **1.40×** | **2.4×** | **2.1×** |
| Flexible job-shop scheduling (180 unseen shops) | 12 min CPU | 59.04 | 58.72 | **61.37** | 59.36 | **1.35×** | **4.2×** | — |
| Multi-modal lossless codec (400 unseen streams) | 50 min CPU | 76.30 | 76.48 | 75.88 | **79.67** | **1.19×** | **2.7×** | **3.0×** |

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

Four design choices are responsible for the margin over `OpenEvolve`, `AdaEvolve`, and `GEPA-Curator`, including the v0.13.0 evolutionary backbone found by running `EpistemicEvolution` on itself.

### 1. Diagnostic Experiments Beat Blind Mutation on Slow Algorithmic Problems

When a full evaluation takes tens of seconds, blind mutation of whole programs wastes most of the budget on guesswork. On mechanistically inspectable problems, `EpistemicEvolution` runs fast parallel diagnostic scripts on development data to diagnose where candidates lose score, maintains a cumulative working theory that distinguishes general domain facts from architecture-specific findings, and skips full evaluation when diagnostic evidence is non-positive. When progress stalls, it tests clean-slate competing architectures through a specialist-preserving early-exit gate and fuses regime specialists into the global leader via crossover, achieving a +3.19 to +3.79 point lead over all baselines on lossless data compression.

### 2. Automatic Upfront Routing Avoids Probe Overhead on Compiled and Tight-Budget Runs

Diagnostic probes are a net detriment when every variant pays fixed costs of compilation, GPU kernel build, container startup, or model training, or when call limits (max 40 calls) or wall-time budgets (max 5 minutes) are so tight that multi-step deduction rounds cannot amortize the cost. Before spending any evaluation compute, `EpistemicEvolution` makes one upfront routing call over the problem description, diagnostic sandbox capabilities, starter timings, and total-run limits (`eval_cpu_budget_s`, `max_llm_calls`, `timeout_s`).

In the face of compilation overhead or tight budgets, `EpistemicEvolution` locks straight into its asynchronous evolutionary backbone without diagnostic probe overhead, adding +3.38 to +8.32 points over all rivals on 4-bit GPU kernels. With fast and informative diagnostics, it combines scientific deduction with evolutionary crossover, backed by a one-off first-round timing check that switches automatically to evolution if 3 diagnostic probes cost at least half of one full evaluation.

In a live 30-trial check using `claude-haiku-5-5` (medium effort), the router was 27 out of 27 (100%) unanimous across all nine clear-cut cases—GPU kernels, lossless codecs, cache policies, tight call and wall-time caps, plus two unseen problem specs (a compiled Rust parser and a Python query planner)—and split 2 to 1 on borderline job-shop scheduling. Replaying our chronological logs under tight call caps (at most 30 calls) and tight wall limits (at most 5 minutes), the evolutionary backbone beat the deductive backbone on all 4 of 4 benchmarks (by +1.1 to +23.2 points) and the upfront router chose evolutionary search 100% of the time, while choosing deductive search on slow lossless compression (+3.02 points over pure evolution).

### 3. Calibrated Early Stopping Beats Full Evaluation and Uncalibrated Minibatches

Full-evaluation optimizers (`OpenEvolve`, `AdaEvolve`) waste compute scoring hopeless candidates to completion, while fixed minibatch gates (`GEPA-Curator`) cut a quarter of top-4 winners on noisy subsets. `SpecEval` solves both in pure Python math. It learns per-family probe orderings through `AdaptiveVOIPolicy`, running whichever cheap check catches weak candidates fastest within each candidate family first to maximize net compute savings. For multi-item benchmarks, `AdaptiveShardSplitter` ranks individual test items by item-total discrimination (Item Response Theory) and regime balance, then partitions them into additive sequential shards so winning candidates never duplicate work and `SpecEval` predicts only unobserved remaining shards.

To prevent premature pruning of breakthroughs, `SpecEval` scales exact leave-one-out regression residuals using statistical distance (Mahalanobis leverage) to keep unusual out-of-distribution candidates alive while random full-evaluation audits (`audit_rate`) keep calibration unbiased via importance weighting. `EpistemicEvolution`'s calibrated cascade (labeled `SpecEvolve` in the audit chart below) missed only 2 of 110 top-4 candidates (1.8%) and 0 of 110 rank-1 winners, while `GEPA-Curator` missed 19 of 75 top-4 candidates (25.3%), across all 185 early exits audited on full ground truth in the four showdowns:

![Four-domain speedup and ground-truth early-exit audit against OpenEvolve, AdaEvolve, and GEPA-Curator](docs/portfolio_4showdowns.png)

### 4. Recursively Self-Improved Asynchronous Portfolio Backbone (v0.13.0)

Prior evolutionary batches waited on a synchronous barrier for all language-model calls in a generation to finish before scoring candidates one by one, leaving worker concurrency stuck near 1.2× to 2.0× and pausing periodically for synchronous theory updates or stall crucibles. To fix that bottleneck systematically, we ran `EpistemicEvolution` to hillclimb its own optimizer code over 13 outer rounds on six fast development benchmarks, promoting the best qualified optimizer at every round to host the next round of evolution (four self-hosted generations with zero holdout leakage).

The resulting v0.13.0 base (`PortfolioEvolutionScheduler`) swaps synchronous evolutionary batches for a continuous `FIRST_COMPLETED` steady-state pool of concurrent language-model requests (3.0× to 3.8×), cleanly serializing evaluations by default (`max_eval_workers=1`) for single-GPU or non-reentrant simulators. Five mutation mechanisms run under an upper-confidence-bound portfolio that credits broad multi-regime gains independently from narrow specialist spikes, preventing one brittle slice from overriding repeated regressions across the others. Pending-aware repulsion spreads concurrent workers across distinct arms, parents, and weak regimes; AST-normalized SHA-256 deduplication skips formatting-only rewrites; Proposal 1 and late endgame calls (`progress >= 0.88`) route to low reasoning effort to land improvements inside the wall clock; and specialist shard rescue turns off cleanly in the final 16% of budget (`progress < 0.84`) to prevent fragile late specialists from displacing stable incumbents.

On 160 strictly sealed runs over six completely disjoint unseen domains (online bin packing, time-series forecasting, graph max-cut, tabular machine learning, dynamic pricing, chip placement), the v0.13.0 portfolio backbone outperformed both v0.12.0 production baselines with statistically significant 95% confidence intervals on all 6 of 6 paired comparisons and 0 out of 32 unseen-holdout collapses (pooled across all 32 paired task-seed-protocol cells: 53.75 mean Anytime score—the area under the held-out score-over-time curve—56.49 final unseen score, 29 of 30 non-tie cells won against v0.12.0 evolutionary mode, 25 of 30 against v0.12.0 auto mode):

| Sealed Unseen Protocol | Model | Budget and Time Limit | v0.12.0 Auto Anytime (out of 100) | v0.12.0 Evolutionary Anytime (out of 100) | v0.13.0 Portfolio Anytime (out of 100) | v0.13.0 Final Unseen (out of 100) | Unseen Collapses |
|---|---|---|---:|---:|---:|---:|---:|
| Paired unseen (6 domains × 3 seeds) | `claude-haiku-5-5` | \$0.05 / 90 s | 51.19 | 51.54 | **53.97** | **55.93** | 0 / 18 |
| Cross-model transfer (4 domains × 2 seeds) | `gpt-6.1-terra` | \$0.20 / 90 s | 51.11 | 50.98 | **55.29** | **60.63** | 0 / 8 |
| 2× budget and horizon (2 domains × 3 seeds) | `claude-haiku-5-5` | \$0.10 / 180 s | 38.65 | 49.65 | **51.02** | **52.66** | 0 / 6 |

Every paired Anytime gain cleared zero at the 95% confidence level: +2.78 (+0.80 to +5.38) vs. v0.12.0 auto and +2.43 (+0.97 to +3.82) vs. v0.12.0 evolutionary on paired unseen domains; +4.18 (+1.13 to +7.67) vs. auto and +4.31 (+1.17 to +8.06) vs. evolutionary on unseen cross-model transfer (8 wins, 0 losses against both); and +12.37 (+0.48 to +24.25) vs. auto and +1.37 (+0.45 to +2.30) vs. evolutionary at 2× budget and horizon (6 wins, 0 losses against both). Even when v0.13.0's held-out frontier curves are clipped to match the exact dollars spent by v0.12.0 auto mode (\$0.033 on Protocol 1, \$0.127 on Protocol 2, \$0.062 on Protocol 3), v0.13.0 retains almost all of its margin (+2.72 on Protocol 1, +4.18 on Protocol 2, +11.68 on Protocol 3) while reaching baseline final scores 1.53× to 1.69× faster on Protocol 1 and completing the full \$0.10 budget in 117.1 s vs. 180.0 s on Protocol 3.

---

## Quickstart

Use whichever entry point matches your workflow.

### Option 1: Full Auto-Routed Optimization (`EpistemicEvolution`)

Best when you want automatic upfront routing between diagnostic deduction and the v0.13.0 asynchronous portfolio evolutionary backbone (`PortfolioEvolutionScheduler`) with full crash-safe journaling and resume:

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
        max_llm_workers=4,
        max_eval_workers=1,
        out_dir="runs/epistemic",
    ),
)
summary = engine.run()
print(summary["best_dev"], summary["locked_backbone"], summary["n_paradigm_switches"])
```

To override automatic upfront routing, set `backbone_mode="evolutionary"`, `"deductive"`, or `"timing_only"`. When running the evolutionary backbone, `EpistemicEvolution` keeps `max_llm_workers` calls continuously overlapping (no batch barriers) while bounding concurrent evaluations to `max_eval_workers` (1 by default so single-GPU or stateful simulators stay safe).

### Option 2: Standalone Evolutionary Search (`SpecEvolve`)

Best when you do not want to build a diagnostic sandbox but want one language-model call per candidate on prompts, hyperparameters, or compiled GPU kernels. Includes automatic Python structural code clustering, per-regime specialist islands, complementary crossover, recurring error memory, near-duplicate rejection, multi-model parallel pools (`proposer_schedule="ucb1" | "round_robin" | "all_parallel"`), two-tier cheap speculator with sparse frontier navigator routing, and crash-safe journaling:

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

Drop `SpecEval` straight into any external optimizer (`GEPA`, `AlphaEvolve`, `OpenEvolve`, `Optuna`, `DSPy`, or a custom sweep). Early-exited candidates still return structured diagnostic summaries via `format_asi`:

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

For remote workers (Modal, Ray, Slurm, Celery) where you do not want to serialize closures, step through additive benchmark shards using `start`, `next_action`, `record_probe`, and `finish`:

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

Optimizers evolved pure Python and NumPy lossless compressors from scratch (no `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification across 400 development and 400 unseen holdout streams spanning 8 data modalities (52.4 MB total, normalized so `lzma -6` is 75.0, starting from 39.48):

![Multi-modal lossless data compressor benchmark results](docs/codec_showdown.png)

| Optimizer | Holdout Score (out of 100) | Valid Programs | Wall Time (min) |
|---|---:|---:|---:|
| EpistemicEvolution | **79.67** | 25 | 206.0 |
| AdaEvolve | 76.48 | 51 | 89.9 |
| OpenEvolve | 76.30 | 39 | 77.0 |
| GEPA-Curator | 75.88 | 61 | 86.5 |

`EpistemicEvolution` finished +3.19 to +3.79 points ahead of all rivals (5.75× mean per-stream compression ratio) using a clean-slate telemetry specialist found in round 51 and merged into the champion by evolutionary crossover. The `SpecEvolve` evolutionary cascade alone (labeled in the chart above) also outperformed all three rivals in 87.2 minutes at 76.65 (17.62 MB, 12.0% smaller than `lzma -6`), with a 1.19× verified CPU speedup and zero missed top-4 programs.

### 2. NVIDIA L4 GPU 4-Bit Linear Kernels (64 Shapes, 8 Minutes GPU)

Optimizers evolved fused 4-bit weight and 16-bit activation matrix-multiplication kernels from scratch in Triton on NVIDIA L4 GPUs with strict library-call bans (`torch.mm`, `F.linear`, `torch.compile`, and `triton.autotune` all forbidden) and exact float32 accuracy verification across all 64 development and 64 unseen holdout shapes (scored 50 at `torch.compile` parity and 100 at measured L4 hardware peak, starting from 12 starter kernels at 45.32 and 1.43×):

![NVIDIA L4 GPU 4-bit linear kernel benchmark results](docs/triton_w4a16_showdown.png)

| Optimizer | Holdout Score (out of 100) | Speedup vs. torch.compile | Share of L4 Peak (%) | Valid Kernels | Verified GPU Speedup | Missed Top-4 Rate (%) | Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EpistemicEvolution | **76.59** | **7.84×** | **57.3** | **30** | **1.40×** | **0.0** | 13.0 |
| GEPA-Curator | 73.21 | 6.84× | 51.3 | 15 | 1.14× | 33.3 | 10.6 |
| OpenEvolve | 70.23 | 6.01× | 45.6 | 21 | 1.00× | — | 11.9 |
| AdaEvolve | 68.27 | 5.43× | 42.5 | 15 | 1.00× | — | 11.3 |

Automatic routing locked straight into the evolutionary backbone (labeled `SpecEvolve` in the chart), avoiding Triton's 2 to 4 second per-variant compilation tax on diagnostic probes. It pruned 8 slow kernels after the 12-shape first shard with no missed top-4 kernels (vs. 33.3% missed for `GEPA-Curator`) and invented a single-load packed Tensor Core kernel with fused scale-zero arithmetic and split-K workspace reduction, outperforming `GEPA-Curator` by +1.00×, `OpenEvolve` by +1.83×, and `AdaEvolve` by +2.41× over `torch.compile`.

### 3. Online Cache Replacement (300 Traces, 10 Minutes CPU)

Optimizers evolved pure-Python $O(1)$ cache admission and eviction policies over 300 development and 300 unseen holdout traces (13.5 million accesses per full evaluation across six workload types, scored 50 at least-recently-used (LRU) parity and 100 at Belady's omniscient offline optimal). Starting from 12 classic policies (best starter S3-FIFO at 69.28):

![Online cache replacement benchmark results](docs/cache_eviction_showdown.png)

| Optimizer | Holdout Score (out of 100) | Belady Gap Closed (%) | Miss Reduction vs. LRU (%) | Valid Policies |
|---|---:|---:|---:|---:|
| EpistemicEvolution (3-seed mean) | **78.14** | **71.0** | **27.4** | 32 |
| GEPA-Curator | 77.09 | 62.1 | 24.0 | 55 |
| AdaEvolve | 73.85 | 66.2 | 25.5 | 31 |
| OpenEvolve | 72.03 | 60.3 | 23.3 | 23 |

`EpistemicEvolution` outperformed all three rivals on 3-seed mean (78.14, 71.0% gap closed to Belady's offline optimal; peak seed 80.79, 72.3% gap closed), while specialist-gated early stopping pruned 29 weak competing designs in 1.0 to 1.3 seconds each. `SpecEvolve` (the evolutionary cascade alone, labeled in the chart) hit 79.11 with 102 valid policies evaluated at 3.65× verified CPU speedup and 3.1% missed top-4 vs. 20.6% for `GEPA-Curator`.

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

Under the hood, `SpecEval` keeps decision overhead under a millisecond in pure Python by combining Smooth Schweppe-Tukey Ridge outlier-resistant regularized regression, guarded nonlinear terms that activate only when they lower leave-one-out error without widening confidence bounds, passive distribution-shift reweighting (non-exchangeable conformal prediction) with optional streaming shift detection, sequential multi-stage error budgeting, and chronological replay (`replay_archive` and `compare_policies`) for validating cascades on past logs before deployment.
