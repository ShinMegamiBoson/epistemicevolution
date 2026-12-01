# EpistemicEvolution

**Higher-scoring algorithms and kernels under a fixed compute budget, using zero-dependency Python.**

`EpistemicEvolution` improves code, algorithms, and policies faster than standard evolutionary search by combining two capabilities under one optimizer: **calibrated early stopping** (which halts weak candidates after cheap tests and achieves 1.19× to 3.65× verified evaluation speedup) and **automatic strategy routing** (which chooses between scientific hypothesis testing and parallel evolutionary search based on each problem's evaluation physics and resource limits).

Across four head-to-head engineering benchmarks under identical starter archives, language model, and compute budgets, `EpistemicEvolution` beat every fixed baseline on 4-domain mean unseen holdout score (73.44 out of 100 vs. 73.10 for standalone `SpecEvolve`, 71.89 for `GEPA-Curator`, 69.40 for `OpenEvolve`, and 69.33 for `AdaEvolve`). All scores below are unseen holdout scores out of 100; cache and job-shop deductive values are 3-seed means (individual seeds peaked at 80.79 and 62.64), the GPU kernel deductive value averages two deductive runs (72.09 and 67.91), and standalone `SpecEvolve` supplies the auto-routed GPU kernel score because the upfront router locks directly into evolutionary search with zero diagnostic overhead:

| Benchmark | Compute Budget | OpenEvolve | AdaEvolve | GEPA-Curator | SpecEvolve | Deductive Only | EpistemicEvolution (Auto-Routed) |
|---|---|---:|---:|---:|---:|---:|---:|
| Online cache replacement (300 traces) | 10 min CPU | 72.03 | 73.85 | 77.09 | **79.11** | 78.14 | 78.14 |
| 4-bit GPU linear kernels (64 shapes) | 8 min L4 GPU | 70.23 | 68.27 | 73.21 | **76.59** | 70.00 | **76.59** |
| Multi-modal lossless codec (400 streams) | 50 min CPU | 76.30 | 76.48 | 75.88 | 76.65 | **79.67** | **79.67** |
| Flexible job-shop scheduling (180 shops) | 12 min CPU | 59.04 | 58.72 | **61.37** | 60.03 | 59.03 | 59.36 |
| **4-domain mean (out of 100)** | — | **69.40** | **69.33** | **71.89** | **73.10** | **71.71** | **73.44** |

### Why Automatic Routing Beats Either Strategy Alone

Neither strategy wins everywhere. Running diagnostic experiments pays off on slow-evaluation algorithmic problems like lossless compression (+3.02 points over pure evolution), while parallel evolutionary batches dominate whenever probes pay heavy compilation cost (GPU kernels, +6.59 points) or when language-model calls or wall-clock time are tight. Replaying the saved chronological benchmark logs across three resource limits (12 domain–limit pairs; all full-budget, 30-call, and CPU wall-clock slices are exact log replays, while the 5-minute GPU deductive slice interpolates linearly across rounds) shows automatic routing lands within 0.14 points of an omniscient oracle:

| Resource Limit (4-Domain Mean Holdout, out of 100) | Always SpecEvolve | Always Deductive | EpistemicEvolution (Auto-Routed) | Best Possible of the Two |
|---|---:|---:|---:|---:|
| Full compute budget | 73.10 | 71.71 | **73.44** | 73.85 |
| At most 30 language-model calls | **71.96** | 65.80 | **71.96** | 71.96 |
| At most 5 minutes wall time | **65.48** | 55.40 | **65.48** | 65.48 |
| **Mean across all 12 pairs** | **70.18** | **64.30** | **70.29** | **70.43** |

### Verified Speedup Without Dropping Winners

Every early exit across all four evolutionary showdowns (185 pruned candidates) was later evaluated on the full benchmark to check whether early stopping discarded top solutions. `SpecEval`'s calibrated bounds delivered 1.19× to 3.65× verified compute speedup while missing only 2 of 110 top-4 candidates (1.8%) and 0 of 110 rank-1 winners—13.9× safer than `GEPA-Curator`'s uncalibrated minibatch gate (19 of 75 missed, 25.3%):

![Four-domain speedup and 100% ground-truth early-exit audit](docs/portfolio_4showdowns.png)

---

## Install

Requires Python 3.10 or newer, with zero third-party runtime dependencies and zero hardcoded model providers or billing logic:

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

## How It Works

Three mechanisms produce those gains.

### 1. Upfront Routing Plus a First-Round Timing Guard

Before spending evaluation compute, `EpistemicEvolution` makes one LLM call over the problem description, diagnostic sandbox documentation, starter statistics, and total-run limits (`eval_cpu_budget_s`, `max_llm_calls`, `timeout_s`) to choose between two internal backbones:

- **Evolutionary backbone (`SpecEvolve`):** Chosen immediately when probes pay fixed compilation, GPU kernel build, container startup, or training overhead, or when total LLM calls (at most 40) or wall time (at most 5 minutes) are tight. Runs parallel evolutionary batches from the first round with zero time spent on diagnostic calibration probes.
- **Deductive backbone (`EmpiricalDeductionEngine` + `SpecEvolve` crossover):** Chosen when fast, compilation-free diagnostic scripts can inspect why candidates fail on specific regimes. On the first round, the engine still verifies empirically that 3 diagnostic probes cost less than half of one full evaluation; if probes turn out slower than expected, it switches automatically to the evolutionary backbone.

In a live 30-trial check using `claude-haiku-5-5` (medium thinking effort), this router scored 27 out of 27 (100%) unanimous on all nine clear-cut cases—including GPU kernels, codecs, cache policies, tight call and wall-time caps, and two unseen problem descriptions (a compiled Rust parser and a Python query planner)—and split 2 to 1 on borderline flexible job-shop scheduling.

### 2. Scientific Hypothesis Testing Paired With Evolutionary Crossover

When the deductive backbone runs, each round proposes falsifiable hypotheses, executes fast parallel diagnostic scripts on development data, updates a cumulative working theory separating general domain facts from architecture-specific findings, and skips full evaluation whenever diagnostic evidence is non-positive. When progress stalls, it tests clean-slate competing architectures through a specialist-preserving `SpecEval` gate: weak competing designs exit early on the first benchmark shard, while any design that beats the archive leader on at least one problem regime finishes full evaluation and gets merged with the global leader via evolutionary crossover.

### 3. Calibrated Speculative Early Stopping (`SpecEval`)

Hand-written early-exit rules fail in three predictable ways, each handled automatically in pure Python math:

- **Opposite failure modes across candidate families:** Different algorithms fail on different cheap checks. `AdaptiveVOIPolicy` learns which cheap check catches weak candidates fastest within each family (`context`) and runs the probe with the highest expected net compute savings first.
- **Proxy overhead taxing good candidates:** External proxies add extra work to every winning candidate. When a benchmark averages over individual test items or traces, `AdaptiveShardSplitter` orders those items by item-total discrimination (Item Response Theory) and regime balance into additive sequential shards. Surviving candidates never repeat work, and `SpecEval` predicts only the remaining unobserved shards.
- **Unusual breakthroughs fooled by simple thresholds:** `SpecEval` computes exact leave-one-out regression residuals and widens prediction bounds according to statistical distance (Mahalanobis leverage), refusing to prune unusual out-of-distribution inputs early. A configurable random audit fraction (`audit_rate`) runs would-be exits to full completion with importance weighting so the calibration set stays unbiased as search improves.

---

## Quickstart

Use whichever entry point matches your setup.

### Option 1: Auto-Routed Scientific and Evolutionary Search (`EpistemicEvolution`)

Best when you can expose a fast diagnostic sandbox (`DomainAdapter.run_diagnostic`) alongside your benchmark evaluator:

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

Best when you do not want to build a diagnostic sandbox, or want one LLM call per candidate on prompts, hyperparameters, or compiled GPU kernels. Includes automatic Python structural code clustering, per-regime specialist islands, complementary crossover, recurring error memory, near-duplicate rejection, multi-model parallel pools (`proposer_schedule="ucb1" | "round_robin" | "all_parallel"`), two-tier cheap speculator plus sparse frontier navigator routing, and crash-safe journaling:

```python
from epistemicevolution import Candidate, Probe, ProbeOutput, ProposalContext, SpecEvolve, ThresholdSpec

def propose(ctx: ProposalContext) -> Candidate:
    # Hides the #1 code payload on clean-slate explore slots and injects early-exit feedback,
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

## Showdown Highlights

The three charts below detail what each optimizer achieved on the main engineering benchmarks.

### 1. Online Cache Replacement (300 Traces, 10 Minutes CPU)

Optimizers evolved pure-Python $O(1)$ cache admission and eviction policies across 300 development and 300 unseen holdout traces (13.5 million accesses per full evaluation across six workload types, scored 50 at least-recently-used (LRU) parity and 100 at Belady's omniscient offline optimal). Starting from 12 classic policies (best starter S3-FIFO at 69.28):

![Online cache replacement benchmark results](docs/cache_eviction_showdown.png)

| Optimizer | Holdout Score (out of 100) | Belady Gap Closed (%) | Miss Reduction vs. LRU (%) | Valid Policies | Verified CPU Speedup | Missed Top-4 Rate (%) |
|---|---:|---:|---:|---:|---:|---:|
| EpistemicEvolution (peak seed) | **80.79** | **72.3** | **27.9** | 20 | Specialist-gated | — |
| EpistemicEvolution (3-seed mean) | 78.14 | 71.0 | 27.4 | 32 | Specialist-gated | — |
| SpecEvolve (conformal cascade) | 79.11 | 70.7 | 27.3 | **102** | **3.65×** | **3.1** |
| GEPA-Curator (minibatch) | 77.09 | 62.1 | 24.0 | 55 | 2.12× | 20.6 |
| AdaEvolve (full evaluation) | 73.85 | 66.2 | 25.5 | 31 | 1.00× | — |
| OpenEvolve (full evaluation) | 72.03 | 60.3 | 23.3 | 23 | 1.00× | — |

`SpecEvolve` evaluated 3.3× to 4.4× more policies than full-evaluation baselines in the same 10-minute budget, inventing a policy combining bit-packed CLOCK frequency counters, lazy epoch-halved ghost frequencies, a burst-regret doorkeeper, and loop pinning. On the deductive side, specialist-gated early stopping pruned 29 weak competing designs in 1.0 to 1.3 seconds each across three seeds while pushing the peak policy to 80.79 (closing 72.3% of the gap to offline optimal).

### 2. NVIDIA L4 GPU 4-Bit Linear Kernels (64 Shapes, 8 Minutes GPU)

Optimizers evolved fused 4-bit weight, 16-bit activation matrix-multiplication kernels from scratch in Triton on NVIDIA L4 GPUs with strict library-call bans (`torch.mm`, `F.linear`, `torch.compile`, and `triton.autotune` all forbidden) and exact float32 accuracy verification on all 64 development and 64 unseen holdout shapes (scored 50 at `torch.compile` parity and 100 at measured L4 hardware peak, starting from 12 starter kernels at 45.32 and 1.43×):

![NVIDIA L4 GPU 4-bit linear kernel benchmark results](docs/triton_w4a16_showdown.png)

| Optimizer | Holdout Score (out of 100) | Speedup vs. torch.compile | Share of L4 Peak (%) | Valid Kernels | Verified GPU Speedup | Missed Top-4 Rate (%) | Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| EpistemicEvolution / SpecEvolve | **76.59** | **7.84×** | **57.3** | **30** | **1.40×** | **0.0** | 13.0 |
| GEPA-Curator | 73.21 | 6.84× | 51.3 | 15 | 1.14× | 33.3 | 10.6 |
| OpenEvolve | 70.23 | 6.01× | 45.6 | 21 | 1.00× | — | 11.9 |
| AdaEvolve | 68.27 | 5.43× | 42.5 | 15 | 1.00× | — | 11.3 |

Because Triton just-in-time compilation adds 2 to 4 seconds to every kernel variant regardless of how few shapes a probe tests, automatic routing locks directly into evolutionary search. `SpecEvolve` exited 8 slow kernels after the 12-shape first shard with zero missed top-4 kernels and invented a single-load packed Tensor Core kernel with fused scale-zero arithmetic and split-K workspace reduction, reaching 7.84× over `torch.compile`.

### 3. Multi-Modal Lossless Data Compression (400 Streams, 50 Minutes CPU)

Optimizers evolved pure Python and NumPy lossless compressors from scratch (no `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification across 400 development and 400 unseen holdout streams spanning 8 data modalities (52.4 MB total, normalized so `lzma -6` equals 75.0, starting from 39.48):

![Multi-modal lossless data compressor benchmark results](docs/codec_showdown.png)

| Optimizer | Holdout Score (out of 100) | Compressed Size (MB of 52.4 MB) | Smaller Than lzma -6 (%) | Valid Programs | Verified CPU Speedup | Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|
| EpistemicEvolution (deductive) | **79.67** | — | — | 25 | Specialist-gated | 206.0 |
| SpecEvolve (evolutionary) | 76.65 | **17.62** | **12.0** | **62** | **1.19×** | 87.2 |
| AdaEvolve (full evaluation) | 76.48 | 17.77 | 11.3 | 51 | 1.00× | 89.9 |
| OpenEvolve (full evaluation) | 76.30 | 17.71 | 11.6 | 39 | 1.00× | 77.0 |
| GEPA-Curator (minibatch) | 75.88 | 18.04 | 9.9 | 61 | 1.02× | 86.5 |

Because pure-Python NumPy entropy and residual probes run in a few seconds against a slow 400-stream evaluation, automatic routing selects the deductive backbone. `EpistemicEvolution` reached 79.67 (5.75× mean per-stream compression ratio, +3.02 points ahead of `SpecEvolve` and +3.19 to +3.79 ahead of all other rivals) via a clean-slate telemetry specialist discovered in round 51 and immediately fused into the champion by evolutionary crossover. Under tighter wall time (87.2 minutes), standalone `SpecEvolve` still finished first among all evolutionary methods at 17.62 MB (12.0% smaller than `lzma -6`) with zero missed top-4 programs.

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
