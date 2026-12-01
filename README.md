# EpistemicEvolution

**Zero-dependency adaptive scientific and evolutionary optimization powered by speculative conformal evaluation cascades (`EpistemicEvolution`, `SpecEvolve`, and `SpecEval`).**

Real optimization problems split into two distinct physics regimes. On slow-evaluation algorithmic problems with fast, inspectable diagnostics (such as lossless codecs or discrete-event simulators), running controlled diagnostic experiments to build and falsify a cumulative Working Theory discovers structural breakthroughs that black-box mutation misses. On compiled or GPU kernel domains, black-box objectives, or tight call/time limits, paying per-variant diagnostic overhead slows search down and parallel high-diversity evolution wins decisively.

`EpistemicEvolution` unifies both engines—**`EmpiricalDeductionEngine`** (hypothesis → parallel diagnostic experiments → Two-Layer Working Theory → Crucible paradigm switches) and **`SpecEvolve`** (MAP-Elites niches, auto-AST clustering, per-slice specialist islands, Pareto complementary crossover, and anti-clustering)—over one shared archive and calibrated **`SpecEval`** conformal early-exit cascade. A single upfront **Cycle-0 domain picker** (backed by a one-time **Cycle-1 empirical timing guard**) locks straight into full-speed `SpecEvolve` at `0 s` probe cost when probes are heavy or budgets are tight, and runs full deductive-evolutionary synthesis when fast diagnostics pay off.

The library is pure Python (`>=3.10`) with zero runtime dependencies and zero hardcoded LLM providers or billing logic, so it drops cleanly into remote GPU workers, local models, CI pipelines, and custom code or prompt optimization loops.

---

## Benchmark Results Across Four Engineering Domains

Across **four matched-budget head-to-head engineering showdowns** against `OpenEvolve`, `AdaEvolve`, `GEPA-Curator`, and standalone `SpecEvolve` (identical proposer model, identical Generation-0 starter archives, equal evaluation compute budgets, and strictly sealed holdout sets):

| Benchmark Domain (Compute Budget) | `OpenEvolve` (Full Eval) | `AdaEvolve` (Full Eval) | `GEPA-Curator` (Minibatch) | `SpecEvolve` (`evolutionary`) | `Deductive` (`v3`/`v3.1` mean) | Cycle-0 Auto-Routed `EpistemicEvolution` |
|---|---:|---:|---:|---:|---:|---:|
| **1. Online Cache Replacement** (`300` traces, 10m CPU) | 72.03 | 73.85 | 77.09 | **79.11** | 78.14 *(peak **80.79**)* | 78.14 *(`deductive` 3/3)* |
| **2. GPU Triton `W4A16` Kernels** (`64` shapes, 8m L4 GPU) | 70.23 | 68.27 | 73.21 | **76.59** *(`7.84×`)* | 70.00 *(72.09 / 67.91)* | **76.59** *(`evolutionary` 3/3)* |
| **3. Lossless Multi-Modal Codec** (`400` streams, 50m CPU) | 76.30 | 76.48 | 75.88 | 76.65 | **79.67** *(`+3.02`)* | **79.67** *(`deductive` 3/3)* |
| **4. Flexible Job-Shop Scheduling** (`180` shops, 12m CPU) | 59.04 | 58.72 | **61.37** | 60.03 | 59.03 *(peak **62.64**)* | 59.36 *(2/3 `ded`, 1/3 `evo`)* |
| **4-Domain Full-Budget Mean (out of 100)** | **69.40** | **69.33** | **71.89** | **73.10** | **71.71** | **73.44** |

Replaying the saved chronological Modal archives across three resource regimes (**4 domains × Full compute budget / ≤ 30 LLM calls / ≤ 300 s wall-clock = 12 domain–budget scenarios**) shows why Cycle-0 routing outperforms locking into either backbone alone:

| Budget Regime (4-Domain Mean Sealed Holdout, out of 100) | Always `SpecEvolve` | Always `Deductive` | Cycle-0 Auto-Routed `EpistemicEvolution` | 2-Mode Oracle |
|---|---:|---:|---:|---:|
| Full compute budget | 73.10 | 71.71 | **73.44** | 73.85 |
| Tight call limit (`<= 30` LLM calls) | **71.96** | 65.80 | **71.96** | 71.96 |
| Tight wall-clock limit (`<= 300 s` wall time) | **65.48** | 55.40 | **65.48** | 65.48 |
| **12-Scenario Pooled Mean (Regret vs. Oracle)** | **70.18** *(-0.25)* | **64.30** *(-6.13)* | **70.29** *(**-0.14**)* | **70.43** *(0.00)* |

- **Why adaptive routing beats always-`deductive` (`+5.99` pts pooled):** Always running deductive probes loses `-6.59` points on GPU Triton (where per-variant JIT compilation dominates evaluation time), `-6.16` points under `<= 30` LLM calls, and `-10.08` points under `<= 300 s` wall time. Cycle-0 routing switches cleanly to `evolutionary` in all of those cases (`0.00` regret on tight call and wall-clock limits) while still capturing the **`+3.02` pt** deductive leap on Lossless Codec (`79.67` vs. `76.65`, `5.75×` compression ratio) and reaching `80.79` peak on Cache.
- **Methodology notes:** `Deductive` uses `EpistemicEvolution v3` on Codec, 3-seed `EpistemicEvolution v3.1` means on Cache and Flexible Job-Shop, and the 2-run mean of `EmpiricalDeductionEngine` (`v1 = 72.09`, `v2 = 67.91`) on GPU Triton. On GPU Triton, standalone `SpecEvolve` (`76.59`) is used as the Cycle-0 `evolutionary` score (`0 s` calibration probe tax); Triton's `<= 300 s` deductive wall-clock slice is interpolated across rounds while all other timings and all call-count and full-budget numbers come directly from the chronological run logs.
- **100% Oracle-Audited Cascade Safety (`SpecEval`):** Across all 185 early exits audited on full ground truth in the 4-domain evolutionary showdowns, `SpecEvolve`'s conformal cascade delivered **`1.19×–3.65×`** oracle-verified compute speedup while holding missed top-4 candidates to **`2 / 110 (1.8%)`** and **`0 / 110 (0.0%)`** missed `#1` frontier winners—**`13.9×` safer** than `GEPA-Curator`'s **`19 / 75 (25.3%)`** uncalibrated minibatch miss rate:

![4-Domain SpecEval Speedup and 100% Oracle Safety](docs/portfolio_4showdowns.png)

---

## Install

Install directly from GitHub with zero third-party runtime dependencies:

```bash
pip install git+https://github.com/ShinMegamiBoson/epistemicevolution.git
```

For local development and unit tests:

```bash
git clone https://github.com/ShinMegamiBoson/epistemicevolution.git
cd epistemicevolution
pip install -e ".[dev]"
pytest
```

> **Upgrading from `specevolve` or `speceval`?** `epistemicevolution` ships full compatibility aliases for both (`import specevolve` and `import speceval` resolve to the exact same classes, functions, and submodules as `import epistemicevolution`), so existing code continues working unchanged.

---

## Three Ways to Use It

1. **Auto-routed scientific + evolutionary optimizer — `EpistemicEvolution` (flagship mode when you have a `DomainAdapter` diagnostic sandbox):** Runs one upfront Cycle-0 domain classification call (backed by an empirical Cycle-1 timing guard if it picks `deductive`). On compiled/GPU or tight-call/tight-timeout tasks it locks straight into full-speed `SpecEvolve` at `0 s` probe cost; on slow-eval algorithmic tasks with cheap, mechanistically inspectable diagnostics it runs `EmpiricalDeductionEngine` coupled to `SpecEvolve` archive crossover and paired specialist-preserving `SpecEval` early exits.
2. **Standalone evolutionary optimizer — `SpecEvolve`:** Best direct entry point when you do not have (or do not want to build) a diagnostic sandbox, or want minimal LLM calls per candidate on prompts, hyperparameters, or compiled/GPU kernels. Works with any candidate type via `probes` + `propose_fn`.
3. **Standalone speculative evaluator — `SpecEval`:** Drop-in calibrated conformal early-exit cascade underneath any external optimizer (`GEPA`, `AlphaEvolve`, `OpenEvolve`, `Optuna`, `DSPy`, or a custom sweep).

---

### Way 1: Auto-Routed Scientific + Evolutionary Optimization with `EpistemicEvolution`

When you can expose a fast diagnostic sandbox (`DomainAdapter.run_diagnostic`) alongside your full benchmark, `EpistemicEvolution` combines `EmpiricalDeductionEngine`, `SpecEvolve`, and `SpecEval`:

- **One-shot Cycle-0 domain picker + Cycle-1 timing backstop (`backbone_mode="auto"`):** Before running evaluations, one upfront LLM call reads the problem description, diagnostic sandbox capabilities, starter stats (including median starter eval time when present), and total-run limits (`eval_cpu_budget_s`, `max_llm_calls`, `timeout_s`) to pick `evolutionary` vs. `deductive`. Picking `evolutionary` locks immediately at Cycle 0 (`0 s` calibration probe cost) into parallel `SpecEvolve` batches plus `<10%`-capped stall Crucibles; picking `deductive` runs Cycle 1 and still verifies `3 × cal_diag_s < 0.5 × cal_eval_s` once as an empirical safety net if probes turn out slower than expected. (Set `backbone_mode="timing_only"`, `"deductive"`, or `"evolutionary"` to override explicitly.)
- **Live Cycle-0 picker verification (30 trials, `claude-haiku-5-5` `medium`):** Unanimous **27 / 27 (100%)** across all 9 clear-cut configurations—GPU Triton (`3/3 evolutionary`), Lossless Codec (`3/3 deductive` unlimited and at `max_llm_calls=300`), Online Cache (`3/3 deductive` unlimited; `3/3 evolutionary` at `max_llm_calls=30` and `timeout_s=180`), Flexible Job-Shop (`3/3 evolutionary` at `max_llm_calls=30`), plus two unseen holdout specs (Rust SIMD Parser `3/3 evolutionary`, Python Join-Order Planner `3/3 deductive`)—and a calibrated `2/3 deductive, 1/3 evolutionary` split on genuinely borderline 720 s Flexible Job-Shop.
- **Paired specialist-preserving early exit (`evaluate_via_speceval`):** Routine deductive builds use standard `SpecEval` conformal early exit. Crucible paradigm leaps and regime-specialist promotions also run through `SpecEval` first, overriding an early exit only when their paired per-shard regime score beats the archive elite on that exact shard—pruning weak Crucibles at `6%–18%` cost while keeping breakthrough specialists alive for `SpecEvolve` archive crossover.
- **Runtime efficiency visibility & paradigm-switch crossover reset:** Reports per-candidate evaluation runtime on the frontier scoreboard, warns only when a candidate slows down `>= 1.8×` vs. the fastest valid solver or exceeds `7.5%` of total compute budget, and resets the crossed-specialist ledger whenever a Crucible paradigm switch crowns a new architecture.

```python
from epistemicevolution import EpistemicConfig, EpistemicEvolution

def llm_fn(user_prompt: str, system_prompt: str, effort: str = "medium") -> str:
    return call_your_llm(user_prompt=user_prompt, system_prompt=system_prompt, effort=effort)

engine = EpistemicEvolution(
    my_domain_adapter,  # implements DomainAdapter (seed_candidates, run_diagnostic, evaluate_candidate, ...)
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

---

### Way 2: Standalone Evolutionary Optimization with `SpecEvolve`

Speculative evaluation delivers its largest speedups when proposals span genuinely different ideas: failed swings exit cleanly at a fraction of full evaluation cost, freeing compute to run more generations and discover breakthroughs. `SpecEvolve` pairs `SpecEval` with a zero-dependency diversity-preserving evolutionary loop:

- **Role-balanced MAP-Elites, auto-AST niching, and anti-clustering:** Each generation allocates explicit `exploit`, `niche`, `crossover`, and clean-slate `explore` slots (hiding the incumbent champion's payload on `explore` slots so reflective LLMs cannot clone it), automatically clusters Python code into adaptive structural AST niches (`ast_structural_features` + warm-started Welford K-Means when no `niche_fn` or `context` is supplied), tracks per-context and per-probe specialist elites automatically, and escalates exploration whenever `diversity_stats()["clustering_detected"]` fires.
- **Per-slice specialist islands and Pareto complementary crossover:** Tracks independent per-slice / per-regime specialist elites (`slice_scores_fn` / `ProbeOutput.meta["slice_scores"]`, exposed on `result.slice_elites`) routed via upper-confidence-bound bandits (UCB1) alongside per-item and multi-objective Pareto fronts, pairing the overall leader with the specialist that solves the most cases the leader failed (`ctx.complementary_items`).
- **Failure-slice reflection, recurring error memory, and component-focused mutation:** Formats early-exit diagnostics, concrete failing traces (`failure_traces_fn` / `ProbeOutput.meta["failure_traces"]`), lowest-scoring items (`ctx.worst_items`), and a persistent domain-agnostic recurring failure-mode ledger (`error_signature`, `ctx.recurring_errors`) directly inside `ctx.to_prompt_context()`, and rotates `ctx.focus_component` across mutation slots for multi-component dictionary payloads.
- **Trajectory-aware advisor and two-tier Speculator + sparse Navigator mode:** Synthesizes region-level search progress (`evo.trajectory_digest()` — leaders, improving, saturated, and under-explored niches, formatted via `format_trajectory_digest`), supports an iterative periodic `advisor_fn(digest, previous_advice)` that refines durable lessons across generations (`ctx.advisor_notes`), and lets `evo.run(cheap_speculator, navigator=frontier_model, navigator_interval=5)` pair cheap high-volume speculative generation with sparse frontier paradigm-shift interventions.
- **Zero-cost novelty filtering and multi-model ensembles:** Rejects near-clones against both the archive and earlier candidates in the same batch before spending evaluation compute via pure-Python unigram/bigram Jaccard similarity (`max_similarity=0.88` plus a differing-shingle floor on parent-guided edits, or custom `similarity_fn`), tracks Adam-style global and per-island improvement velocity, supports multi-model proposer routing (`proposer_schedule="ucb1" | "round_robin" | "all_parallel"`), and accepts an optional `meta_guidance_fn` for strategic pivots on stall.
- **Crash-safe resumable journaling and distributed `ask` / `tell`:** Append-only JSONL `journal_path` (plus companion `SpecEval` ledger) restores cleanly across restarts, `timeout_s` and `cost_budget` enforce hard stops, `catch_exceptions=True` converts proposer/evaluator crashes into reflective feedback, and sans-I/O `ask()` / `tell()` supports any external scheduler.

```python
from epistemicevolution import Candidate, Probe, ProbeOutput, ProposalContext, SpecEvolve, ThresholdSpec

def propose(ctx: ProposalContext) -> Candidate:
    # Ready-to-use prompt block (hides #1 payload on "explore" slots, injects SpecEval
    # early-exit diagnostics, Diversity Alerts, parent failure traces, and focus_component)
    prompt = ctx.to_prompt_context()
    code, family = call_your_llm_or_mutator(prompt)
    return Candidate(payload=code, context=family)

evo = SpecEvolve(
    probes,                             # or pass a pre-configured SpecEval instance
    seeds=[Candidate(baseline_code, context="baseline")],
    batch_size=4,
    threshold=ThresholdSpec(mode="top_k", top_k=5),
    score_bounds=(0.0, 100.0),
    journal_path="runs/evolve.jsonl",   # crash-safe resume across restarts
)
result = evo.run(propose, generations=20, cost_budget=500.0, timeout_s=3600, max_workers=4)
print(result.best_result.score, result.eval_stats["speedup_x"], len(result.slice_elites))
```

Run `python examples/builtin_evolution.py` to watch `SpecEvolve` escape a deceptive two-basin optimum (`67.7` → `95.0`, populating all four niches while cutting `55.0%` / `2.22×` of evaluation cost).

---

### Way 3: Standalone Speculative Evaluation with `SpecEval`

If you already have an optimizer, evaluation script, or hyperparameter sweep, import `SpecEval` directly and wrap your probes. `SpecEval` brings the draft-then-verify idea of speculative decoding to candidate evaluation: it runs cheap probes first, computes an empirically calibrated upper confidence bound on the final score, and exits early only when that optimistic upper bound still falls below the frontier threshold. When a candidate exits early, `format_asi` summarizes the cheap probe signals as actionable side information (ASI) so reflective optimizers still learn why it failed.

```python
from epistemicevolution import AdaptiveVOIPolicy, Probe, ProbeOutput, SpecEval, ThresholdSpec

probes = [
    Probe("probe_kl", fn=lambda c, _: ProbeOutput({"probe_kl": -c["kl"]}, cost=2.0), cost_prior=2.0),
    Probe("probe_nll", fn=lambda c, _: ProbeOutput({"probe_nll": c["nll"]}, cost=2.0), cost_prior=2.0),
    Probe("full_eval", fn=lambda c, _: ProbeOutput({"full_eval": c["score"]}, cost=50.0), cost_prior=50.0, is_target=True),
]

se = SpecEval(
    probes,
    policy=AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=5),
        min_warmup=16,
        audit_rate=0.10,
    ),
)

res = se.evaluate(candidate, candidate_id="cand_01", context="conservative")
if res.exited_early:
    print(se.format_asi(res))
```

#### Zero-overhead benchmark sharding on remote GPU workers (sans-I/O)

Distributed schedulers such as Modal, Ray, Slurm, and Celery work best without serializing Python closures. Step through each candidate with `start`, `next_action`, `record_probe`, and `finish`. Setting `shard_weight` tells `SpecEval` that sequential shards sum to the exact full benchmark score with zero redundant evaluations on surviving candidates.

```python
from epistemicevolution import AdaptiveShardSplitter, Probe, SpecEval

# Fit causal item ordering on warmup item-level outcomes (shape: n_warmup x 64).
# Pass optional groups=regime_labels to stratify every regime proportionally across early shards.
shards = AdaptiveShardSplitter(n_items=64, shard_sizes=(16, 16, 32), groups=item_regimes).fit(warmup_outcomes).shards()

probes = [
    Probe("prose_kl", cost_prior=2.7, hard_max=0.045),
    Probe("tf_nll", cost_prior=1.8),
    Probe("shard_q1", cost_prior=13.0, shard_weight=0.25),
    Probe("shard_q2", cost_prior=13.0, shard_weight=0.25, depends_on=("shard_q1",)),
    Probe("shard_rest", cost_prior=20.0, shard_weight=0.50, depends_on=("shard_q2",)),
]

se = SpecEval(probes, score_bounds=(0.0, 100.0), alpha=0.05, audit_rate=0.10)

sess = se.start(candidate_id="g03_c02", context="dora|muon")
while True:
    action = se.next_action(sess)
    if action.kind == "finish":
        break
    val, elapsed_s = run_on_remote_gpu(action.probe_name, candidate)
    se.record_probe(sess, action.probe_name, val, cost=elapsed_s)

result = se.finish(sess)
```

#### Mid-run probe co-evolution and expected-value exits

- **Co-evolve new cheap probes mid-run:** Inspect surrogate blind spots with `se.surrogate_blindspots(top_k=5)`, register a synthesized cheap probe with `se.register_probe(probe, trial_budget=8)`, backfill historical candidates safely with `se.backfill_probe(...)` (marked in-sample by default so new probes must earn out-of-sample conformal coverage before pruning), and retire weak probes via `se.retire_probe(...)`.
- **Cost-aware expected-value exits:** Default `exit_mode="conformal"` enforces a strict finite-sample upper confidence bound (`UCB < tau`). Opt into `exit_mode="expected_value"` (e.g., `ev_ratio=0.25`) to compute distribution-free conformal expected improvement per unit of remaining cost $\widehat{\text{EI}}(x;\tau) / C_{\text{rem}}(x)$ and prune tightly clustered near-frontier variants whose expected upside does not justify remaining evaluation cost. Call `se.diversity_stats()` to detect when proposals collapse in spread without improving the frontier.

---

## Detailed Engineering Showdowns

### Showdown 1: Online Cache Replacement Policy (`LRU` → Belady `OPT`)

Optimizers evolved pure-Python $O(1)$ online cache admission and eviction policies (`CachePolicy`) across `300` development and `300` strictly disjoint sealed holdout traces (`45,000` accesses per trace = `13.5M` accesses per full evaluation) spanning 6 systems workloads (`scan_polluted`, `looping_cyclic`, `zipf_heavy_tail`, `phase_shift`, `correlated_burst`, and `multi_tenant_mixed`). The simulator owns the resident set (strict online access, zero future lookahead), scoring `50.0` at `LRU` parity and `100.0` at Belady's offline optimal (`OPT`). Every arm started from the same 12 classic policies (`FIFO`, `LRU`, `MRU`, `CLOCK`, `LFU`, `Aging-LFU`, `SLRU`, `2-Hit`, `2Q`, `ARC`, `S3-FIFO`, `W-TinyLFU`; best starter `S3-FIFO = 69.28 / 100`) under an equal `600`-second evaluation CPU budget (`18` → `36` → `246` zero-overhead causal IRT shards, Stage-1 `R² = 0.984`).

![Online Cache Replacement Showdown](docs/cache_eviction_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Belady OPT Gap Closed | Miss Reduction vs. `LRU` | Valid Policies | Oracle-Verified CPU Speedup | Trace Speedup | Oracle Missed Top-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`EpistemicEvolution` (`deductive`, 3-seed mean / peak)** | **78.14** *(peak **80.79**)* | **71.0%** *(peak **72.3%**)* | **27.4%** *(peak **27.9%**)* | 20–42 | Specialist-gated | — | — |
| **`SpecEvolve` (`evolutionary`, Conformal Cascade)** | **79.11** | 70.7% | 27.3% | **102** | **3.65×** (`2.76×` improving) | **2.41×** | **2 / 64 (3.1%)** |
| `GEPA-Curator` (Uncalibrated Minibatch) | 77.09 | 62.1% | 24.0% | 55 | 2.12× | 2.39× | 7 / 34 (20.6%) |
| `AdaEvolve` (Full 300-Trace Eval) | 73.85 | 66.2% | 25.5% | 31 | 1.00× | 1.00× | 0 / 0 |
| `OpenEvolve` (Full 300-Trace Eval) | 72.03 | 60.3% | 23.3% | 23 | 1.00× | 1.00× | 0 / 0 |

`SpecEvolve` evaluated **`3.3×–4.4×` more valid policies** than full-evaluation baselines in the same 10-minute CPU budget—cutting **72.6%** of evaluation CPU overall (**3.65×**, `605s` vs. `2,208s` oracle full CPU) while holding missed top-4 to **2 / 64 (3.1%)** with **0** missed `#1` winners (vs. **7 / 34 = 20.6%** for `GEPA-Curator`). With paired specialist-preserving early exits (`v3.1`), `EpistemicEvolution` pruned 29 weak Crucibles in `1.0–1.3 s` each across 3 seeds (`78.14 ± 2.31` mean) and reached **`80.79`** on seed 43 (while standalone `EmpiricalDeductionEngine v1` reached **`82.01`**).

---

### Showdown 2: NVIDIA L4 GPU Triton 4-Bit Linear Kernels (`W4A16`)

Optimizers evolved fused group-wise `W4A16` (4-bit packed integer weights × FP16 activations) linear kernels from scratch in Triton on NVIDIA L4 GPUs (`228.3 GB/s` empirical memory bandwidth, `61.2 TFLOPS` FP16 Tensor Cores) with strict AST + runtime cuBLAS bans (`torch.mm`, `matmul`, `F.linear`, `torch.compile`, and `triton.autotune` all forbidden) and FP32 numerical verification on every shape. Every optimizer started from the exact same 12 starter kernels (`45.32 / 100` holdout, `1.43×` vs. `torch.compile`) under an equal `480`-second GPU evaluation budget across 64 development shapes spanning 6 LLM inference regimes (`decode_bs1`, `decode_small`, `decode_med`, `prefill_std`, `aspect_extreme`, `odd_unaligned`), scored on 64 strictly disjoint sealed holdout shapes (`50.0` = `torch.compile`, `100.0` = empirical L4 roofline).

![NVIDIA L4 GPU Triton W4A16 Showdown](docs/triton_w4a16_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Speedup vs. `torch.compile` | Share of L4 Roofline | Valid Kernels | Oracle-Verified GPU Speedup | Shape Speedup | Oracle Missed Top-4 | Arm Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EpistemicEvolution` (Cycle-0 `evolutionary` / `SpecEvolve`)** | **76.59** | **7.84×** | **57.3%** | **30** | **1.40×** | **1.28×** | **0 / 8 (0.0%)** | 13.0 |
| `GEPA-Curator` (Uncalibrated Minibatch) | 73.21 | 6.84× | 51.3% | 15 | 1.14× | 1.19× | 1 / 3 (33.3%) | 10.6 |
| `OpenEvolve` (Full 64-Shape Eval) | 70.23 | 6.01× | 45.6% | 21 | 1.00× | 1.00× | 0 / 0 | 11.9 |
| `AdaEvolve` (Full 64-Shape Eval) | 68.27 | 5.43× | 42.5% | 15 | 1.00× | 1.00× | 0 / 0 | 11.3 |

Because per-variant Triton JIT compilation takes `2–4 s` regardless of how few shapes a probe tests, Cycle-0 routing locks straight into the `evolutionary` backbone (`3/3` trials, `0 s` probe cost). Exiting 8 weak kernels after the 12-shape first stage saved **28.7%** of real L4 GPU time (**1.40×** oracle-verified GPU speedup) with **0 / 8 (0.0%)** missed top-4 kernels, reaching **`7.84×`** over `torch.compile` (`57.3%` of L4 roofline).

---

### Showdown 3: 400-Stream Multi-Modal Lossless Data Compression

Optimizers evolved pure Python + NumPy lossless data compressors from scratch (no prebuilt compression libraries such as `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification. Every optimizer shared the same Generation-0 starter archive (`39.57 / 100` dev, `39.48 / 100` sealed holdout), the same 400 development streams and 400 sealed holdout streams (`128 KB` each across 8 data modalities, normalized so `lzma -6` parity = `75.0 / 100`), and an equal `3,000`-second evaluation CPU budget (`16` → `32` → `352` zero-overhead causal IRT shards; Stage-1 `R² = 0.9991`).

![400-Stream Multi-Modal Data Compressor Showdown](docs/codec_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Compressed Size (MB, 52.4 MB raw) | Smaller Than `lzma -6` | Valid Programs | Eval CPU Used (s) | Oracle-Verified CPU Speedup | Oracle Missed Top-4 | Wall Time (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`EpistemicEvolution` (Cycle-0 `deductive`, `v3`)** | **79.67** | — *(5.75× mean ratio)* | — | 25 | 3,004 | Specialist-gated | — | 206.0 |
| **`SpecEvolve` (`evolutionary`, Conformal Cascade)** | **76.65** | **17.62** | **12.0%** | **62** | 3,010 | **1.19×** (`1.45×` streams) | **0 / 20 (0.0%)** | 87.2 |
| `AdaEvolve` (Full 400-Stream Eval) | 76.48 | 17.77 | 11.3% | 51 | 3,008 | 1.00× | 0 / 0 | 89.9 |
| `OpenEvolve` (Full 400-Stream Eval) | 76.30 | 17.71 | 11.6% | 39 | 3,040 | 1.00× | 0 / 0 | 77.0 |
| `GEPA-Curator` (Uncalibrated Minibatch) | 75.88 | 18.04 | 9.9% | 61 | 3,036 | 1.02× | 0 / 1 (0.0%) | 86.5 |

Because pure-Python NumPy entropy and residual probes run in a few seconds against a slow 400-stream full evaluation, Cycle-0 locks `deductive` (`3/3` trials). `EpistemicEvolution` reached **`79.67 / 100`** sealed holdout (**`+3.02` points** ahead of `SpecEvolve` and **`+3.19` to `+3.79` points** ahead of `AdaEvolve`, `OpenEvolve`, and `GEPA-Curator`), including a textbook Crucible-specialist → archive-crossover relay on Cycles 53–54 (`78.48 → 79.52` dev / `79.67` holdout). For tighter wall-clock or call budgets (`87.2 min`, `66` calls), standalone `SpecEvolve` still beats all three evolutionary rivals (`76.65`, **12.0% smaller than `lzma -6`**, **0 / 20** missed top-4).

---

## Three Ways Naive Early-Exit Fails and How SpecEval Prevents Each

### 1. Candidate families fail in opposite ways → learned probe order per context

Aggressive candidates may fail through KL divergence on `probe_a`, while conservative candidates stall on loss in `probe_b`. Any fixed probe order runs the wrong cheap test first on half the stream. `AdaptiveVOIPolicy` tracks how often each probe catches duds within each candidate family (`context`), estimates how much each remaining probe cuts leave-one-out prediction error per unit of runtime cost, and runs the probe with the highest expected net savings first.

### 2. External proxies tax winning candidates → zero-overhead causal IRT shards

An external cheap proxy adds extra work to every candidate that survives to full evaluation. When the full benchmark averages over individual test items or cross-validation folds, `AdaptiveShardSplitter` splits those items into sequential additive shards (`shard_1`, `shard_2`, `shard_rest`) ranked by Item Response Theory (IRT) corrected item-total discrimination, orthogonal residual diversity, optional regime stratification (`groups`), and optional per-item runtime cost. Once a candidate completes the first shard, `SpecEval` predicts only the unobserved remainder and adds the exact score already measured on completed shards with zero shrinkage.

### 3. Unusual breakthroughs fool simple proxies → Studentized leverage bounds and unbiased audits

Hand-written early-exit rules fail most dangerously when an out-of-distribution (OOD) breakthrough arrives late in a run. `SpecEval` computes exact analytical Sherman-Morrison leave-one-out residuals and scales each prediction interval by its Mahalanobis leverage, refusing to prune candidates with extreme standardized inputs ($|z| > 4.0$) or unseen contexts via indirect proxies. A configurable random fraction (`audit_rate`) of would-be early exits runs to full completion with Horvitz-Thompson importance weighting, removing selection bias from the calibration set and exposing surrogate blind spots live.

---

## Local Reproducible Checks (`benchmarks/run_benchmarks.py`)

Run `python benchmarks/run_benchmarks.py` to reproduce the three synthetic unit regimes locally on the current library version:

| Local Check | Policy | Speedup | Cost Saved | Top-1 Found | Top-K Recall | Empirical False-Negative Rate |
|---|---|---:|---:|:---:|---:|---:|
| **1. Context-flipping failure modes** (`n=120`) | `AlwaysFullPolicy` | 1.00× | 0.0% | Yes | 1.00 | — |
| | `FixedCascade (A -> B)` | 1.42× | 29.5% | Yes | 1.00 | 0.000 |
| | `FixedCascade (B -> A)` | 1.07× | 6.7% | Yes | 1.00 | 0.046 |
| | **`AdaptiveVOIPolicy`** | **1.98×** | **49.5%** | **Yes** | **1.00** | **0.000** |
| **2. Zero-overhead 64-item sharding** (`n=100`, causal IRT) | `AlwaysFullPolicy` | 1.00× | 0.0% | Yes | 1.00 | — |
| | `AdaptiveVOI` (naive order) | 1.26× | 20.5% | Yes | 0.60 | 0.095 |
| | **`AdaptiveVOI` (causal IRT)** | **1.90×** | **47.2%** | **Yes** | **1.00** | **0.000** |
| **3. OOD breakthrough survival** (`n=100`, OOD #1 at `i=75`) | `FixedCascade` (no OOD guard) | 2.94× | 66.0% | No | 0.67 | 0.056 |
| | `AdaptiveVOI` (no leverage / ctx guard) | 2.94× | 66.0% | No | 0.67 | 0.056 |
| | **`AdaptiveVOI` (full guard)** | **2.38×** | **58.0%** | **Yes** | **1.00** | **0.000** |

---

## How the Statistical Engine Stays Calibrated and Fast

Every component in `epistemicevolution` runs in pure Python standard library math and is designed to generalize across unseen optimization domains without hand-tuned heuristics:

- **Outlier-resistant conformal regression:** For each observed probe subset, `ConformalSurrogate` fits standardized Smooth Schweppe-Tukey Ridge regression with soft-log compression on extreme input spikes ($\pm 5\sigma$) for point prediction while computing leverage and out-of-distribution distance on uncompressed features. Calibration residuals remain exact and unclipped so finite-sample conformal coverage holds even when catastrophic failures appear in the archive.
- **Guarded nonlinearities and bounded heteroscedasticity:** Context intercepts, context-specific slopes, monotone `signed_log1p` transforms, interior-vertex support-clamped quadratics, anti-collinear pairwise interactions ($|r| < 0.60$), and bounded $[0, 1]$ Nyström RBF features activate only when they reduce leave-one-out MSE without widening the upper conformal quantile. Bounded targets (`score_bounds=(lo, hi)`) use a concave Bernoulli variance envelope that tightens near score boundaries, while unbounded targets stay cleanly homoscedastic.
- **Drift adaptation and multi-stage safety:** Passive Welch change-point Non-exchangeable Conformal Prediction (NexCP, Barber et al. 2023) reweights calibration residuals under upward distribution shifts, and a degrees-of-freedom guard prevents post-reset collapse on nonlinear bases. An opt-in exceedance-only Page CUSUM (`online_drift_adaptation=True`) handles streaming regime flips without false alarms on stationary runs. Multi-stage cascades apply sequential alpha-spending (`stage_alpha_power=0.25`) to control cumulative false negatives across screening stages, and `warmup_aux_cost_cap=0.45` skips optional auxiliary probes costlier than target evaluation during warmup.
- **Sub-millisecond caching and chronological replay:** Single-context deduplication, lazy normal-equation inversion, $O(d^2/2)$ triangular forward-solve leverage, and exact subset-fit surrogate caching keep pure-Python decision overhead sub-millisecond. Before deploying a cascade on expensive hardware, call `replay_archive` or `compare_policies` to measure exact savings, Top-K recall, and empirical false-negative rate chronologically on past logs.
