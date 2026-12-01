# SpecEvolve

**Zero-dependency evolutionary optimization powered by speculative conformal evaluation cascades (`SpecEvolve`), also usable as a standalone adaptive evaluator (`SpecEval`) under any external optimizer.**

Evolutionary and hyperparameter search loops spend most of their compute scoring weak candidates that cannot beat the current frontier. `SpecEvolve` couples a high-diversity evolutionary optimizer (MAP-Elites niches, per-slice specialist islands, Pareto complementary crossover, and anti-clustering) with `SpecEval`, a calibrated speculative evaluation cascade that runs cheap probes or early benchmark shards first and stops weak candidates early only when an empirically calibrated upper confidence bound falls below the frontier threshold.

Across **four head-to-head evolutionary engineering showdowns** against `AdaEvolve`, `OpenEvolve`, and `GEPA-Curator` (identical proposer LLM, whole-program prompts, equal evaluation compute budgets, and 100% ground-truth oracle audits of all 185 early exits), `SpecEvolve` beat both full-evaluation rivals on **all 4 / 4 domains** (**#1** on 3 / 4, **#2** on the 4th), delivered **`1.19×–3.65×`** oracle-verified compute speedup, and held missed top-4 candidates to **`2 / 110 (1.8%)`** with **`0 / 110 (0.0%)`** missed `#1` frontier winners—**`13.9×` safer** than `GEPA-Curator`'s **`19 / 75 (25.3%)`** uncalibrated minibatch miss rate:

![SpecEvolve 4-Domain Speedup and 100% Oracle Safety](docs/portfolio_4showdowns.png)

| Showdown Domain | Physical Ceiling | `SpecEvolve` Sealed Holdout | Best Full-Eval Baseline | `GEPA-Curator` Holdout | `SpecEvolve` Oracle Speedup | Oracle Missed Top-4 (`SpecEvolve` vs. `GEPA`) |
|---|---|---:|---:|---:|---:|---:|
| **1. Online Cache Replacement** (`300` traces, 10m CPU) | Belady offline `OPT` (`100`) | **#1 · 79.11** (`70.7%` OPT gap) | 73.85 (`AdaEvolve`) | 77.09 | **3.65×** (`2.76×` improving) | **2 / 64 (3.1%)** vs. 7 / 34 (20.6%) |
| **2. GPU Triton `W4A16` Kernels** (`64` shapes, 8m L4 GPU) | Empirical L4 roofline (`100`) | **#1 · 7.84×** vs `torch.compile` | 6.01× (`OpenEvolve`) | 6.84× | **1.40×** GPU | **0 / 8 (0.0%)** vs. 1 / 3 (33.3%) |
| **3. Lossless Multi-Modal Codec** (`400` streams, 50m CPU) | Shannon bound (`12.56 MB`) | **#1 · 76.65** (`-12.0%` vs `lzma`) | 76.48 (`AdaEvolve`) | 75.88 | **1.19×** CPU (`1.45×` streams) | **0 / 20 (0.0%)** vs. 0 / 1 (0.0%) |
| **4. Flexible Job-Shop Scheduling** (`180` shops, 12m CPU) | Provable makespan LB (`100`) | **#2 · 60.03** (`-15.1%` makespan) | 59.04 (`OpenEvolve`) | **61.37** | **1.35×** CPU | **0 / 18 (0.0%)** vs. 11 / 37 (29.7%) |
| **Pooled (100% Oracle Audited)** | **4 / 4 ahead of full-eval** | **#1 on 3 / 4 · #2 on 4th** | — | — | **`1.19×–3.65×`** | **2 / 110 (1.8%)** vs. **19 / 75 (25.3%)** |

The library is pure Python (`>=3.10`) with zero runtime dependencies, so it drops directly into remote GPU workers, CI pipelines, and LLM-driven code or prompt evolution loops.

---

## Live Showdown 1: Online Cache Replacement Policy (`LRU` → Belady `OPT`)

Four optimizers evolved pure-Python $O(1)$ online cache admission and eviction policies (`CachePolicy`) across `300` development and `300` strictly disjoint sealed holdout traces (`45,000` accesses per trace = `13.5M` accesses per full evaluation) spanning 6 systems workloads (`scan_polluted` with 1- and 2-pass scans, `looping_cyclic` exceeding cache capacity, `zipf_heavy_tail`, `phase_shift`, `correlated_burst`, and `multi_tenant_mixed`). The simulator itself owns the resident set (strict online access, zero future lookahead), scoring `50.0` at `LRU` parity and `100.0` at Belady's omniscient offline optimal (`OPT`). Every arm started from the same 12 classic policies (`FIFO`, `LRU`, `MRU`, `CLOCK`, `LFU`, `Aging-LFU`, `SLRU`, `2-Hit`, `2Q`, `ARC`, `S3-FIFO`, `W-TinyLFU`; best starter `S3-FIFO = 69.28 / 100`, closing `43.9%` of the gap to Belady `OPT`) under an equal `600`-second evaluation CPU budget (`18` → `36` → `246` zero-overhead causal IRT shards, Stage-1 `R² = 0.984`).

![SpecEvolve Online Cache Replacement Showdown](docs/cache_eviction_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Belady OPT Gap Closed | Miss Reduction vs. `LRU` | Valid Policies | Oracle-Verified CPU Speedup | Trace Speedup | Oracle Missed Top-4 | API Spend (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpecEvolve` (Conformal Cascade)** | **79.11** | **70.7%** | **27.3%** | **102** | **3.65×** (`2.76×` improving) | **2.41×** | **2 / 64 (3.1%)** | `$0.40` |
| `GEPA-Curator` (Uncalibrated Minibatch) | 77.09 | 62.1% | 24.0% | 55 | 2.12× | 2.39× | 7 / 34 (20.6%) | `$0.27` |
| `AdaEvolve` (Full 300-Trace Eval) | 73.85 | 66.2% | 25.5% | 31 | 1.00× | 1.00× | 0 / 0 | `$0.14` |
| `OpenEvolve` (Full 300-Trace Eval) | 72.03 | 60.3% | 23.3% | 23 | 1.00× | 1.00× | 0 / 0 | `$0.10` |

`SpecEvolve` evaluated **`3.3×–4.4×` more valid policies** than full-evaluation baselines in the exact same 10-minute CPU budget—cutting **72.6%** of evaluation CPU overall (**3.65×**, `605s` vs. `2,208s` oracle full CPU) and **63.8%** strictly during its improving phase (**2.76×**, reaching `79.11` in `232.5s` vs. `591s` for `GEPA-Curator`)—while holding missed top-4 to **2 / 64 (3.1%)** with **0** missed `#1` winners (vs. **7 / 34 = 20.6%** for `GEPA-Curator`). Its winning crossover policy (`g08_s2_0031`) combined bit-packed CLOCK + hit-count metadata, lazy $O(1)$ epoch-halved ghost frequencies on phase shifts, a burst-regret doorkeeper that disables scan bypass on short-lived bursts (`70.9` vs. `41.5`/`42.1` for `AdaEvolve`/`OpenEvolve`), and MRU loop-pinning in the main queue (`94.1 / 100` on cyclic loops).

---

## Live Showdown 2: NVIDIA L4 GPU Triton 4-Bit Linear Kernels (`W4A16`)

Four optimizers evolved fused group-wise `W4A16` (4-bit packed integer weights × FP16 activations) linear kernels from scratch in Triton on NVIDIA L4 GPUs (`228.3 GB/s` empirical memory bandwidth, `61.2 TFLOPS` FP16 Tensor Cores) with strict AST + runtime cuBLAS bans (`torch.mm`, `matmul`, `F.linear`, `torch.compile`, and `triton.autotune` all forbidden) and FP32 numerical verification on every shape. Every optimizer started from the exact same 12 starter kernels (best `45.32 / 100` holdout, `1.43×` vs. `torch.compile`), used identical whole-program prompts and an equal `480`-second GPU evaluation budget across 64 development shapes spanning 6 LLM inference regimes (`decode_bs1`, `decode_small`, `decode_med`, `prefill_std`, `aspect_extreme`, `odd_unaligned`), and was scored on 64 strictly disjoint sealed holdout shapes (`50.0` = `torch.compile`, `100.0` = empirical L4 physical roofline).

`SpecEvolve` stratified the 64 development shapes into three zero-overhead causal IRT shards (`12` → `12` → `40` shapes, 2 per regime in Stage 1; `R² = 0.966`, `RMSE = 1.49`), reusing one compiled Triton module cache across stages so surviving kernels paid zero extra JIT cost. Every early-exited kernel across every arm was re-evaluated on all 64 development shapes on L4 GPUs after the run.

![SpecEvolve NVIDIA L4 GPU Triton W4A16 Showdown](docs/triton_w4a16_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Speedup vs. `torch.compile` | Share of L4 Roofline | Valid Kernels | Oracle-Verified GPU Speedup | Shape Speedup | Oracle Missed Top-4 | Arm Wall Time (min) | API Spend (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpecEvolve` (Conformal Cascade)** | **76.59** | **7.84×** | **57.3%** | **30** | **1.40×** | **1.28×** | **0 / 8 (0.0%)** | 13.0 | `$0.10` |
| `GEPA-Curator` (Uncalibrated Minibatch) | 73.21 | 6.84× | 51.3% | 15 | 1.14× | 1.19× | 1 / 3 (33.3%) | 10.6 | `$0.05` |
| `OpenEvolve` (Full 64-Shape Eval) | 70.23 | 6.01× | 45.6% | 21 | 1.00× | 1.00× | 0 / 0 | 11.9 | `$0.09` |
| `AdaEvolve` (Full 64-Shape Eval) | 68.27 | 5.43× | 42.5% | 15 | 1.00× | 1.00× | 0 / 0 | 11.3 | `$0.06` |

Because slower, poorly tiled GPU kernels take `3×–5×` longer per shape (`17–60s` full eval vs. `7–12s` for strong kernels), exiting 8 weak kernels after the 12-shape first stage saved **28.7%** of real L4 GPU time (**1.40×** oracle-verified GPU speedup, larger than the **1.28×** shape-count speedup) with **0 / 8 (0.0%)** missed top-4 kernels—whereas `GEPA-Curator`'s uncalibrated 12-shape gate dropped **1 / 3 (33.3%)** top-4 kernels (`63.84` oracle score vs. `46.58` top-4 bar). `SpecEvolve` reached **`6.83×`** (`72.75`) in **`213s`** of GPU time (`2.3×` faster than `GEPA-Curator`'s final `497s` result) and finished at **`7.84×`** by evolving a nibble-plane Tensor Core GEMM (`tl.dot` over single-load `int32` packed tiles with `evict_first`, fused `-zeros * scales`, split-K reduction without `atomic_add`, and pipelined `BLOCK_KP=32` prefill), leading 5 of 6 regimes and opening a **`+13.4` percentage-point** L4 roofline lead on compute-bound prompt prefill (`52.6%` vs. `39.2%`).

---

## Live Showdown 3: 400-Stream Multi-Modal Lossless Data Compression

To test end-to-end evolutionary search on a hard, non-saturating engineering task, four optimizers evolved pure Python + NumPy lossless data compressors from scratch (no prebuilt compression libraries such as `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification. Every optimizer shared the exact same code-proposing LLM, whole parent programs in every prompt, a generous `96,000`-token output limit (`0` reply cut-offs across all four arms), the same Generation-0 starter archive (`39.57 / 100` development, `39.48 / 100` sealed holdout), the same 400 development streams and 400 sealed holdout streams (`128 KB` each across 8 data modalities, normalized so `lzma -6` parity = `75.0 / 100`), and an equal `3,000`-second evaluation CPU budget.

`SpecEvolve` stratified the 400 development streams into three zero-overhead causal Item Response Theory (IRT) shards (`16` → `32` → `352` streams = exact 400-stream score on surviving programs; Stage-1 `R² = 0.9991`). Every early exit across every arm was audited after the run on all 400 streams against the ground-truth oracle.

![SpecEvolve 400-Stream Multi-Modal Data Compressor Showdown](docs/codec_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Compressed Size (MB, 52.4 MB raw) | Smaller Than `lzma -6` | Valid Programs | Eval CPU Used (s) | Oracle-Verified CPU Speedup | Stream Speedup | Oracle Missed Top-4 | Wall Time (min) | API Spend (USD) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpecEvolve` (Conformal Cascade)** | **76.65** | **17.62** | **12.0%** | **62** | 3,010 | **1.19×** | **1.45×** | **0 / 20 (0.0%)** | 87.2 | `$0.78` |
| `AdaEvolve` (Full 400-Stream Eval) | 76.48 | 17.77 | 11.3% | 51 | 3,008 | 1.00× | 1.00× | 0 / 0 | 89.9 | `$0.62` |
| `OpenEvolve` (Full 400-Stream Eval) | 76.30 | 17.71 | 11.6% | 39 | 3,040 | 1.00× | 1.00× | 0 / 0 | 77.0 | `$0.49` |
| `GEPA-Curator` (Uncalibrated Minibatch) | 75.88 | 18.04 | 9.9% | 61 | 3,036 | 1.02× | 1.02× | 0 / 1 (0.0%) | 86.5 | `$1.01` |

Under whole-program prompts with zero reply cut-offs, all four optimizers surpassed `lzma -6` (`75.0`, `20.02 MB`), and `SpecEvolve` finished **#1** on both the benchmark score (**76.65 / 100**, `-0.01` dev-to-holdout gap) and exact compressed corpus size (**17.62 MB**, **12.0% smaller than `lzma -6`**, cutting **32.2%** of `lzma -6`'s coding waste above the analytical Shannon entropy bound of `12.56 MB`). Across `62` valid programs (`42` full evaluations, `20` early exits), `SpecEvolve` saved **31.0%** of stream evaluations (**1.45×** overall, **1.54×** post-warmup) and **15.8%** of evaluation CPU (**1.19×** overall: `3,010s` actual vs. `3,576s` oracle full CPU; **1.21×** post-warmup; **1.17×** across the first `61` programs through its peak), while running faster in wall-clock time than `AdaEvolve` (`87.2` vs. `89.9` min) and cheaper in LLM API spend than `GEPA-Curator` (`$0.78` vs. `$1.01`). Every pruned candidate (**20 / 20**) exited after the 16-stream first stage (`4%` of full evaluation cost) with **0 / 20 (0.00%)** missed top-4 and **0** missed `#1` frontier candidates.

`SpecEvolve` improved the frontier in 15 of 16 generations across all four evolutionary roles—crossing `lzma -6` at `1,119s` (`75.33`), passing `76.0` at `1,442s` via complementary crossover, jumping to `76.60` via a per-slice `financial_ticks` specialist (`83.71`, within `0.43` points of the Shannon bound), and peaking at **76.65** in Generation 16 by merging adaptive byte-plane entropy coding with real-encoded transform and MED image selection—beating `lzma -6` on **6 of 8** sealed holdout modalities and taking **#1** among all four optimizers on Financial Ticks (`83.71`), 16-bit Audio (`81.25`), and Float32 Telemetry (`67.15`, `+3.47` to `+4.74` ahead of every rival).

---

## Install

Install directly from GitHub with zero third-party runtime dependencies:

```bash
pip install git+https://github.com/ShinMegamiBoson/specevolve.git
```

For local development and unit tests:

```bash
git clone https://github.com/ShinMegamiBoson/specevolve.git
cd specevolve
pip install -e ".[dev]"
pytest
```

> **Upgrading from `speceval`?** `specevolve` ships a full `speceval` compatibility alias (`import speceval` and `from speceval import SpecEval, SpecEvolve` resolve to the exact same objects), so existing code continues working unchanged.

---

## Three Ways to Use It

1. **Primary default mode — `SpecEvolve` (evolutionary optimizer + speculative cascade):** Best default for general code, prompt, hyperparameter, and GPU-kernel optimization. Works with any candidate type via `probes` + `propose_fn`, stays 2×–4× faster in wall-clock and 3×–6× cheaper in LLM API spend, and requires no diagnostic sandbox.
2. **Auto-routed scientific + evolutionary mode — `EpistemicEvolution` (when you have a `DomainAdapter` diagnostic sandbox):** Runs a single upfront Cycle-0 domain classification call (backed by an empirical Cycle-1 timing guard if it picks `deductive`): on compiled/GPU or tight-budget domains it locks straight into full-speed `SpecEvolve` at `0 s` probe cost; on slow-eval domains with cheap, mechanistically inspectable diagnostics it runs full `EmpiricalDeductionEngine` (2-stage parallel prototypes, Two-Layer Working Theory, Crucible paradigm switches) coupled to unmodified `SpecEvolve` crossover and paired specialist-preserving `SpecEval` early exits.
3. **Standalone evaluator — `SpecEval`:** Drop-in calibrated speculative evaluation cascade underneath any external optimizer (GEPA, AlphaEvolve, OpenEvolve, Optuna, DSPy, or a custom sweep).

### Way 1: Evolutionary Optimization with `SpecEvolve`

Speculative evaluation delivers its largest speedups when proposals span genuinely different ideas: failed swings exit cleanly at a fraction of full evaluation cost, freeing compute to run more generations and discover breakthroughs. `SpecEvolve` pairs `SpecEval` with a zero-dependency diversity-preserving evolutionary loop:

- **Role-balanced MAP-Elites, auto-AST niching, and anti-clustering:** Each generation allocates explicit `exploit`, `niche`, `crossover`, and clean-slate `explore` slots (hiding the incumbent champion's payload on `explore` slots so reflective LLMs cannot clone it), automatically clusters Python code into adaptive structural AST niches (`ast_structural_features` + warm-started Welford K-Means when no `niche_fn` or `context` is supplied), tracks per-context and per-probe specialist elites automatically, and escalates exploration whenever `diversity_stats()["clustering_detected"]` fires.
- **Per-slice specialist islands and Pareto complementary crossover:** Tracks independent per-slice / per-regime specialist elites (`slice_scores_fn` / `ProbeOutput.meta["slice_scores"]`, exposed on `result.slice_elites`) routed via upper-confidence-bound bandits (UCB1) alongside per-item and multi-objective Pareto fronts, pairing the overall leader with the specialist that solves the most cases the leader failed (`ctx.complementary_items`).
- **Failure-slice reflection, recurring error memory, and component-focused mutation:** Formats early-exit diagnostics, concrete failing traces (`failure_traces_fn` / `ProbeOutput.meta["failure_traces"]`), lowest-scoring items (`ctx.worst_items`), and a persistent domain-agnostic recurring failure-mode ledger (`error_signature`, `ctx.recurring_errors`) directly inside `ctx.to_prompt_context()`, and rotates `ctx.focus_component` across mutation slots for multi-component dictionary payloads.
- **Trajectory-aware advisor and two-tier Speculator + sparse Navigator mode:** Synthesizes region-level search progress (`evo.trajectory_digest()` — leaders, improving, saturated, and under-explored niches, formatted via `format_trajectory_digest`), supports an iterative periodic `advisor_fn(digest, previous_advice)` that refines durable lessons across generations (`ctx.advisor_notes`), and lets `evo.run(cheap_speculator, navigator=frontier_model, navigator_interval=5)` pair cheap high-volume speculative generation with sparse frontier paradigm-shift interventions—combining speculative generation and speculative evaluation in one zero-dependency loop.
- **Zero-cost novelty filtering and improvement-velocity adaptation:** Rejects near-clones against both the archive and earlier candidates in the same batch before spending any evaluation compute via pure-Python unigram/bigram Jaccard similarity (`max_similarity=0.88` plus a differing-shingle floor on parent-guided edits so multi-line edits on large programs are preserved, or custom `similarity_fn`), tracks Adam-style global and per-island improvement velocity, supports multi-model proposer routing (`{"fast": ..., "deep": ...}`) via cost-normalized UCB1, and accepts an optional `meta_guidance_fn` for strategic pivots on stall.
- **Crash-safe resumable journaling and distributed `ask` / `tell`:** Append-only JSONL `journal_path` (plus companion `SpecEval` ledger) restores cleanly across restarts, `timeout_s` and `cost_budget` enforce hard stops, `catch_exceptions=True` converts proposer/evaluator crashes into reflective feedback, and sans-I/O `ask()` / `tell()` supports any external scheduler.

```python
from specevolve import Candidate, Probe, ProbeOutput, ProposalContext, SpecEvolve, ThresholdSpec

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

### Way 2: Deep Algorithmic Optimization with `EpistemicEvolution` (Opt-In)

When you can expose a fast diagnostic sandbox (`DomainAdapter.run_diagnostic`) alongside your full benchmark, `EpistemicEvolution` pairs `EmpiricalDeductionEngine` with unmodified `SpecEvolve` and `SpecEval`:

- **One-shot Cycle-0 domain picker + Cycle-1 timing backstop (`backbone_mode="auto"`):** Before spending any evaluation compute, one upfront LLM call reads the problem spec, diagnostic sandbox docs, starter stats, and compute/API budgets to pick `evolutionary` vs. `deductive`. Picking `evolutionary` locks immediately at Cycle 0 (`0 s` wasted on calibration probes) into full-speed `SpecEvolve` batches + `<10%`-capped stall Crucibles; picking `deductive` runs Cycle 1 and still checks `3 × cal_diag_s < 0.5 × cal_eval_s` once as a backstop in case probes on an unfamiliar simulator turn out slow. (Set `backbone_mode="timing_only"`, `"deductive"`, or `"evolutionary"` to override explicitly.)
- **Paired specialist-preserving early exit (`evaluate_via_speceval`):** Crucible paradigm leaps and regime-specialist promotions run through `SpecEval` first and override an early exit only when their paired per-shard regime score beats the archive elite on that exact shard—pruning weak Crucibles at `6%–18%` cost while preserving breakthrough specialists (which `SpecEvolve`'s archive crossover then fuses into the global champion).
- **Runtime efficiency visibility & paradigm-switch crossover reset:** Reports per-candidate evaluation runtime on the frontier/track record, warns only when a candidate balloons `>= 1.8×` slower than the fastest valid solver or exceeds `7.5%` of total compute budget, and resets the crossed-specialist ledger whenever a Crucible paradigm switch crowns a new architecture.

Matched-budget comparison across all four showdowns (same proposer model, identical Gen-0 starters, identical compute budgets; `EpistemicEvolution` Cache and Job-Shop averaged over 3 seeds):

| Benchmark (Compute Budget) | Default `SpecEvolve` (Unseen Holdout, 0–100) | `EpistemicEvolution` (Unseen Holdout, 0–100) | Locked Backbone | Typical API Spend (`SpecEvolve` vs. `Epistemic`) |
|---|---:|---:|---|---:|
| **Multi-Modal Codec** (3,000 s CPU) | 76.65 | **79.67** *(+3.02, 5.75× ratio)* | `deductive` | `$0.78` vs. `$2.45` |
| **Online Cache Replacement** (600 s CPU) | **79.11** *(1 seed)* | **78.14 ± 2.31** *(3 seeds; peak **80.79**)* | `deductive` | `$0.40` vs. `$1.15` |
| **GPU Triton `W4A16` Kernels** (480 s L4 GPU) | **76.59** | 72.94 *(6.83× vs `torch.compile`)* | `evolutionary` | `$0.10` vs. `$0.13` |
| **Flexible Job-Shop Scheduling** (720 s CPU) | **60.03** | 59.03 ± 0.74 *(3 seeds)* | `deductive` | `$0.25` vs. `$1.74` |

**When to choose which:** Keep default `SpecEvolve` for general tasks, GPU kernels, fast evaluations, or tight API/wall-clock budgets. Opt into `EpistemicEvolution` on slow-evaluation algorithmic domains (such as multi-modal codecs or complex simulators) where sub-second diagnostic experiments let the engine falsify hypotheses before paying full evaluation cost.

```python
from specevolve import EpistemicConfig, EpistemicEvolution, make_anthropic_llm_fn, SpendGuard

spend = SpendGuard(cap_usd=3.00)
llm_fn = make_anthropic_llm_fn(spend)
engine = EpistemicEvolution(
    my_domain_adapter,  # implements DomainAdapter (seed_candidates, run_diagnostic, evaluate_candidate, ...)
    llm_fn,
    EpistemicConfig(eval_cpu_budget_s=600.0, api_cap_usd=3.00, out_dir="runs/epistemic"),
    spend_guard=spend,
)
summary = engine.run()
print(summary["best_dev"], summary["locked_backbone"], summary["n_paradigm_switches"])
```

---

### Way 3: Standalone Speculative Evaluation with `SpecEval`

If you already have an optimizer, evaluation script, or hyperparameter sweep, import `SpecEval` directly and wrap your probes. `SpecEval` brings the draft-then-verify idea of speculative decoding to candidate evaluation: it runs cheap probes first, computes an empirically calibrated upper confidence bound on the final score, and exits early only when that optimistic upper bound still falls below the frontier threshold. When a candidate exits early, `format_asi` summarizes the cheap probe signals as actionable side information (ASI) so reflective optimizers still learn why it failed.

```python
from specevolve import AdaptiveVOIPolicy, Probe, ProbeOutput, SpecEval, ThresholdSpec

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
from specevolve import AdaptiveShardSplitter, Probe, SpecEval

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

Every component in `specevolve` runs in pure Python standard library math and is designed to generalize across unseen optimization domains without hand-tuned heuristics:

- **Outlier-resistant conformal regression:** For each observed probe subset, `ConformalSurrogate` fits standardized Smooth Schweppe-Tukey Ridge regression with soft-log compression on extreme input spikes ($\pm 5\sigma$) for point prediction while computing leverage and out-of-distribution distance on uncompressed features. Calibration residuals remain exact and unclipped so finite-sample conformal coverage holds even when catastrophic failures appear in the archive.
- **Guarded nonlinearities and bounded heteroscedasticity:** Context intercepts, context-specific slopes, monotone `signed_log1p` transforms, interior-vertex support-clamped quadratics, anti-collinear pairwise interactions ($|r| < 0.60$), and bounded $[0, 1]$ Nyström RBF features activate only when they reduce leave-one-out MSE without widening the upper conformal quantile. Bounded targets (`score_bounds=(lo, hi)`) use a concave Bernoulli variance envelope that tightens near score boundaries, while unbounded targets stay cleanly homoscedastic.
- **Drift adaptation and multi-stage safety:** Passive Welch change-point Non-exchangeable Conformal Prediction (NexCP, Barber et al. 2023) reweights calibration residuals under upward distribution shifts, and a degrees-of-freedom guard prevents post-reset collapse on nonlinear bases. An opt-in exceedance-only Page CUSUM (`online_drift_adaptation=True`) handles streaming regime flips without false alarms on stationary runs. Multi-stage cascades apply sequential alpha-spending (`stage_alpha_power=0.25`) to control cumulative false negatives across screening stages, and `warmup_aux_cost_cap=0.45` skips optional auxiliary probes costlier than target evaluation during warmup.
- **Sub-millisecond caching and chronological replay:** Single-context deduplication, lazy normal-equation inversion, $O(d^2/2)$ triangular forward-solve leverage, and exact subset-fit surrogate caching keep pure-Python decision overhead sub-millisecond. Before deploying a cascade on expensive hardware, call `replay_archive` or `compare_policies` to measure exact savings, Top-K recall, and empirical false-negative rate chronologically on past logs.
