# SpecEvolve

**Zero-dependency evolutionary optimization powered by speculative conformal evaluation cascades (`SpecEvolve`), also usable as a standalone adaptive evaluator (`SpecEval`) under any external optimizer.**

Evolutionary and hyperparameter search loops spend most of their compute scoring weak candidates that cannot beat the current frontier. `SpecEvolve` couples a high-diversity evolutionary optimizer (MAP-Elites niches, per-slice specialist islands, Pareto complementary crossover, and anti-clustering) with `SpecEval`, a calibrated speculative evaluation cascade that runs cheap probes or early benchmark shards first and stops weak candidates early only when an empirically calibrated upper confidence bound falls below the frontier threshold.

On a 400-stream multi-modal lossless data compression showdown (3,000 seconds of evaluation CPU per optimizer), `SpecEvolve` cut per-candidate evaluation CPU by **3.41× overall** (**4.08×** post-warmup) and streams by **4.00× overall** (**5.28×** post-warmup) with **0 / 168 (0.00%)** missed top-4 candidates under a 100% ground-truth oracle audit, evaluated **4.6× to 6.9×** more candidates than rival optimizers, and was the **only** system to surpass `lzma -6` (`75.0 / 100`) on 400 sealed holdout streams (**76.37 / 100**). Across four full live-evolution showdowns, `SpecEvolve` has **0 / 261 (0.00%)** oracle-verified missed top-4 exits versus **5 / 41 (12.2%)** for uncalibrated minibatch filtering (which killed two #1 winners).

The library is pure Python (`>=3.10`) with zero runtime dependencies, so it drops directly into remote GPU workers, CI pipelines, and LLM-driven code or prompt evolution loops.

---

## Live Showdown: 400-Stream Multi-Modal Lossless Data Compression

To test end-to-end evolutionary search on a hard, non-saturating engineering task, four optimizers evolved pure Python + NumPy lossless data compressors from scratch (no prebuilt compression libraries such as `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification. Every optimizer shared the exact same code-proposing LLM, the same Generation-0 starter archive (best score `39.58 / 100`), the same 400 development streams and 400 sealed holdout streams (128 KB each across 8 data modalities, normalized so `lzma -6` parity = `75.0 / 100`), and a `3,000`-second evaluation CPU budget.

`SpecEvolve` stratified the 400 development streams into three zero-overhead causal Item Response Theory (IRT) shards (`16` → `48` → `336` streams = exact 400-stream score on surviving candidates). Every single early exit across every arm was audited after the run on all 400 streams against the ground-truth oracle.

![SpecEvolve 400-Stream Multi-Modal Data Compressor Showdown](docs/codec_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Dev Score (out of 100) | Valid Candidates | Eval CPU Used (s) | Oracle-Verified CPU Speedup | Stream Speedup (Overall / Post-Ramp) | CPU Time to Reach 74.0 (s) | Oracle Missed Top-4 (of Early Exits) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpecEvolve` (Conformal Cascade)** | **76.37** | **76.37** | **215** | **2,228**\* | **3.41×** (70.7% saved) | **4.00× / 5.28×** | **751** | **0 / 168 (0.0%)** |
| `GEPA-Curator` (Uncalibrated Minibatch) | 74.28 | 74.28 | 47 | 3,076 | 1.10× (9.2% saved) | 1.11× | 2,243 | 1 / 5 (20.0%) |
| `AdaEvolve` (Full 400-Stream Eval) | 73.91 | 73.91 | 39 | 3,013 | 1.00× | 1.00× | Never | 0 / 0 |
| `OpenEvolve` (Full 400-Stream Eval) | 73.67 | 73.67 | 31 | 3,055 | 1.00× | 1.00× | Never | 0 / 0 |

\* `SpecEvolve` hit its per-arm LLM API spend cap (`$6.00`) with `772` seconds of evaluation CPU budget still unspent. Even after stopping early on API budget, it led every full-CPU rival by `+2.09` to `+2.70` points on sealed holdout (`-0.002` development-to-holdout overfitting gap). Post-warmup (`gen >= 9`), `SpecEvolve` achieved **4.08×** oracle-verified CPU speedup (`75.5%` saved) and exited **168 / 168** pruned candidates right after the 16-stream first stage (`4%` of full cost).

`SpecEvolve` crossed `74.0` in **751s** (`2.99×` faster than `GEPA-Curator`), surpassed `lzma -6` (`75.0`) at **1,076s** via a per-modality specialist niche, and peaked at **76.37** at **1,566s** through a complementary crossover that merged repeat-distance LZ77, Order-1 range Asymmetric Numeral Systems (rANS), and modality-specific audio/telemetry coders—beating `lzma -6` on 5 of 8 sealed holdout modalities (Financial Ticks `83.1`, 16-bit Audio `81.1`, Categorical Events `80.7`, 2D Images `80.4`, Sparse Tensors `79.8`).

### Cumulative 100% Oracle Audit Across Four Live Evolution Showdowns

Across four distinct live evolutionary benchmarks where every early-exited candidate was re-evaluated on the full ground-truth suite afterward, `SpecEvolve`'s conformal calibration produced zero missed frontier candidates while uncalibrated minibatch filtering dropped 12.2% of its exits from the true top-4 (including two #1 winners):

| Live Evolution Showdown | `SpecEvolve` Oracle Missed Top-4 | `SpecEvolve` Eval Speedup | `GEPA-Curator` Oracle Missed Top-4 |
|---|---:|---:|---:|
| Black-Box Function Optimization (BBOB, 5 min) | **0 / 8 (0.0%)** | 1.20× items | 2 / 6 (33.3%, incl. #1 killed) |
| Tabular Machine Learning (5 real datasets) | **0 / 2 (0.0%)** | 1.04× items (#1 on 5/5 datasets) | 2 / 11 (18.2%, incl. #1 killed) |
| Vehicle Routing (200-instance CVRP) | **0 / 83 (0.0%)** | 3.99× items / 3.73× CPU | 0 / 19 (0.0%) |
| Multi-Modal Data Compression (400 streams) | **0 / 168 (0.0%)** | 4.00× items / 3.41× CPU (#1 overall) | 1 / 5 (20.0%) |
| **Cumulative Total** | **0 / 261 (0.00%, 0 missed #1)** | — | **5 / 41 (12.2%, 2 missed #1)** |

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

## Two Ways to Use It

1. **Primary mode — `SpecEvolve` (full evolutionary optimizer + speculative cascade):** Use `SpecEvolve` when you want an end-to-end, LLM-agnostic evolutionary loop that maximizes diversity and evaluation speedup together.
2. **Alternative mode — `SpecEval` (standalone speculative evaluator):** Use `SpecEval` when you already have an outer optimizer (GEPA, AlphaEvolve, OpenEvolve, Optuna, DSPy, or a custom sweep) and want calibrated early exits, zero-overhead benchmark sharding, and partial diagnostic feedback underneath it.

### Way 1: Evolutionary Optimization with `SpecEvolve`

Speculative evaluation delivers its largest speedups when proposals span genuinely different ideas: failed swings exit cleanly at a fraction of full evaluation cost, freeing compute to run more generations and discover breakthroughs. `SpecEvolve` pairs `SpecEval` with a zero-dependency diversity-preserving evolutionary loop:

- **Role-balanced MAP-Elites and anti-clustering:** Each generation allocates explicit `exploit`, `niche`, `crossover`, and clean-slate `explore` slots (hiding the incumbent champion's payload on `explore` slots so reflective LLMs cannot clone it), tracks per-context and per-probe specialist elites automatically, and escalates exploration whenever `diversity_stats()["clustering_detected"]` fires.
- **Per-slice specialist islands and Pareto complementary crossover:** Tracks independent per-slice / per-regime specialist elites (`slice_scores_fn` / `ProbeOutput.meta["slice_scores"]`, exposed on `result.slice_elites`) routed via upper-confidence-bound bandits (UCB1) alongside per-item and multi-objective Pareto fronts, pairing the overall leader with the specialist that solves the most cases the leader failed (`ctx.complementary_items`).
- **Failure-slice reflection and component-focused mutation:** Formats early-exit diagnostics, concrete failing traces (`failure_traces_fn` / `ProbeOutput.meta["failure_traces"]`), and lowest-scoring items (`ctx.worst_items`) directly inside `ctx.to_prompt_context()`, and rotates `ctx.focus_component` across mutation slots for multi-component dictionary payloads.
- **Zero-cost novelty filtering and improvement-velocity adaptation:** Rejects near-clones against both the archive and earlier candidates in the same batch before spending any evaluation compute via pure-Python unigram/bigram Jaccard similarity (`max_similarity=0.88`, or custom `similarity_fn`), tracks Adam-style global and per-island improvement velocity, supports multi-model proposer routing (`{"fast": ..., "deep": ...}`) via cost-normalized UCB1, and accepts an optional `meta_guidance_fn` for strategic pivots on stall.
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

Run `python examples/builtin_evolution.py` to watch `SpecEvolve` escape a deceptive two-basin optimum (`67.7` → `95.0`, populating all four niches while cutting `52.4%` / `2.10×` of evaluation cost).

---

### Way 2: Standalone Speculative Evaluation with `SpecEval`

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

## Additional Verified Benchmarks and Real-Trace Suites

### Multi-hop RAG flagship benchmark (MuSiQue + HotpotQA, 120 real pipelines)

We built an open-corpus multi-hop retrieval-augmented generation (RAG) benchmark over 12,576 Wikipedia passages (`500` development + `500` strictly sealed disjoint-title holdout questions split evenly between 2–4 hop MuSiQue and 2-hop HotpotQA, scored by a cross-vendor LLM judge). `SpecEval` cascades a `$0` local all-hop retrieval proxy into three zero-overhead causal IRT shards (`50` → `100` → `350` questions).

![SpecEval Multi-Hop RAG Flagship Demo](docs/rag_flagship_demo.png)

Across 25 randomized causal orderings of 120 real RAG pipelines (`16` warmup → `104` test pipelines = `52,000` full LLM question evaluations per order, nominal error rate $\alpha = 0.05$):

| Policy | Mean Dev Questions Used | Speedup (95% CI) | LLM Eval Cost Saved | Top-1 Recovery | Top-5 Recall | Exit False-Negative Rate |
|---|---:|---:|---:|---:|---:|---:|
| `AlwaysFull` (500 questions) | 52,000 | 1.00× | 0.0% | 100.0% | 100.0% | 0.00% |
| Fixed Shard-50 Gate (`s1 >= best - 4%`) | 32,380 | 1.62× [1.49, 2.02] | 37.7% | 100.0% | 100.0% | 0.00% |
| **`SpecEval` (IRT Shards Only, zero proxy)** | **19,536** | **2.74× [2.02, 3.59]** | **62.4%** | **100.0%** | 91.2% | **0.67%** |
| **`SpecEval` (Proxy + IRT, Conformal)** | **16,958** | **3.14× [2.37, 4.07]** | **67.4%** | **96.0%** | **92.0%** | **0.70%** |
| Fixed Recall Gate (`recall >= best - 6%`) | 16,420 | 3.18× [2.94, 3.57] | 68.4% | 100.0% | 100.0% | 2.31% |
| **`SpecEval` (Proxy + IRT, Expected-Value)** | **14,542** | **3.69× [2.69, 4.91]** | **72.0%** | **96.0%** | 88.8% | **1.85%** |
| Successive Halving (`50 -> 150 -> 500`, `eta=3`) | 12,450 | 4.18× [4.18, 4.18] | 76.1% | 88.0% | 81.6% | 0.99% |

In equal-budget live LLM evolution (`12,000` development question evaluations per arm), `SpecEval Conformal (500-Q)` won sealed 500-question holdout accuracy at **65.6%** (`+9.4` percentage points over Generation-0, `-1.0` percentage point overfitting gap, `0 / 1` oracle false-negative rate), whereas shrinking the benchmark to 100 questions pushed development accuracy to `73.0%` while dropping sealed holdout accuracy to `63.2%` (`+9.8` percentage point overfitting gap).

### Three shipped local benchmarks (`benchmarks/run_benchmarks.py`)

Run `python benchmarks/run_benchmarks.py` to reproduce all three evaluation regimes locally in seconds:

| Benchmark | Policy | Speedup | Cost Saved | Top-1 Found | Top-K Recall | Empirical False-Negative Rate |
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

### Real non-synthetic traces and sealed holdout stress suites

`SpecEval` was replayed chronologically across 33 non-synthetic evaluation runs (12 multi-fidelity `scikit-learn` hyperparameter and 5-fold cross-validation sharding runs plus 21 real production optimization traces) and 200 multi-regime sealed holdout stress episodes (non-monotone curves, opposing context slopes, heavy-tail outliers, abrupt distribution shifts, and high-dimensional distractor probes):

| Evaluation Suite | Episodes | Mean Cost Saved | Top-1 Found | Top-K Recall | Excess False-Negative Rate above $\alpha$ |
|---|---:|---:|---:|---:|---:|
| Real `scikit-learn` multi-fidelity HPO and CV sharding (`conformal`) | 12 | 25.8% | 100.0% | 0.983 | 0.0023 |
| Real production optimization traces (`conformal`, incl. warmup) | 21 | 1.7% | 100.0% | 1.000 | 0.0001 |
| Pooled real non-synthetic tasks (`conformal`) | 33 | 10.5% | 100.0% | 0.994 | 0.0009 |
| Pooled real non-synthetic tasks (`expected_value`, `ev_ratio=0.25`) | 33 | 13.7% | 100.0% | 0.960 | 0.0070 |
| Multi-regime sealed holdout stress tests | 200 | 38.2% | 98.0% | 0.959 | 0.0240 |

---

## How the Statistical Engine Stays Calibrated and Fast

Every component in `specevolve` runs in pure Python standard library math and is designed to generalize across unseen optimization domains without hand-tuned heuristics:

- **Outlier-resistant conformal regression:** For each observed probe subset, `ConformalSurrogate` fits standardized Smooth Schweppe-Tukey Ridge regression with soft-log compression on extreme input spikes ($\pm 5\sigma$) for point prediction while computing leverage and out-of-distribution distance on uncompressed features. Calibration residuals remain exact and unclipped so finite-sample conformal coverage holds even when catastrophic failures appear in the archive.
- **Guarded nonlinearities and bounded heteroscedasticity:** Context intercepts, context-specific slopes, monotone `signed_log1p` transforms, interior-vertex support-clamped quadratics, anti-collinear pairwise interactions ($|r| < 0.60$), and bounded $[0, 1]$ Nyström RBF features activate only when they reduce leave-one-out MSE without widening the upper conformal quantile. Bounded targets (`score_bounds=(lo, hi)`) use a concave Bernoulli variance envelope that tightens near score boundaries, while unbounded targets stay cleanly homoscedastic.
- **Drift adaptation and multi-stage safety:** Passive Welch change-point Non-exchangeable Conformal Prediction (NexCP, Barber et al. 2023) reweights calibration residuals under upward distribution shifts, and a degrees-of-freedom guard prevents post-reset collapse on nonlinear bases. An opt-in exceedance-only Page CUSUM (`online_drift_adaptation=True`) handles streaming regime flips without false alarms on stationary runs. Multi-stage cascades apply sequential alpha-spending (`stage_alpha_power=0.25`) to control cumulative false negatives across screening stages, and `warmup_aux_cost_cap=0.45` skips optional auxiliary probes costlier than target evaluation during warmup.
- **Sub-millisecond caching and chronological replay:** Single-context deduplication, lazy normal-equation inversion, $O(d^2/2)$ triangular forward-solve leverage, and exact subset-fit surrogate caching keep pure-Python decision overhead sub-millisecond. Before deploying a cascade on expensive hardware, call `replay_archive` or `compare_policies` to measure exact savings, Top-K recall, and empirical false-negative rate chronologically on past logs.
