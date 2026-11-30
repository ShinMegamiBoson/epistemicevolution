# SpecEvolve

**Zero-dependency evolutionary optimization powered by speculative conformal evaluation cascades (`SpecEvolve`), also usable as a standalone adaptive evaluator (`SpecEval`) under any external optimizer.**

Evolutionary and hyperparameter search loops spend most of their compute scoring weak candidates that cannot beat the current frontier. `SpecEvolve` couples a high-diversity evolutionary optimizer (MAP-Elites niches, per-slice specialist islands, Pareto complementary crossover, and anti-clustering) with `SpecEval`, a calibrated speculative evaluation cascade that runs cheap probes or early benchmark shards first and stops weak candidates early only when an empirically calibrated upper confidence bound falls below the frontier threshold.

On a 400-stream multi-modal lossless data compression showdown (3,000 seconds of evaluation CPU per optimizer, whole-program prompts, zero reply cut-offs), `SpecEvolve` cut per-program evaluation CPU by **2.24× overall** (**2.18×** during the improving phase, **2.30×** post-warmup; **55.3%** CPU saved) and streams by **2.94× overall** (**3.11×** post-warmup) with **0 / 99 (0.00%)** missed top-4 candidates under a 100% ground-truth oracle audit, evaluated **2.4× to 3.7×** more valid programs than rival optimizers on the same CPU budget, and finished **#1** on 400 sealed holdout streams (**76.68 / 100**, beating `lzma -6` parity at `75.0 / 100` on 6 of 8 data modalities).

The library is pure Python (`>=3.10`) with zero runtime dependencies, so it drops directly into remote GPU workers, CI pipelines, and LLM-driven code or prompt evolution loops.

---

## Live Showdown: 400-Stream Multi-Modal Lossless Data Compression

To test end-to-end evolutionary search on a hard, non-saturating engineering task, four optimizers evolved pure Python + NumPy lossless data compressors from scratch (no prebuilt compression libraries such as `zlib`, `bz2`, `lzma`, `zstd`, or `lz4`) with strict bit-exact round-trip verification. Every optimizer shared the exact same code-proposing LLM, whole parent programs in every prompt, a generous `96,000`-token output limit (`0` reply cut-offs across all four arms), the same Generation-0 starter archive (`39.57 / 100` development, `39.48 / 100` sealed holdout), the same 400 development streams and 400 sealed holdout streams (`128 KB` each across 8 data modalities, normalized so `lzma -6` parity = `75.0 / 100`), and an equal `3,000`-second evaluation CPU budget.

`SpecEvolve` stratified the 400 development streams into three zero-overhead causal Item Response Theory (IRT) shards (`16` → `32` → `352` streams = exact 400-stream score on surviving programs; Stage-1 `R² = 0.9991`). Every early exit across every arm was audited after the run on all 400 streams against the ground-truth oracle.

![SpecEvolve 400-Stream Multi-Modal Data Compressor Showdown](docs/codec_showdown.png)

| Optimizer | Sealed Holdout Score (out of 100) | Dev Score (out of 100) | Valid Programs | Eval CPU Used (s) | Oracle-Verified CPU Speedup | Eval CPU Saved | Stream Speedup | Oracle Missed Top-4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`SpecEvolve` (Conformal Cascade)** | **76.68** | **76.67** | **144** | 3,009 | **2.24×** | **55.3%** | **2.94×** | **0 / 99 (0.0%)** |
| `AdaEvolve` (Full 400-Stream Eval) | 76.48 | 76.47 | 51 | 3,008 | 1.00× | 0.0% | 1.00× | 0 / 0 |
| `OpenEvolve` (Full 400-Stream Eval) | 76.30 | 76.29 | 39 | 3,040 | 1.00× | 0.0% | 1.00× | 0 / 0 |
| `GEPA-Curator` (Uncalibrated Minibatch) | 75.88 | 75.89 | 61 | 3,036 | 1.02× | 1.6% | 1.02× | 0 / 1 (0.0%) |

Under full-program prompts with zero reply cut-offs, all four optimizers surpassed `lzma -6` (`75.0`), and `SpecEvolve` finished **#1** at **76.68 / 100** (`-0.01` development-to-holdout gap) while evaluating **2.4× to 3.7×** more valid programs on the same `3,000`-second evaluation CPU budget. Across all `144` valid programs (`45` full evaluations, `99` early exits), `SpecEvolve` spent `3,009` seconds of evaluation CPU instead of `6,725` oracle full-evaluation seconds (**2.24×** overall, **55.3%** saved; **2.18×** / **54.2%** saved during the improving phase across the first `128` programs through its peak; **2.30×** / **56.5%** saved and **3.11×** stream speedup post-warmup). Every single pruned candidate (**99 / 99**) exited immediately after the 16-stream first stage (`4%` of full evaluation cost) with **0 / 99 (0.00%)** missed top-4 candidates and **0** missed `#1` frontier candidates. Evaluating more candidates uses more LLM proposal calls, and during generations `1–36` a raw Jaccard similarity filter (`max_similarity=0.88`) rejected many substantive edits on `20–30 KB` champions and retried them as scratch proposals, raising `SpecEvolve`'s proposal spend (`$2.83` vs. `$0.49–$1.01`) and wall-clock time (`279` min vs. `77–90` min); `SpecEvolve` now requires fewer than `24` differing token shingles before treating a parent-guided edit as a near-duplicate, dropping false rejections from `78%` to `0 / 4` in generations `37–38`.

`SpecEvolve` crossed `lzma -6` (`75.0`) at `1,289s` via crossover (`75.76`), passed every rival at `1,812s` via complementary crossover (`76.65`), and peaked at **76.68** at `2,717s` by conditioning float32 magnitude-class bit-lengths on the previous frame through 7 shared range Asymmetric Numeral Systems (rANS) tables—beating `lzma -6` on **6 of 8** sealed holdout modalities (16-bit Audio `80.84`, Financial Ticks `80.55`, 2D Images `80.32`, Categorical Events `79.86`, Sparse Tensors `78.61`, DNA + Quality `75.62`) and leading every rival by `+3.83` to `+5.10` points on Float32 Telemetry (`67.51` vs. `62.41–63.68`).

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
