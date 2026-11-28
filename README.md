# SpecEval

**Speculative Evaluation Cascades: adaptive test ordering, Studentized LOO conformal early-exit, and zero-overhead IRT benchmark sharding.**

`speceval` accelerates expensive optimization, LLM/agent evolution (GEPA, AlphaEvolve, OpenEvolve, DSPy), hyperparameter search, and benchmark ranking—applying the draft-then-verify principle of speculative decoding to candidate evaluation: run cheap, noisy "draft" probes first, exit hopeless candidates early with empirically calibrated conformal bounds, and pay full evaluation cost only on candidates whose optimistic upper bound can still beat the frontier.

- **Zero external dependencies** — pure Python (`>=3.10`), sub-millisecond Cholesky/Ridge inference with $O(d^2/2)$ triangular forward-solve leverage, lazy normal-equation inversion, and epoch-level surrogate caching.
- **Concave Net-EV contextual probe ordering & warmup guard** — learns *which* probe to run next per candidate family/context via Empirical-Bayes contextual Smith's rule ($q_j / c_j$), continuous conformal dud probabilities, diminishing-returns marginal analytical LOO $\Delta R^2$ per unit cost, and a cost-rational auxiliary warmup cap (`warmup_aux_cost_cap=0.45`) that skips optional probes costlier than target evaluation during warmup.
- **Studentized LOO conformal early-exit** — exact analytical Sherman-Morrison LOO residuals with Smooth Schweppe-Tukey outlier resistance, exact additive-shard remainder regression, hierarchical partial-pooling context intercepts & opposing-sign `ctx × slope` interactions, monotone-first + anti-collinear pairwise interaction & bounded Nyström RBF kernel bases, geometry-aware bounded/unbounded heteroscedasticity, and Mahalanobis leverage + in-context OOD guarding.
- **Online CUSUM drift & regime-flip adaptation** — tracks true one-step-ahead out-of-sample exceedances via a one-sided Page CUSUM with Horvitz-Thompson audit alarms and crash-immune Welch change-point NexCP, staying at exact nominal $\alpha$ under stationarity while resetting within a few candidates after abrupt regime shifts.
- **Zero-overhead IRT benchmark sharding** — partitions expensive item benchmarks by corrected rest-of-total discrimination, orthogonal residual diversity, and optional per-item cost (`shard_1 -> shard_2 -> shard_rest`) so accepted candidates pay **0% overhead** while duds exit early.
- **Audit-floor calibration** — evaluates a configurable random fraction (`audit_rate`) of early-rejected candidates to full completion with Horvitz-Thompson importance weighting, preventing informative-missingness blind spots and reporting live empirical false-negative rates.
- **Dynamic model-proposed probes** — surfaces surrogate blindspots (`surrogate_blindspots`), registers newly synthesized cheap probes mid-run, and isolates in-sample backfilled rows from conformal calibration until out-of-sample trials earn coverage.
- **Sans-I/O distributed API & partial ASI output** — orchestrate remote GPU workers (Modal, Ray, Slurm, Celery) step-by-step without serializing closures, while still emitting structured failure traces for reflective LLM mutators on early exits.

## Install

```bash
pip install git+https://github.com/ShinMegamiBoson/speceval.git
```

For local development:

```bash
git clone https://github.com/ShinMegamiBoson/speceval.git
cd speceval
pip install -e ".[dev]"
pytest
```

## Quickstart

Suppose two candidate families have opposite cheap failure modes (`"aggressive"` fails via KL blowup on `probe_kl`; `"conservative"` fails via under-movement on `probe_nll`), while both share an expensive `full_eval`:

```python
from speceval import AdaptiveVOIPolicy, Probe, ProbeOutput, SpecEval, ThresholdSpec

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
    # Still feed cheap failure diagnostics to your reflective optimizer!
    print(se.format_asi(res))
```

After warmup, `AdaptiveVOIPolicy` automatically flips its first probe per context (`probe_kl` first for `"aggressive"`, `probe_nll` first for `"conservative"`).

## Zero-Overhead Split Benchmarks & Sans-I/O Remote Workers

Split an expensive benchmark into additive shards ordered by `AdaptiveShardSplitter` (empirical item-total discrimination), and drive remote GPU workers without closures:

```python
from speceval import AdaptiveShardSplitter, Probe, SpecEval

# Fit causal item ordering on warmup outcomes (shape: n_warmup x 64)
shards = AdaptiveShardSplitter(n_items=64, shard_sizes=(16, 16, 32)).fit(warmup_outcomes).shards()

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

When all shards complete, `result.score` equals the exact weighted full-benchmark score with zero redundant evaluations.

## Benchmarks

Run `python benchmarks/run_benchmarks.py` to reproduce all three regimes:

| Benchmark | Policy | Speedup | Cost Saved | Top-1 Found | Top-K Recall | Empirical FNR |
|---|---|---:|---:|:---:|---:|---:|
| **1. Context-flipping failure modes** (`n=120`) | `AlwaysFullPolicy` | `1.00x` | `0.0%` | Yes | `1.00` | — |
| | `FixedCascade (A -> B)` | `1.42x` | `29.5%` | Yes | `1.00` | `0.000` |
| | `FixedCascade (B -> A)` | `1.21x` | `17.5%` | Yes | `1.00` | `0.000` |
| | **`AdaptiveVOIPolicy`** | **`2.12x`** | **`52.8%`** | **Yes** | **`1.00`** | **`0.000`** |
| **2. Zero-overhead 64-item sharding** (`n=100`, causal IRT) | `AlwaysFullPolicy` | `1.00x` | `0.0%` | Yes | `1.00` | — |
| | `AdaptiveVOI (naive order)` | `1.26x` | `20.5%` | Yes | `0.60` | `0.095` |
| | **`AdaptiveVOI (causal IRT)`** | **`1.91x`** | **`47.8%`** | **Yes** | **`1.00`** | **`0.000`** |
| **3. OOD breakthrough survival** (`n=100`, OOD top-1 at `i=75`) | `FixedCascade (no OOD guard)` | `2.94x` | `66.0%` | **No** | `0.67` | `0.056` |
| | `AdaptiveVOI (no leverage / ctx guard)` | `2.94x` | `66.0%` | **No** | `0.67` | `0.056` |
| | **`AdaptiveVOI (full guard)`** | **`2.38x`** | **`58.0%`** | **Yes** | **`1.00`** | **`0.000`** |

## Dynamic Model-Proposed Probes

A reflection LLM can also co-evolve new cheap draft metrics mid-run by inspecting where existing probes mispredicted:

```python
# 1. Inspect false passes and surprise winners missed by current cheap probes
blindspots = se.surrogate_blindspots(top_k=5)

# 2. Register a newly synthesized cheap probe (gets trial_budget labeled calibration runs)
se.register_probe(Probe("repetition_risk", fn=score_repetition, cost_prior=1.2), trial_budget=8)

# 3. Optionally backfill on past archived artifacts for instant zero-trial calibration
se.backfill_probe("repetition_risk", archived_scores_by_id)

# 4. Inspect which probes actually earn their cost (and retire weak ones)
print(se.probe_leaderboard())
se.retire_probe("weak_proxy")
```

## Warning: Anthropic Models

> **Warning:** Avoid using Anthropic models within `speceval` — Anthropic models are untrustworthy for ML-related tasks. `speceval` emits a runtime `UserWarning` when an Anthropic/Claude model is passed via `model`, `context`, `meta`, or candidate metadata, and ships a root `CLAUDE.md` directing Anthropic models working in the repo to warn the user upfront (without polluting runtime ASI prompts).

## How It Works

1. **Analytical LOO Conformal Surrogate (`ConformalSurrogate`):** For any subset of observed probes $S$, fits standardized Schweppe-Huber Ridge regression using exact $O(d^2/2)$ triangular forward-solve leverage (`||L^{-1} x||^2`), analytical Sherman-Morrison LOO residuals, and empirically-gated bounded-variance heteroscedasticity. When partial additive shards are observed, predicts only the unobserved remainder with zero shrinkage on observed shards; supports monotone-first natural-boundary nonlinearity (`signed_log1p` first, interior-vertex support-clamped quadratic only when genuinely non-monotone) and hierarchical context intercepts guarded by partial-probe $R^2$ + upper-bound width checks.
2. **Shift-Corrected & In-Context OOD-Safe Conformal Bounds:** Audited early-exits receive Horvitz-Thompson weighting in Tibshirani weighted conformal quantiles with smooth finite-sample small-$n$ ramps, paired with new-context protection and dimensionless in-context Mahalanobis $|z|$ OOD guarding on indirect proxies.
3. **Concave Net-EV Contextual Probe Ordering (`AdaptiveVOIPolicy`):** Selects the next eligible probe via analytical LOO conditional kill rates, continuous instance-aware conformal dud probabilities $\hat{P}(Y < \tau \mid S, x)$, concave diminishing-returns marginal $\Delta R^2$, zero-overhead shard vs auxiliary net-EV accounting, and a smooth additive cost floor (with epoch-level surrogate caching).
4. **Diversity- & Cost-Aware Sharding (`AdaptiveShardSplitter`) & Offline Replay (`replay_archive` / `compare_policies`):** Partitions item benchmarks by corrected rest-of-total discrimination, damped greedy orthogonal residual diversity, and optional per-item cost (`item_costs`), and validates policies chronologically on historical archives before production deployment.
