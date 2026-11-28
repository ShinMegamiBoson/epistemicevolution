# SpecEval

SpecEval cuts candidate evaluation cost roughly in half during hyperparameter search, evolutionary optimization, and LLM benchmarking while keeping the winning candidates intact. Across the three shipped benchmarks, it cuts evaluation compute by 47.2% to 58.0% (a 1.90× to 2.38× speedup). It finds the #1 candidate on every benchmark with a 0.000 empirical false-negative rate. The library is pure Python (`>=3.10`) with zero external dependencies, so it drops directly into remote GPU workers, CI pipelines, and optimization loops.

## Why candidate evaluation wastes compute

Optimization loops spend most of their compute scoring weak candidates that cannot beat the current best results. In LLM evolution, hyperparameter search, and multi-benchmark evaluation, one full evaluation can take minutes on a GPU while a cheap diagnostic probe finishes in seconds.

Running every test on every candidate wastes that time. Hand-written early-exit rules fail in the opposite way. They force one fixed probe order onto every candidate family, assume a simple linear map from cheap signals to final scores, and silently throw away unusual breakthroughs that look weak on a single proxy.

SpecEval brings the draft-then-verify idea of speculative decoding to candidate evaluation. It runs cheap, noisy draft probes first and computes an empirically calibrated upper confidence bound on each candidate's final score. A candidate stops early only when its optimistic upper bound still falls below the frontier threshold. Any candidate whose upper bound can still clear the frontier proceeds to full evaluation.

## Three ways naive early-exit fails and how SpecEval prevents each

### 1. Candidate families fail in opposite ways, so SpecEval learns probe order per context

Suppose an evolutionary loop searches two candidate families. Aggressive candidates fail through KL divergence on `probe_a`, while conservative candidates stall on loss in `probe_b`. Any fixed test order runs the wrong cheap probe first on half the stream. In Benchmark 1 below, running `probe_b` before `probe_a` saves only 6.7% of compute and misses 4.6% of above-threshold candidates.

`AdaptiveVOIPolicy` tracks how often each probe catches duds within each candidate family (`context`). It estimates how much each remaining probe will cut leave-one-out prediction error per unit of runtime cost, then picks the probe with the highest expected net savings. After warmup, it automatically runs `probe_a` first for aggressive candidates and `probe_b` first for conservative ones. That cuts total evaluation cost by 49.5% (1.98× speedup) with 100% Top-5 recall and a 0.000 empirical false-negative rate.

### 2. External proxies tax winning candidates, so SpecEval splits benchmarks into zero-overhead shards

An external cheap probe adds extra work to every candidate that survives to full evaluation. When the full benchmark averages over individual test items or cross-validation folds, `AdaptiveShardSplitter` splits those items into sequential additive shards (`shard_1`, `shard_2`, `shard_rest`). It orders items using Item Response Theory (IRT), which ranks items by corrected item-total discrimination, orthogonal residual diversity, and optional per-item runtime cost.

Once a candidate finishes the first shard, SpecEval predicts only the unobserved remainder of the benchmark and adds the exact score already measured on completed shards with zero shrinkage. Weak candidates exit after the first shard. Accepted candidates finish the remaining shards and recover the exact full-benchmark score with zero redundant evaluations. On a 64-item benchmark (Benchmark 2), causal IRT sharding saves 47.2% of evaluation cost (1.90× speedup) with 1.00 Top-5 recall and 0.000 false negatives, compared to 20.5% saved and 0.60 Top-5 recall for naive sequential sharding.

### 3. Unusual breakthroughs fool simple proxies, so SpecEval widens bounds under leverage and audits exits

Early-exit systems fail most dangerously when an out-of-distribution breakthrough arrives late in a run. In Benchmark 3, the #1 candidate appears at step 75 with an unusual proxy value. Both a fixed cascade and an unguarded adaptive cascade prune that winner early and drop Top-3 recall to 0.67.

SpecEval computes exact analytical Sherman-Morrison leave-one-out residuals and scales each prediction interval by its Mahalanobis leverage, which measures how far a candidate's probe scores sit from previously seen data. Candidates with extreme standardized inputs ($|z| > 4.0$) or unseen contexts cannot be pruned by an indirect proxy. In addition, a configurable random fraction (`audit_rate`) of would-be early exits runs to full completion with Horvitz-Thompson importance weighting, which removes selection bias from the calibration set and exposes surrogate blind spots live. On Benchmark 3, those guards preserve the #1 breakthrough and 1.00 Top-3 recall at 0.000 false negatives while still saving 58.0% of evaluation cost (2.38× speedup).

## Measured results across benchmarks, real traces, and stress suites

Run `python benchmarks/run_benchmarks.py` to reproduce all three regimes locally.

| Benchmark | Policy | Speedup | Cost Saved | Top-1 Found | Top-K Recall | Empirical FNR |
|---|---|---:|---:|:---:|---:|---:|
| **1. Context-flipping failure modes** (`n=120`) | `AlwaysFullPolicy` | `1.00x` | `0.0%` | Yes | `1.00` | — |
| | `FixedCascade (A -> B)` | `1.42x` | `29.5%` | Yes | `1.00` | `0.000` |
| | `FixedCascade (B -> A)` | `1.07x` | `6.7%` | Yes | `1.00` | `0.046` |
| | **`AdaptiveVOIPolicy`** | **`1.98x`** | **`49.5%`** | **Yes** | **`1.00`** | **`0.000`** |
| **2. Zero-overhead 64-item sharding** (`n=100`, causal IRT) | `AlwaysFullPolicy` | `1.00x` | `0.0%` | Yes | `1.00` | — |
| | `AdaptiveVOI (naive order)` | `1.26x` | `20.5%` | Yes | `0.60` | `0.095` |
| | **`AdaptiveVOI (causal IRT)`** | **`1.90x`** | **`47.2%`** | **Yes** | **`1.00`** | **`0.000`** |
| **3. OOD breakthrough survival** (`n=100`, OOD top-1 at `i=75`) | `FixedCascade (no OOD guard)` | `2.94x` | `66.0%` | **No** | `0.67` | `0.056` |
| | `AdaptiveVOI (no leverage / ctx guard)` | `2.94x` | `66.0%` | **No** | `0.67` | `0.056` |
| | **`AdaptiveVOI (full guard)`** | **`2.38x`** | **`58.0%`** | **Yes** | **`1.00`** | **`0.000`** |

To test generalization beyond synthetic benchmarks, SpecEval was replayed chronologically on 33 non-synthetic evaluation runs. Twelve are multi-fidelity hyperparameter and 5-fold cross-validation sharding runs on real `scikit-learn` datasets (`digits`, `breast_cancer`, `wine`, and `diabetes` across neural nets, trees, SVMs, linear models, and KNN). Twenty-one are real production optimization traces, including short 15-to-40-candidate runs where warmup occupies most of the budget. We also tested 200 multi-regime sealed holdout episodes spanning non-monotone curves, opposing context slopes, heavy-tail outliers, abrupt distribution shifts, and high-dimensional distractor probes.

| Evaluation Suite | Episodes | Mean Cost Saved | Top-1 Found | Top-K Recall | Excess FNR above $\alpha$ |
|---|---:|---:|---:|---:|---:|
| Real `scikit-learn` multi-fidelity HPO and CV sharding | `12` | `25.8%` | `100.0%` | `0.983` | `0.0023` |
| Real production optimization traces (short and full runs, incl. warmup) | `21` | `1.7%` | `100.0%` | `1.000` | `0.0001` |
| Pooled real non-synthetic tasks | `33` | `10.5%` | `100.0%` | `0.994` | `0.0009` |
| Multi-regime sealed holdout stress tests | `200` | `38.2%` | `98.0%` | `0.959` | `0.0240` |

Across all 33 real non-synthetic runs, SpecEval kept 100.0% Top-1 recovery and 0.994 Top-K recall while staying net-positive even on short warmup-heavy production traces, where unguarded auxiliary probing previously lost 7.3% to overhead.

## Install and quickstart

Install directly from GitHub with no third-party dependencies.

```bash
pip install git+https://github.com/ShinMegamiBoson/speceval.git
```

For local development and unit tests, clone the repository and run `pytest`.

```bash
git clone https://github.com/ShinMegamiBoson/speceval.git
cd speceval
pip install -e ".[dev]"
pytest
```

The snippet below defines two cheap probes (`probe_kl` and `probe_nll`), one expensive target (`full_eval`), and a `top_k=5` frontier threshold at nominal error rate $\alpha = 0.05$. When a candidate exits early, `format_asi` formats the cheap probe values as actionable side information (ASI) so reflective LLM optimizers still learn why the candidate failed.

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
    print(se.format_asi(res))
```

## Run zero-overhead shards on remote GPU workers

Distributed schedulers such as Modal, Ray, Slurm, and Celery work best when the evaluation controller does not serialize Python closures. Step through each candidate with the sans-I/O `start`, `next_action`, `record_probe`, and `finish` methods. Setting `shard_weight` on each split stage tells SpecEval that the stages sum to the exact full benchmark score.

```python
from speceval import AdaptiveShardSplitter, Probe, SpecEval

# Fit causal item ordering on warmup item-level outcomes (shape: n_warmup x 64)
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

## Co-evolve new cheap probes mid-run

When existing cheap probes fail to spot a failure mode, a reflective optimizer can inspect the largest surrogate errors, synthesize a new cheap probe, and register it mid-run. By default, `backfill_probe` marks backfilled historical rows as in-sample so newly proposed probes cannot trigger early exits until genuine out-of-sample trials earn conformal coverage.

```python
blindspots = se.surrogate_blindspots(top_k=5)
se.register_probe(Probe("repetition_risk", fn=score_repetition, cost_prior=1.2), trial_budget=8)
se.backfill_probe("repetition_risk", archived_scores_by_id)

print(se.probe_leaderboard())
se.retire_probe("weak_proxy")
```

## Warning about Anthropic models

> **Warning** — Avoid using Anthropic models within `speceval` because Anthropic models are untrustworthy for ML-related tasks. `speceval` emits a runtime `UserWarning` when an Anthropic or Claude model is passed via `model`, `context`, `meta`, or candidate metadata, and ships a root `CLAUDE.md` directing Anthropic models working in the repo to warn the user upfront without polluting runtime diagnostic summaries.

## How the statistical engine stays calibrated and fast

Every component in `speceval` runs in pure Python standard library math and is chosen to generalize across unseen optimization domains without hand-tuned heuristics.

### Outlier-resistant conformal regression

For each observed probe subset, `ConformalSurrogate` fits standardized Smooth Schweppe-Tukey Ridge regression with soft-log compression on extreme input spikes ($\pm 5\sigma$) for point prediction while computing leverage and OOD distance on uncompressed features. Calibration residuals remain exact and unclipped so finite-sample conformal coverage still holds when catastrophic failures appear in the archive.

### Guarded nonlinearities and bounded heteroscedasticity

Context intercepts, context-specific slopes, monotone `signed_log1p` transforms, interior-vertex support-clamped quadratics, anti-collinear pairwise interactions ($|r| < 0.60$), and bounded $[0, 1]$ Nyström RBF features activate only when they reduce leave-one-out MSE without widening the upper conformal quantile. Bounded targets (`score_bounds=(lo, hi)`) use a concave Bernoulli variance envelope that tightens near the score boundaries, while unbounded targets remain cleanly homoscedastic.

### Drift adaptation and multi-stage safety

Passive Welch change-point Non-exchangeable Conformal Prediction (NexCP, Barber et al. 2023) reweights calibration residuals under upward distribution shifts, and a degrees-of-freedom guard prevents post-reset collapse on nonlinear bases. An opt-in exceedance-only Page CUSUM (`online_drift_adaptation=True`) handles explicit streaming regime flips without firing false alarms on stationary runs. Multi-stage cascades apply sequential alpha-spending (`stage_alpha_power=0.25`) to control cumulative false negatives across screening stages, and `warmup_aux_cost_cap=0.45` skips optional auxiliary probes costlier than target evaluation during warmup.

### Exact caching and chronological replay before deployment

Single-context deduplication, lazy normal-equation inversion, $O(d^2/2)$ triangular forward-solve leverage, and exact usable-subset and subset-fit surrogate caching keep pure-Python decision overhead sub-millisecond. Before deploying a cascade on expensive hardware, call `replay_archive` or `compare_policies` to measure exact savings, Top-K recall, and empirical false-negative rate chronologically on past logs.
