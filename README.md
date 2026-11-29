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
| Real `scikit-learn` multi-fidelity HPO and CV sharding (`conformal`) | `12` | `25.8%` | `100.0%` | `0.983` | `0.0023` |
| Real production optimization traces (`conformal`, incl. warmup) | `21` | `1.7%` | `100.0%` | `1.000` | `0.0001` |
| Pooled real non-synthetic tasks (`conformal`) | `33` | `10.5%` | `100.0%` | `0.994` | `0.0009` |
| Pooled real non-synthetic tasks (`expected_value`, `ev_ratio=0.25`) | `33` | `13.7%` | `100.0%` | `0.960` | `0.0070` |
| Multi-regime sealed holdout stress tests | `200` | `38.2%` | `98.0%` | `0.959` | `0.0240` |

Across all 33 real non-synthetic runs, SpecEval kept 100.0% Top-1 recovery under both default `conformal` (0.994 Top-K recall) and opt-in `expected_value` (`ev_ratio=0.25`, which more than doubles savings on tight production optimization traces from 1.7% to 4.0% at 0.74% FNR and lifts `scikit-learn` HPO savings from 25.8% to 30.8%).

### Multi-hop RAG flagship demo (MuSiQue + HotpotQA, 120 real pipelines)

To evaluate SpecEval on an expensive real-world LLM evaluation loop, we built an open-corpus multi-hop RAG benchmark over 12,576 Wikipedia passages (`500` DEV + `500` strictly sealed disjoint-title HOLDOUT questions split evenly between 2–4 hop MuSiQue and 2-hop HotpotQA, scored by a cross-vendor LLM judge). SpecEval cascades a `$0` local all-hop retrieval proxy into three zero-overhead causal IRT shards (`50` → `100` → `350` questions).

![SpecEval Multi-Hop RAG Flagship Demo](docs/rag_flagship_demo.png)

Across 25 randomized causal orderings of 120 real RAG pipelines (`16` warmup → `104` test pipelines = `52,000` full LLM question evaluations per order, $\alpha = 0.05$):

| Policy | Mean DEV Qs Used | Speedup (95% CI) | LLM Cost Saved | Top-1 Recovery | Top-5 Recall | Exit FNR |
|---|---:|---:|---:|---:|---:|---:|
| `AlwaysFull (500-Q)` | `52,000` | `1.00x` | `0.0%` | `100.0%` | `100.0%` | `0.00%` |
| `Fixed Shard-50 Gate (s1 >= best-4%)` | `32,380` | `1.62x [1.49, 2.02]` | `37.7%` | `100.0%` | `100.0%` | `0.00%` |
| **`SpecEval (IRT Shards Only, zero proxy)`** | **`19,536`** | **`2.74x [2.02, 3.59]`** | **`62.4%`** | **`100.0%`** | `91.2%` | **`0.67%`** |
| **`SpecEval (Proxy + IRT, Conformal)`** | **`16,958`** | **`3.14x [2.37, 4.07]`** | **`67.4%`** | **`96.0%`** | **`92.0%`** | **`0.70%`** |
| `Fixed Recall Gate (recall >= best-6%)` | `16,420` | `3.18x [2.94, 3.57]` | `68.4%` | `100.0%` | `100.0%` | `2.31%` |
| **`SpecEval (Proxy + IRT, Expected-Value)`** | **`14,542`** | **`3.69x [2.69, 4.91]`** | **`72.0%`** | **`96.0%`** | `88.8%` | **`1.85%`** |
| `Successive Halving (50->150->500, eta=3)` | `12,450` | `4.18x [4.18, 4.18]` | `76.1%` | **88.0%** | **81.6%** | `0.99%` |

In equal-budget live LLM evolution (`12,000` DEV question evaluations per arm), `SpecEval Conformal (500-Q)` won sealed 500-Q holdout accuracy at **65.6%** (`+9.4` pp over Gen-0, `-1.0` pp overfitting gap, `0/1` oracle FNR), while shrinking the benchmark to 100 questions (`Shrunk-100`) drove 73.0% DEV accuracy down to 63.2% on sealed holdout (`+9.8` pp overfitting gap). Pairing `exit_mode="expected_value"` with MAP-Elites anti-clustering increased live-evolution early exits 5× and cost saved 6× (`1.20x` / `16.5%` saved) with `0/5` (`0.0%`) ground-truth oracle FNR.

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

## Co-evolve new cheap probes mid-run

When existing cheap probes fail to spot a failure mode, a reflective optimizer can inspect the largest surrogate errors, synthesize a new cheap probe, and register it mid-run. By default, `backfill_probe` marks backfilled historical rows as in-sample so newly proposed probes cannot trigger early exits until genuine out-of-sample trials earn conformal coverage.

```python
blindspots = se.surrogate_blindspots(top_k=5)
se.register_probe(Probe("repetition_risk", fn=score_repetition, cost_prior=1.2), trial_budget=8)
se.backfill_probe("repetition_risk", archived_scores_by_id)

print(se.probe_leaderboard())
se.retire_probe("weak_proxy")
```

## Built-in diversity-aware evolution loop (`SpecEvolve`)

SpecEval runs in **either mode**:

1. **Standalone evaluator (`SpecEval`):** drop it underneath any existing optimizer (GEPA, AlphaEvolve, OpenEvolve, Optuna, DSPy, or a custom sweep).
2. **Built-in evolutionary loop (`SpecEvolve`):** because SpecEval delivers its highest speedups when proposals span genuinely diverse ideas — cheaply pruning failed swings while protecting unusual breakthroughs — `SpecEvolve` couples SpecEval directly with a zero-dependency **MAP-Elites + anti-clustering** loop.

Each generation allocates explicit **exploit**, **niche**, **crossover**, and clean-slate **explore** slots (intentionally hiding the incumbent champion's payload on explore slots so reflective LLMs cannot clone it), tracks per-context and per-probe specialist elites automatically, rejects duplicate clones at zero evaluation cost, and escalates explore slots automatically whenever `se.diversity_stats()["clustering_detected"]` fires. It also incorporates four battle-tested mechanisms from GEPA and Optuna without adding external dependencies:

- **Per-item and multi-objective Pareto selection + complementary crossover (GEPA):** Tracks non-dominated per-item winners (`item_scores` / `item_scores_fn`) or multi-objective fronts (`objectives_fn`), samples Pareto specialists proportionally to coverage, and pairs `#1` with the Pareto candidate that solves the most items `#1` failed (`ctx.complementary_items`).
- **Targeted failure-slice reflection & component-focused mutation (GEPA):** Surfaces concrete failing examples (`failure_traces_fn` / `ProbeOutput.meta["failure_traces"]`) and lowest-scoring items (`ctx.worst_items`) inside `ctx.to_prompt_context()`, and cycles `ctx.focus_component` across mutation slots for multi-component `dict` payloads.
- **Near-duplicate novelty rejection & intra-batch diversity curation (ShinkaEvolve / GEPA-Curator):** Rejects near-clones against both the archive and earlier candidates in the same batch at `$0` eval cost via pure-Python unigram/bigram shingle Jaccard (`max_similarity=0.88`, or custom `similarity_fn`), plus an optional `curate_batch_fn` batch filter.
- **Improvement-velocity adaptation, per-slice specialist islands, UCB1 bandits & meta-guidance (AdaEvolve / ShinkaEvolve):** Tracks an Adam-style global and per-island (`ctx.island_velocity`) improvement-velocity EMA to ramp exploration while keeping `exploit` + `niche` protected during mild cooling, maintains independent per-slice/per-regime specialist islands (`slice_scores_fn` / `ProbeOutput.meta["slice_scores"]`, exposed on `result.slice_elites`) routed via UCB1 alongside GEPA Pareto, routes multi-model proposer dicts (`{"fast": ..., "deep": ...}`) via cost-normalized UCB1, and triggers optional `meta_guidance_fn(summary, blindspots)` strategic pivots on stall.
- **Crash-safe resumable journaling, wall-clock timeouts & exception guards (Optuna):** Append-only JSONL `journal_path` (plus companion `SpecEval` ledger) restores seamlessly across restarts, `timeout_s` caps wall-clock runtime alongside `cost_budget`, and `catch_exceptions=True` turns proposer/eval crashes into reflective error feedback instead of aborting long runs.

Supports both integrated (`run` / `step` with `max_workers`) and sans-I/O distributed (`ask` / `tell`) execution, with zero LLM SDK dependencies.

```python
from speceval import Candidate, ProposalContext, SpecEvolve, ThresholdSpec

def propose(ctx: ProposalContext) -> Candidate:
    # Ready-to-use prompt block (hides #1 payload on "explore" slots, injects SpecEval
    # early-exit ASI, Diversity Alerts, parent failure traces, and focus_component)
    prompt = ctx.to_prompt_context()
    code, family = call_your_llm_or_mutator(prompt)
    return Candidate(payload=code, context=family)

evo = SpecEvolve(
    probes,                          # or pass a pre-configured SpecEval instance
    seeds=[Candidate(baseline_code, context="baseline")],
    batch_size=4,
    threshold=ThresholdSpec(mode="top_k", top_k=5),
    score_bounds=(0.0, 100.0),
    journal_path="runs/evolve.jsonl",  # crash-safe resume across restarts
)
result = evo.run(propose, generations=20, cost_budget=500.0, timeout_s=3600, max_workers=4)
print(result.best_result.score, result.eval_stats["speedup_x"], len(result.pareto_front))
```

Run `python examples/builtin_evolution.py` to see `SpecEvolve` escape a deceptive local optimum (`67.7` → `95.0`, populating all 4 niches while cutting 57.5% / `2.35x` of evaluation cost).

## Cost-aware expected-value exits and clustering detection

Default `exit_mode="conformal"` enforces a strict finite-sample upper confidence bound (`UCB < tau`). When an LLM optimizer generates tightly clustered near-frontier variants, conformal intervals often overlap `tau` even when expected upside is negligible compared to the remaining evaluation cost.

Opt into `exit_mode="expected_value"` to compute distribution-free conformal expected improvement $\widehat{\text{EI}}(x;\tau) = \mathbb{E}[\max(0, Y-\tau)\mid S,x]$ directly over the weighted Studentized leave-one-out residual distribution and prune candidates whose value per remaining unit of cost $\widehat{\text{EI}}(x;\tau) / C_{\text{rem}}(x)$ falls below `ev_ratio` times the archive baseline $\overline{\text{EI}} / C_{\text{full}}$ — naturally requiring stronger evidence to abort late than early. Call `se.diversity_stats()` (also included in `se.stats()["diversity"]` and automatically surfaced as a `Diversity Alert:` line in `se.format_asi()`) to detect when recent proposals collapse in spread without improving the frontier.

```python
se = SpecEval(
    probes,
    policy=AdaptiveVOIPolicy(
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=5),
        exit_mode="expected_value",
        ev_ratio=0.25,
    ),
)

if se.diversity_stats()["clustering_detected"]:
    # Switch outer optimizer to MAP-Elites / niche exploration
    ...
```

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
