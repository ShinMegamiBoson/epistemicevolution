"""Built-in SpecEvolve example: MAP-Elites + anti-clustering vs. naive exploit-only search.

Demonstrates why SpecEval and high-diversity evolution amplify each other on a
deceptive two-basin optimization problem (a 68.0 local trap vs. a 96.0 global peak):
  - Exploit-only search clusters inside the 68.0 local trap and gets few early exits.
  - SpecEvolve (built-in MAP-Elites + clean-slate explore slots + SpecEval expected-value)
    escapes the trap, discovers the 96.0 global peak, and prunes failed swings at ~2.5x+ speedup.
"""

from __future__ import annotations

import math
import random

from epistemicevolution import Candidate, Probe, ProbeOutput, ProposalContext, SpecEvolve, ThresholdSpec


def make_probes() -> list[Probe]:
    def true_score(cfg: dict[str, float]) -> float:
        x, y = cfg["x"], cfg["y"]
        local_trap = 68.0 * math.exp(-((x - 0.20) ** 2 + (y - 0.20) ** 2) / 0.045)
        global_peak = 96.0 * math.exp(-((x - 0.85) ** 2 + (y - 0.82) ** 2) / 0.028)
        return max(5.0, min(100.0, max(local_trap, global_peak)))

    def cheap_proxy(cfg: dict[str, float], _state) -> ProbeOutput:
        sc = true_score(cfg)
        noise = 2.0 * math.sin(47.0 * cfg["x"] + 31.0 * cfg["y"])
        return ProbeOutput({"proxy": max(0.0, min(100.0, sc + noise))}, cost=1.0)

    def full_eval(cfg: dict[str, float], _state) -> ProbeOutput:
        return ProbeOutput({"full_eval": true_score(cfg)}, cost=25.0)

    return [
        Probe("proxy", fn=cheap_proxy, cost_prior=1.0),
        Probe("full_eval", fn=full_eval, cost_prior=25.0, is_target=True),
    ]


def main() -> None:
    seeds = [
        Candidate({"x": round(0.14 + 0.03 * i, 3), "y": round(0.14 + 0.02 * i, 3)}, context="q00")
        for i in range(6)
    ]

    def make_proposer(seed: int):
        rng = random.Random(seed)

        def propose(ctx: ProposalContext) -> Candidate:
            if ctx.role == "explore":
                x, y = round(rng.uniform(0.0, 1.0), 3), round(rng.uniform(0.0, 1.0), 3)
                return Candidate({"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}")
            if ctx.role == "crossover" and len(ctx.parents) >= 2:
                a, b = ctx.parents[0].candidate.payload, ctx.parents[1].candidate.payload
                x = round(min(1.0, max(0.0, 0.5 * (a["x"] + b["x"]) + rng.gauss(0.0, 0.06))), 3)
                y = round(min(1.0, max(0.0, 0.5 * (a["y"] + b["y"]) + rng.gauss(0.0, 0.06))), 3)
                return Candidate({"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}")
            base = ctx.parents[0].candidate.payload if ctx.parents else {"x": 0.2, "y": 0.2}
            sigma = 0.05 if ctx.role == "exploit" else 0.14
            x = round(min(1.0, max(0.0, base["x"] + rng.gauss(0.0, sigma))), 3)
            y = round(min(1.0, max(0.0, base["y"] + rng.gauss(0.0, sigma))), 3)
            return Candidate({"x": x, "y": y}, context=f"q{int(x >= 0.5)}{int(y >= 0.5)}")

        return propose

    def niche_fn(cand: Candidate, _res) -> str:
        return f"q{int(cand.payload['x'] >= 0.5)}{int(cand.payload['y'] >= 0.5)}"

    # 1. Built-in diversity-aware SpecEvolve (default MAP-Elites + anti-clustering)
    diverse = SpecEvolve(
        make_probes(),
        seeds=seeds,
        batch_size=4,
        niche_fn=niche_fn,
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=10,
        score_bounds=(0.0, 100.0),
        seed=7,
    ).run(make_proposer(7), generations=18)

    # 2. Exploit-only baseline (explore_fraction=0.0, no clustering escalation)
    exploit_only = SpecEvolve(
        make_probes(),
        seeds=seeds,
        batch_size=4,
        explore_fraction=0.0,
        clustered_explore_fraction=0.0,
        alpha=0.05,
        threshold=ThresholdSpec(mode="top_k", top_k=3),
        min_warmup=10,
        score_bounds=(0.0, 100.0),
        seed=7,
    ).run(make_proposer(7), generations=18)

    print("=== SpecEvolve Built-In Loop vs. Exploit-Only (78 candidates, deceptive 2-basin landscape) ===")
    for label, res in [
        ("Exploit-only (local tweaks)", exploit_only),
        ("SpecEvolve (MAP-Elites + EV)", diverse),
    ]:
        st = res.eval_stats
        best_sc = res.best_result.score if res.best_result else 0.0
        print(
            f"  {label:30s} | best={best_sc:5.1f} | niches={len(res.elites)} "
            f"| exits={st['early_exits']:2d} | speedup={st['speedup_x']:.2f}x ({st['cost_saved_pct']:.1f}% saved) "
            f"| cost={res.total_cost:6.1f}"
        )


if __name__ == "__main__":
    main()
