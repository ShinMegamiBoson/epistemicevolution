"""Minimal SpecEval quickstart: watch the policy flip probe order automatically per context."""

from __future__ import annotations

import random

from epistemicevolution import AdaptiveVOIPolicy, Probe, ProbeOutput, SpecEval, ThresholdSpec


def main() -> None:
    rng = random.Random(42)

    # Imagine two candidate families with opposite cheap failure modes:
    # - "aggressive" optimizers fail via KL blowup (`probe_kl`, cost 2s)
    # - "conservative" optimizers fail via under-movement (`probe_nll`, cost 2s)
    # - Both share an expensive full rollout (`full_eval`, cost 50s)
    probes = [
        Probe(
            "probe_kl",
            fn=lambda c, _: ProbeOutput({"probe_kl": -c["kl"]}, cost=2.0),
            cost_prior=2.0,
            description="retention KL divergence (negative = worse)",
        ),
        Probe(
            "probe_nll",
            fn=lambda c, _: ProbeOutput({"probe_nll": c["nll"]}, cost=2.0),
            cost_prior=2.0,
            description="teacher-forced answer log-prob gain",
        ),
        Probe(
            "full_eval",
            fn=lambda c, _: ProbeOutput({"full_eval": c["score"]}, cost=50.0),
            cost_prior=50.0,
            is_target=True,
            description="full autoregressive benchmark score",
        ),
    ]

    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=16,
            audit_rate=0.10,
        ),
        seed=0,
    )

    for i in range(80):
        ctx = "aggressive" if i % 2 == 0 else "conservative"
        is_winner = i % 5 == 0
        if ctx == "aggressive":
            kl = rng.uniform(0.002, 0.007) if is_winner else rng.uniform(0.025, 0.075)
            nll = rng.uniform(0.0, 1.0)  # uninformative in this context
            score = 82.0 - 950.0 * kl + rng.gauss(0.0, 2.0)
        else:
            kl = rng.uniform(0.002, 0.007)  # uninformative in this context
            nll = rng.uniform(0.78, 0.98) if is_winner else rng.uniform(0.05, 0.45)
            score = 18.0 + 68.0 * nll + rng.gauss(0.0, 2.0)

        res = se.evaluate({"kl": kl, "nll": nll, "score": score}, candidate_id=f"cand_{i:02d}", context=ctx)
        if i == 55:
            print("--- Sample Partial ASI for LLM Reflection ---")
            print(se.format_asi(res))
            print()

    st = se.stats()
    print("--- SpecEval Summary ---")
    print(f"Total evaluated:  {st['total_evaluated']} (early exits: {st['early_exits']}, {st['early_exit_rate_pct']}%)")
    print(f"Speedup:          {st['speedup_x']}x (saved {st['cost_saved_pct']}% of full eval cost)")
    print(f"Audit FNR:        {st['empirical_audit_fnr']} (nominal alpha={st['nominal_alpha']})")
    print(f"Learned 1st probe by context: {st['first_probe_by_context']}")


if __name__ == "__main__":
    main()
