"""Example: Sans-I/O distributed SpecEval inside an evolutionary loop (GEPA / AlphaEvolve / Modal / Ray).

Shows how to run remote GPU probes without serializing closures, use zero-overhead additive
benchmark shards, and feed partial ASI from early-exited candidates back to a reflective mutator.
"""

from __future__ import annotations

import random

from epistemicevolution import AdaptiveVOIPolicy, Probe, SpecEval, ThresholdSpec, format_batch_asi


def run_remote_probe(probe_name: str, cand: dict[str, float]) -> tuple[float, float]:
    """Stand-in for a remote Modal/Ray worker call returning (metric, elapsed_seconds)."""
    costs = {"prose_kl": 2.7, "tf_nll": 1.8, "shard_q1": 13.0, "shard_q2": 13.0, "shard_rest": 20.0}
    return cand[probe_name], costs[probe_name]


def main() -> None:
    rng = random.Random(7)

    # Zero-overhead benchmark split: shard_q1 (16 items) + shard_q2 (16) + shard_rest (32) = exact 64-item eval!
    # Plus two cheap forward-only draft probes (prose_kl and tf_nll) that can run in either order.
    probes = [
        Probe("prose_kl", cost_prior=2.7, hard_max=0.045, description="retention prose KL (nats)"),
        Probe("tf_nll", cost_prior=1.8, description="teacher-forced heldout answer log-prob gain"),
        Probe("shard_q1", cost_prior=13.0, shard_weight=0.25, description="top-16 IRT anchor problems"),
        Probe("shard_q2", cost_prior=13.0, shard_weight=0.25, depends_on=("shard_q1",), description="next-16 anchor problems"),
        Probe("shard_rest", cost_prior=20.0, shard_weight=0.50, depends_on=("shard_q2",), description="remaining 32 problems"),
    ]

    se = SpecEval(
        probes,
        policy=AdaptiveVOIPolicy(
            alpha=0.05,
            threshold=ThresholdSpec(mode="top_k", top_k=5),
            min_warmup=12,
            audit_rate=0.10,
            score_bounds=(0.0, 100.0),
        ),
        seed=0,
    )

    batch_results = []
    for i in range(48):
        niche = "dora|muon" if i % 2 == 0 else "rslora|adamw"
        good = i % 6 == 0
        base = rng.uniform(54.0, 62.0) if good else rng.uniform(30.0, 47.0)
        kl = rng.uniform(0.003, 0.006) if good else (rng.uniform(0.02, 0.06) if niche == "dora|muon" else rng.uniform(0.003, 0.008))
        cand = {
            "prose_kl": kl,
            "tf_nll": (base - 40.0) / 25.0 + rng.gauss(0.0, 0.18),
            "shard_q1": min(100.0, max(0.0, base + rng.gauss(0.0, 4.0))),
            "shard_q2": min(100.0, max(0.0, base + rng.gauss(0.0, 4.0))),
            "shard_rest": min(100.0, max(0.0, base + rng.gauss(0.0, 3.0))),
        }

        # Sans-I/O loop: controller drives remote worker step by step
        sess = se.start(candidate_id=f"g{i // 6:02d}_c{i % 6:02d}", context=niche)
        while True:
            act = se.next_action(sess)
            if act.kind == "finish":
                break
            assert act.probe_name is not None
            val, cost_s = run_remote_probe(act.probe_name, cand)
            se.record_probe(sess, act.probe_name, val, cost=cost_s)
        batch_results.append(se.finish(sess))

    print("Top + early-exited batch summary for GEPA reflection:")
    print(format_batch_asi(batch_results[-8:], max_items=8))
    print("\nOverall stats:", se.stats())


if __name__ == "__main__":
    main()
