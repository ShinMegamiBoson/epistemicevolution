"""Epistemic Evolution: Scientific-Method Deduction + SpecEvolve + SpecEval.

Composes three zero-dependency subsystems into a single closed-loop optimizer:
1. Full ``EmpiricalDeductionEngine`` (2-stage parallel diagnostic prototypes, cumulative
   Two-Layer Working Theory synthesized before candidate design, evidence-gated promotion,
   scale-invariant Crucible paradigm switches, and post-evaluation bugfix reruns).
2. Unmodified ``SpecEvolve`` (AST structural niches, per-slice specialist elites, Pareto
   front, and once-per-specialist complementary crossover that resets automatically when
   a paradigm switch crowns a new architecture).
3. ``SpecEval`` conformal evaluation cascade with paired per-shard specialist rescue
   (pruning weak Crucible/specialist builds at 6-18% cost while preserving genuine
   per-regime specialists for subsequent crossover fusion).
4. One-shot Cycle-0 domain classification + Cycle-1 empirical timing backstop:
   - Before spending any compute, a single Cycle-0 LLM call inspects the domain description,
     diagnostic sandbox, seed stats, and compute/API budgets to pick ``deductive`` vs.
     ``evolutionary``.
   - Picking ``evolutionary`` locks immediately at Cycle 0 (0 s wasted on calibration probes)
     into continuous portfolio search with archive crossover and optional stall Crucibles.
   - Picking ``deductive`` runs Cycle 1 and keeps ``3 * cal_diag_s < 0.5 * cal_eval_s`` as a
     one-time empirical backstop in case probes on an unfamiliar simulator turn out slow.
"""

from __future__ import annotations

import json
import math
import statistics
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .critic import (
    build_empirical_critic_prompt,
    build_empirical_repair_prompt,
    parse_empirical_critique,
)
from .deduction import (
    _SKILL_OUTPUT,
    CandidateRecord,
    DeductionConfig,
    DiagnosticRun,
    DomainAdapter,
    EmpiricalDeductionEngine,
    LLMFn,
    ReplyCutOff,
    _LLMCallLimitReached,
    _skill_repair_prompt,
    extract_json_object,
)
from .engine import SpecEval
from .evolve import Candidate, EliteEntry, ProposalContext, SpecEvolve
from .portfolio import PortfolioEvolutionScheduler, PortfolioProposal, _validate_proposal_strategy
from .types import CascadeResult, EvaluationRecord, Probe, ProbeOutput, normalize_probe_output


def evaluate_via_speceval(
    se: SpecEval,
    code: str,
    *,
    candidate_id: str,
    context: str | None = None,
    force_full_eval: bool = False,
    specialist_shard_elites: Mapping[str, Mapping[str, float]] | None = None,
    specialist_rescue_margin: float = 0.0,
    meta: dict[str, Any] | None = None,
    se_lock: threading.Lock | None = None,
) -> CascadeResult:
    """Evaluate ``code`` through ``SpecEval`` with optional specialist-preserving early-exit rescue.

    With a shared ``se_lock``, only engine transitions take the lock. Each probe
    runs independently on its own session, including during specialist rescue.

    Three modes:
    1. Routine (``force_full_eval=False``, ``specialist_shard_elites=None``):
       Standard ``se.evaluate(...)`` conformal cascade.
    2. Specialist-gated cascade (``specialist_shard_elites`` provided):
       Runs ``se.next_action(sess)`` normally. When ``SpecEval`` triggers an ``early_exit``,
       checks whether the just-completed shard's paired per-regime scores
       (``meta[f"{stage}_regimes"]``) beat the archive's paired elite on that exact shard
       for at least one regime (``score > elite + specialist_rescue_margin``). If so, rescues
       the session to the next probe and re-checks at the next stage; otherwise exits early.
       If the stage lacks paired regime metadata and ``force_full_eval=True``, falls back
       cleanly to completing remaining probes.
    3. Unconditional full evaluation (``force_full_eval=True``, ``specialist_shard_elites=None``):
       Executes all probes in topological order via ``start()`` / ``record_probe()`` / ``finish()``.
    """
    if se_lock is None and not force_full_eval and specialist_shard_elites is None:
        return se.evaluate(code, candidate_id=candidate_id, context=context, meta=meta)

    guard = se_lock if se_lock is not None else nullcontext()
    if specialist_shard_elites is not None:
        meta = dict(meta or {}, specialist_gated=True)
    elif force_full_eval:
        meta = dict(meta or {}, force_full_eval=True)
    with guard:
        sess = se.start(candidate_id=candidate_id, context=context, meta=meta)

    def run_probe(probe: Probe) -> bool:
        if probe.fn is None:
            raise RuntimeError(f"Probe '{probe.name}' has fn=None; cannot execute.")
        t0 = time.perf_counter()
        raw = probe.fn(code, sess.state)
        elapsed = time.perf_counter() - t0
        out = normalize_probe_output(probe.name, raw)
        cost = out.cost if out.cost is not None else max(elapsed, 1e-6)
        with guard:
            se.record_probe(sess, probe.name, out, cost=cost)
        return not (sess.invalid or sess.hard_failed or out.failed)

    if force_full_eval and specialist_shard_elites is None:
        executed: set[str] = set()
        remaining = list(se.probes.values())
        while remaining:
            deferred = []
            for probe in remaining:
                if not all(dep in executed for dep in probe.depends_on):
                    deferred.append(probe)
                    continue
                if not run_probe(probe):
                    with guard:
                        return se.finish(sess)
                executed.add(probe.name)
            if len(deferred) == len(remaining):
                raise RuntimeError(
                    f"Unresolved probe dependencies in force_full_eval: {[p.name for p in deferred]}"
                )
            remaining = deferred
    else:
        while True:
            with guard:
                action = se.next_action(sess)
            if action.kind != "finish":
                assert action.probe_name is not None
                run_probe(se.probes[action.probe_name])
                continue

            if specialist_shard_elites is None or not (
                sess.exited_early and not sess.invalid and not sess.hard_failed
            ):
                break

            last_probe = sess.state.completed_probes[-1] if sess.state.completed_probes else ""
            stage_regimes = sess.state.meta.get(f"{last_probe}_regimes")
            elite_regimes = specialist_shard_elites.get(last_probe)

            rescue = False
            rescue_reason = ""
            if isinstance(stage_regimes, Mapping) and stage_regimes and elite_regimes:
                best_reg = ""
                best_gap = -1e18
                for r, val in stage_regimes.items():
                    if r in elite_regimes:
                        gap = float(val) - float(elite_regimes[r])
                        if gap > best_gap:
                            best_gap = gap
                            best_reg = str(r)
                if best_reg and best_gap > float(specialist_rescue_margin):
                    rescue = True
                    rescue_reason = f"{last_probe}:{best_reg}:{best_gap:+.2f}"
            elif force_full_eval:
                rescue = True
                rescue_reason = f"{last_probe}:no_shard_regimes_fallback"

            if not rescue:
                break

            done_set = set(sess.state.completed_probes)
            next_probe = next(
                (
                    p
                    for p in se.probes.values()
                    if p.name not in done_set and all(dep in done_set for dep in p.depends_on)
                ),
                None,
            )
            if next_probe is None:
                break
            sess.exited_early = False
            sess.exit_stage = None
            sess.exit_reason = ""
            sess.state.meta["specialist_rescued"] = True
            prev_reasons = list(sess.state.meta.get("specialist_rescue_reasons") or [])
            prev_reasons.append(rescue_reason)
            sess.state.meta["specialist_rescue_reasons"] = prev_reasons
            if sess.steps:
                sess.steps[-1] = replace(
                    sess.steps[-1], decision="continue", reason=f"specialist_rescue({rescue_reason})"
                )
            if not run_probe(next_probe):
                break
    with guard:
        return se.finish(sess)


def build_fallback_speceval(
    adapter: DomainAdapter,
    seeds: Sequence[CandidateRecord],
    *,
    seed: int = 42,
) -> tuple[SpecEval, list[tuple[CandidateRecord, CascadeResult]]]:
    """Wrap any plain ``DomainAdapter`` (without multi-stage shards) in a 1-probe ``SpecEval``."""

    def _full_probe(code: str, state: Any) -> ProbeOutput:
        rec = adapter.evaluate_candidate(code, state.candidate_id, [], parent_cid=None)
        if rec.invalid or rec.score is None:
            return ProbeOutput(
                {},
                cost=max(0.01, float(rec.eval_cpu_s)),
                invalid=True,
                fail_reason=rec.error or "invalid candidate",
                meta={"eval_cpu_s": float(rec.eval_cpu_s)},
            )
        return ProbeOutput(
            {"full_eval": float(rec.score)},
            cost=max(0.01, float(rec.eval_cpu_s)),
            meta={
                "eval_cpu_s": float(rec.eval_cpu_s),
                "regime_means": dict(rec.regime_scores),
                "item_scores": dict(rec.item_scores),
                "failure_traces": list(rec.failure_traces),
                "extra": dict(rec.extra),
            },
        )

    probe = Probe("full_eval", fn=_full_probe, cost_prior=1.0, is_target=True)
    se = SpecEval([probe], min_warmup=max(4, len(seeds)), seed=seed)
    seed_pairs: list[tuple[CandidateRecord, CascadeResult]] = []
    for s in seeds:
        if s.invalid or s.score is None:
            continue
        ev_rec = EvaluationRecord(
            candidate_id=s.cid,
            context=str(s.extra.get("family") or "seed"),
            features={"full_eval": float(s.score)},
            probe_scalars={"full_eval": float(s.score)},
            probe_costs={"full_eval": max(0.01, float(s.eval_cpu_s or 1.0))},
            target_score=float(s.score),
            probe_order=["full_eval"],
        )
        se.add_record(ev_rec, include_in_stats=False, update_costs=False)
        cr = CascadeResult(
            candidate_id=s.cid,
            context=None,
            score=float(s.score),
            predicted_score=float(s.score),
            lcb=float(s.score),
            ucb=float(s.score),
            threshold=float(s.score),
            exited_early=False,
            accepted_early=False,
            hard_failed=False,
            audited=False,
            would_have_exited_at=None,
            exit_stage=None,
            exit_reason="seed",
            total_cost=max(0.01, float(s.eval_cpu_s or 1.0)),
            full_cost_estimate=max(0.01, float(s.eval_cpu_s or 1.0)),
            cost_saved=0.0,
            features={"full_eval": float(s.score)},
            probe_scalars={"full_eval": float(s.score)},
            probe_order=["full_eval"],
            steps=[],
            meta={
                "eval_cpu_s": float(s.eval_cpu_s or 0.0),
                "regime_means": dict(s.regime_scores),
                "item_scores": dict(s.item_scores),
                "failure_traces": list(s.failure_traces),
                "extra": dict(s.extra),
            },
            invalid=False,
        )
        seed_pairs.append((s, cr))
    return se, seed_pairs


@dataclass
class EpistemicConfig:
    """Configuration for ``EpistemicEvolution``."""

    max_cycles: int = 120
    batch_size: int = 4
    eval_cpu_budget_s: float | None = None
    max_llm_calls: int | None = None
    timeout_s: float | None = None
    ev_ratio: float = 0.25
    diagnostic_timeout_s: float = 15.0
    parallel_diagnostics: bool = True
    max_llm_workers: int = 4
    effort: str = "medium"
    synthesis_effort: str = "medium"
    backbone_mode: str = "auto"  # "auto" | "timing_only" | "deductive" | "evolutionary"
    classifier_effort: str = "medium"
    specialist_margin_min: float = 1.5
    specialist_rescue_margin: float = 0.0
    max_gen0_specialist_crossovers: int = 2
    evo_stall_crucible_evals: int = 0
    evo_crucible_cooldown_cycles: int = 3
    evo_max_diag_budget_share: float = 0.10
    evo_passive_theory_every: int = 0
    max_bugfix_retries: int = 1
    seed: int = 42
    out_dir: Path = field(default_factory=lambda: Path("epistemic_run"))
    max_eval_workers: int = 1
    artifact_kind: str = "code"  # "code" | "skill_deck"
    proposal_strategy: str = "default"
    enable_empirical_critic: bool = False
    critic_effort: str = "medium"
    critic_repair_effort: str | None = None
    critic_on_fast_slots: bool = False
    critic_only_when_traps: bool = True
    prior_art: tuple[dict[str, Any], ...] = ()
    plateau_evals: int = 0


@dataclass(frozen=True)
class _Trial:
    code: str = ""
    result: CascadeResult | None = None
    wall_s: float = 0.0
    error: str | None = None
    extra_meta: dict[str, Any] = field(default_factory=dict)


class EpistemicEvolution:
    """Opt-in hybrid optimizer composing ``EmpiricalDeductionEngine``, ``SpecEvolve``, and ``SpecEval``."""

    def __init__(
        self,
        adapter: DomainAdapter,
        llm_fn: LLMFn,
        config: EpistemicConfig | None = None,
        *,
        speceval_factory: Callable[[], tuple[SpecEval, list[tuple[CandidateRecord, CascadeResult]]]]
        | None = None,
        on_cycle_end: Callable[[], None] | None = None,
        resume: bool = True,
        progress_fn: Callable[[], float] | None = None,
        budget_exhausted_fn: Callable[[], bool] | None = None,
        critic_llm_fn: LLMFn | None = None,
    ) -> None:
        self.adapter = adapter
        self.llm_fn = llm_fn
        self.critic_llm_fn = critic_llm_fn
        self.config = config or EpistemicConfig()
        _validate_proposal_strategy(self.config.proposal_strategy)
        if self.config.artifact_kind not in ("code", "skill_deck"):
            raise ValueError(f"Invalid artifact_kind={self.config.artifact_kind!r}, expected 'code' or 'skill_deck'")
        self.on_cycle_end = on_cycle_end
        self.progress_fn = progress_fn
        self.budget_exhausted_fn = budget_exhausted_fn
        self._se_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._eval_sem = threading.Semaphore(max(1, self.config.max_eval_workers))
        self.out_dir = Path(self.config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self._state_path = self.out_dir / "epistemic_state.json"
        self._evo_journal_path = self.out_dir / "specevolve_journal.jsonl"
        self._audit_path = self.out_dir / "round_audit.log"

        ed_cfg = DeductionConfig(
            rounds=max(120, self.config.max_cycles),
            hypotheses_per_round=3,
            candidates_per_round=1,
            diagnostic_timeout_s=self.config.diagnostic_timeout_s,
            eval_cpu_budget_s=self.config.eval_cpu_budget_s,
            max_llm_calls=self.config.max_llm_calls,
            timeout_s=self.config.timeout_s,
            effort=self.config.effort,
            synthesis_effort=self.config.synthesis_effort,
            ev_prioritization=True,
            parallel_diagnostic_execution=self.config.parallel_diagnostics,
            max_bugfix_retries=self.config.max_bugfix_retries,
            out_dir=self.out_dir,
        )
        self.ed = EmpiricalDeductionEngine(adapter, ed_cfg, llm_fn=llm_fn)

        self.cycle_idx: int = 0
        self.ed_round_idx: int = 0
        self.evo_cand_seq: int = 0
        self.locked_backbone: str | None = None
        self.cycle0_backbone: str | None = None
        self.cycle0_confidence: str | None = None
        self.cycle0_reason: str = ""
        self.backbone_source: str | None = None
        self.cal_diag_s: float | None = None
        self.cal_eval_s: float | None = None
        self.cal_ratio: float | None = None
        self.evals_since_global_best: int = 0
        self.last_evo_crucible_cycle: int = -10
        self.evo_batches_since_theory: int = 0
        self.gen0_crossovers_done: int = 0
        self.n_force_full_evals: int = 0
        self.n_specialist_rescues: int = 0
        self.n_crucible_early_exits: int = 0
        self.n_archive_crossovers: int = 0
        self.n_critic_audits: int = 0
        self.n_critic_repairs: int = 0
        self.n_critic_clean_pass: int = 0
        self.n_critic_fatal_caught: int = 0
        self.n_static_repairs: int = 0
        self.shard_regime_elites: dict[str, dict[str, float]] = {}
        self.crossed_specialist_cids: set[str] = set()
        self.mode_counts: dict[str, int] = {}
        self.mode_history: list[dict[str, Any]] = []
        self.wall_t0 = time.perf_counter()

        if self.config.backbone_mode not in ("auto", "timing_only", "deductive", "evolutionary"):
            raise ValueError(
                f"Invalid backbone_mode={self.config.backbone_mode!r}; "
                "expected 'auto', 'timing_only', 'deductive', or 'evolutionary'."
            )

        resuming = bool(
            resume
            and self._state_path.exists()
            and self._evo_journal_path.exists()
            and self.ed.journal_path.exists()
        )
        checkpoint = {}
        if resuming:
            checkpoint = json.loads(self._state_path.read_text(encoding="utf-8"))
            kind = checkpoint.get("artifact_kind", "code")
            if kind not in ("code", "skill_deck"):
                raise ValueError(f"Invalid checkpoint artifact_kind={kind!r}")
            if kind != self.config.artifact_kind:
                self.config = replace(self.config, artifact_kind=kind)
            # The atomically replaced checkpoint commits the same prefix of both
            # append-only journals. Discard incomplete transactions before parsing.
            sizes = checkpoint.get("journal_bytes", {})
            for path in (self.ed.journal_path, self._evo_journal_path):
                if path.name in sizes and path.stat().st_size > sizes[path.name]:
                    with path.open("r+b") as fh:
                        fh.truncate(sizes[path.name])
        self.portfolio = PortfolioEvolutionScheduler(
            width=max(1, self.config.max_llm_workers),
            batch_size=max(4, self.config.batch_size, self.config.max_llm_workers),
            default_effort=self.config.effort,
            artifact_kind=self.config.artifact_kind,
            proposal_strategy=self.config.proposal_strategy,
            prior_art=self.config.prior_art,
        )
        self.ed.config.artifact_kind = self.config.artifact_kind
        self.ed.initialize(resume=resuming)
        self.seed_cids: set[str] = {c.cid for c in self.ed.log.candidates if c.round_idx == 0}

        if speceval_factory is not None:
            self.se, seed_pairs = speceval_factory()
        elif hasattr(adapter, "build_speceval"):
            self.se, seed_pairs = adapter.build_speceval(
                ev_ratio=self.config.ev_ratio, seed=self.config.seed
            )  # type: ignore[attr-defined]
        else:
            self.se, seed_pairs = build_fallback_speceval(
                adapter, self.ed.log.candidates, seed=self.config.seed
            )

        self._initial_records = int(checkpoint.get("initial_records", len(self.se.records)))
        self._uncounted_records = int(
            checkpoint.get("uncounted_records", len(self.se.records) - len(self.se.results))
        )
        if resuming:
            self.se.records.clear()
            self.se.results.clear()
        self.evo = SpecEvolve(
            self.se,
            batch_size=self.config.batch_size,
            auto_ast_niches=True,
            allow_text_niches=self.config.artifact_kind == "skill_deck",
            journal_path=self._evo_journal_path,
            resume=resuming,
            seed=self.config.seed,
        )
        if resuming:
            self._load_state(checkpoint)
            self._restore_ledger(checkpoint)
        # A worker may claim code before the checkpoint but finish after it.
        # Rebuild claims from committed candidates, including legacy archives.
        codes = {rec.code for rec in self.ed.log.candidates}
        codes.update(rec.code for rec, _ in seed_pairs)
        codes.update(entry.candidate.payload for entry in self.evo.history)
        self.portfolio.seen = {self.portfolio.fingerprint(code) for code in codes}
        for srec, cres in seed_pairs:
            if cres.is_full_eval:
                self._update_shard_regime_elites(cres.meta)
                if not resuming:
                    self.portfolio.observe_regimes(
                        self.portfolio.numeric(srec.regime_scores)
                        or self.portfolio.numeric(cres.meta.get("regime_means"))
                    )
        if resuming and not self.portfolio.regime_count:
            for entry in self.evo.history:
                if entry.result.is_full_eval:
                    self.portfolio.observe_regimes(
                        self.portfolio.numeric(entry.slice_scores)
                        or self.portfolio.numeric(entry.result.meta.get("regime_means"))
                    )
        if resuming:
            self._audit(
                f"RESUMED EpistemicEvolution cycle={self.cycle_idx} backbone={self.locked_backbone} "
                f"best={self.best_score():.4f} cpu={self.total_compute_s():.1f}s"
            )
        else:
            for srec, cres in seed_pairs:
                cand = Candidate(
                    payload=srec.code,
                    candidate_id=srec.cid,
                    context=None,
                    hypothesis=srec.hypothesis,
                    meta={"family": srec.extra.get("family"), "source": "seed"},
                )
                self.evo.tell(
                    cand,
                    cres,
                    role="seed",
                    generation=0,
                    item_scores=srec.item_scores or None,
                    slice_scores=srec.regime_scores or None,
                    failure_traces=srec.failure_traces or None,
                )
            if self.config.backbone_mode in ("deductive", "evolutionary"):
                self.locked_backbone = self.config.backbone_mode
                self.backbone_source = "config"
            self._save_state()
            self._audit(
                f"INIT EpistemicEvolution domain={adapter.domain_name} seeds={len(seed_pairs)} "
                f"best={self.best_score():.4f} backbone_mode={self.config.backbone_mode}"
            )

    def _audit(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with self._audit_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _restore_ledger(self, checkpoint: dict[str, Any]) -> None:
        self.n_critic_audits = int(checkpoint.get("n_critic_audits", 0))
        self.n_critic_repairs = int(checkpoint.get("n_critic_repairs", 0))
        self.n_critic_clean_pass = int(checkpoint.get("n_critic_clean_pass", 0))
        self.n_critic_fatal_caught = int(checkpoint.get("n_critic_fatal_caught", 0))
        self.n_static_repairs = int(checkpoint.get("n_static_repairs", 0))
        # SpecEval.finish() may have run ahead of the coordinator. Keep the
        # factory's warmup rows and exactly the evaluations in the archive.
        if "initial_records" not in checkpoint:
            return
        committed = {entry.result.candidate_id for entry in self.evo.history}
        rows = self.se.records.copy()
        self.se.records.clear()
        self.se.results.clear()
        self.se._first_probe_counts.clear()
        for i, row in enumerate(rows):
            if i < self._initial_records or row.candidate_id in committed:
                self.se.add_record(row, include_in_stats=i >= self._uncounted_records)
        self.se.cost_estimates.update(checkpoint.get("cost_estimates", {}))

    def _review_counts(self) -> dict[str, int]:
        with self._state_lock:
            return {
                "n_critic_audits": self.n_critic_audits,
                "n_critic_repairs": self.n_critic_repairs,
                "n_critic_clean_pass": self.n_critic_clean_pass,
                "n_critic_fatal_caught": self.n_critic_fatal_caught,
                "n_static_repairs": self.n_static_repairs,
            }

    @staticmethod
    def _write_json(path: Path, data: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(path)

    def _save_state(self) -> None:
        with self._se_lock:
            costs = dict(self.se.cost_estimates)
        state = {
            "artifact_kind": self.config.artifact_kind,
            "journal_bytes": {
                path.name: path.stat().st_size
                for path in (self.ed.journal_path, self._evo_journal_path) if path.exists()
            },
            "initial_records": self._initial_records,
            "uncounted_records": self._uncounted_records,
            "cost_estimates": costs,
            "cycle_idx": self.cycle_idx,
            "ed_round_idx": self.ed_round_idx,
            "evo_cand_seq": self.evo_cand_seq,
            "locked_backbone": self.locked_backbone,
            "cycle0_backbone": self.cycle0_backbone,
            "cycle0_confidence": self.cycle0_confidence,
            "cycle0_reason": self.cycle0_reason,
            "backbone_source": self.backbone_source,
            "cal_diag_s": self.cal_diag_s,
            "cal_eval_s": self.cal_eval_s,
            "cal_ratio": self.cal_ratio,
            "evals_since_global_best": self.evals_since_global_best,
            "last_evo_crucible_cycle": self.last_evo_crucible_cycle,
            "evo_batches_since_theory": self.evo_batches_since_theory,
            "gen0_crossovers_done": self.gen0_crossovers_done,
            "n_force_full_evals": self.n_force_full_evals,
            "n_specialist_rescues": self.n_specialist_rescues,
            "n_crucible_early_exits": self.n_crucible_early_exits,
            "n_archive_crossovers": self.n_archive_crossovers,
            **self._review_counts(),
            "shard_regime_elites": self.shard_regime_elites,
            "crossed_specialist_cids": sorted(self.crossed_specialist_cids),
            "mode_counts": self.mode_counts,
            "mode_history": self.mode_history,
            "portfolio": self.portfolio.to_state_dict(),
            "llm_calls": int(self.ed.llm_calls),
            "total_eval_cpu_s": float(self.ed.total_eval_cpu_s),
            "total_diagnostic_cpu_s": float(self.ed.total_diagnostic_cpu_s),
        }
        self._write_json(self._state_path, state)
        (self.out_dir / "theory_latest.md").write_text(
            self.ed.log.current_theory().to_markdown(),
            encoding="utf-8",
        )

    def _load_state(self, d: dict[str, Any]) -> None:
        self.portfolio.load_state_dict(d.get("portfolio") or {})
        if self.config.proposal_strategy != self.portfolio.proposal_strategy:
            self.config = replace(self.config, proposal_strategy=self.portfolio.proposal_strategy)
        self.cycle_idx = int(d.get("cycle_idx", 0))
        self.ed_round_idx = int(d.get("ed_round_idx", 0))
        self.evo_cand_seq = int(d.get("evo_cand_seq", 0))
        self.locked_backbone = d.get("locked_backbone")
        self.cycle0_backbone = d.get("cycle0_backbone")
        self.cycle0_confidence = d.get("cycle0_confidence")
        self.cycle0_reason = str(d.get("cycle0_reason") or "")
        self.backbone_source = d.get("backbone_source")
        self.cal_diag_s = d.get("cal_diag_s")
        self.cal_eval_s = d.get("cal_eval_s")
        self.cal_ratio = d.get("cal_ratio")
        self.evals_since_global_best = int(d.get("evals_since_global_best", 0))
        self.last_evo_crucible_cycle = int(d.get("last_evo_crucible_cycle", -10))
        self.evo_batches_since_theory = int(d.get("evo_batches_since_theory", 0))
        self.gen0_crossovers_done = int(d.get("gen0_crossovers_done", 0))
        self.n_force_full_evals = int(d.get("n_force_full_evals", 0))
        self.n_specialist_rescues = int(d.get("n_specialist_rescues", 0))
        self.n_crucible_early_exits = int(d.get("n_crucible_early_exits", 0))
        self.n_archive_crossovers = int(d.get("n_archive_crossovers", 0))
        self.shard_regime_elites = {
            str(stage): {str(r): float(v) for r, v in regs.items()}
            for stage, regs in (d.get("shard_regime_elites") or {}).items()
            if isinstance(regs, Mapping)
        }
        self.crossed_specialist_cids = {str(x) for x in (d.get("crossed_specialist_cids") or [])}
        self.mode_counts = {str(k): int(v) for k, v in (d.get("mode_counts") or {}).items()}
        self.mode_history = [dict(x) for x in (d.get("mode_history") or []) if isinstance(x, dict)]
        self.ed.llm_calls = max(self.ed.llm_calls, int(d.get("llm_calls", 0)))
        self.ed.total_eval_cpu_s = max(
            self.ed.total_eval_cpu_s, float(d.get("total_eval_cpu_s", 0.0))
        )
        self.ed.total_diagnostic_cpu_s = max(
            self.ed.total_diagnostic_cpu_s, float(d.get("total_diagnostic_cpu_s", 0.0))
        )

    @property
    def archive_records(self) -> dict[str, CandidateRecord]:
        """Dictionary view mapping candidate IDs to ``CandidateRecord`` instances."""
        return {c.cid: c for c in self.ed.log.candidates}

    def best_entry(self) -> EliteEntry | None:
        return self.evo.best_entry

    def best_score(self) -> float:
        scores: list[float] = []
        champ = self.ed.log.champion()
        if champ is not None and champ.score is not None:
            scores.append(float(champ.score))
        if self.evo.best_entry is not None and self.evo.best_entry.score is not None:
            scores.append(float(self.evo.best_entry.score))
        return max(scores) if scores else 0.0

    def champion_regimes(self) -> dict[str, float]:
        champ = self.ed.log.champion()
        if champ is not None and champ.regime_scores:
            return {str(k): float(v) for k, v in champ.regime_scores.items()}
        b = self.evo.best_entry
        if b is not None and b.slice_scores:
            return {str(k): float(v) for k, v in b.slice_scores.items()}
        return {}

    def total_compute_s(self) -> float:
        return float(self.ed.total_cpu_s)

    def _progress(self) -> float:
        limits = (
            (time.perf_counter() - self.wall_t0, self.config.timeout_s),
            (self.total_compute_s(), self.config.eval_cpu_budget_s),
            (self.ed.llm_calls, self.config.max_llm_calls),
            (self.cycle_idx, self.config.max_cycles),
        )
        fracs = [0.0]
        for used, limit in limits:
            if limit is not None and math.isfinite(limit):
                fracs.append(used / limit if limit > 0 else 1.0)
        if self.progress_fn is not None:
            fracs.append(float(self.progress_fn()))
        return min(1.0, max(fracs))

    def _budget_stop_reason(self) -> str | None:
        if self.config.max_llm_calls is not None and self.ed.llm_calls >= self.config.max_llm_calls:
            return "llm_call_limit_reached"
        if self.config.timeout_s is not None and time.perf_counter() - self.wall_t0 >= self.config.timeout_s:
            return "timeout_reached"
        if self.config.eval_cpu_budget_s is not None and self.total_compute_s() >= self.config.eval_cpu_budget_s:
            return "cpu_budget_reached"
        if self.budget_exhausted_fn is not None and self.budget_exhausted_fn():
            return "external_budget_exhausted"
        return None

    def budget_exhausted(self) -> bool:
        return self._budget_stop_reason() is not None

    def _update_shard_regime_elites(self, meta: Mapping[str, Any] | None) -> None:
        if not meta:
            return
        for k, val in meta.items():
            if not (isinstance(k, str) and k.endswith("_regimes") and isinstance(val, Mapping)):
                continue
            stage = k[: -len("_regimes")]
            if not stage:
                continue
            cur = self.shard_regime_elites.setdefault(stage, {})
            for r, sc in val.items():
                try:
                    fv = float(sc)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv > cur.get(str(r), -math.inf):
                    cur[str(r)] = fv

    def _eval_and_sync(
        self,
        *,
        code: str,
        cid: str,
        role: str,
        hypothesis: str,
        parent_cid: str | None,
        round_idx: int,
        force_full_eval: bool = False,
        specialist_gated: bool = False,
        niche_target: str | None = None,
        laws_used: list[str] | None = None,
        predicted_overall_delta: float | None = None,
        predicted_regime_effects: dict[str, str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> tuple[EliteEntry, CandidateRecord, bool]:
        shard_elites = (
            self.shard_regime_elites if (specialist_gated and self.shard_regime_elites) else None
        )
        if force_full_eval and shard_elites is None:
            self.n_force_full_evals += 1

        t0 = time.perf_counter()
        res = evaluate_via_speceval(
            self.se,
            code,
            candidate_id=cid,
            context=None,
            force_full_eval=force_full_eval,
            specialist_shard_elites=shard_elites,
            specialist_rescue_margin=self.config.specialist_rescue_margin,
            meta=extra_meta,
        )
        wall_dt = time.perf_counter() - t0
        # A calibration or Crucible candidate can become a portfolio parent.
        self.portfolio.claim(code)
        if res.is_full_eval:
            self.portfolio.observe_regimes(self.portfolio.numeric(res.meta.get("regime_means")))
        return self._record_evaluation(
            res,
            wall_dt,
            code=code,
            role=role,
            hypothesis=hypothesis,
            parent_cid=parent_cid,
            round_idx=round_idx,
            generation=self.cycle_idx,
            specialist_gated=specialist_gated,
            niche_target=niche_target,
            laws_used=laws_used,
            predicted_overall_delta=predicted_overall_delta,
            predicted_regime_effects=predicted_regime_effects,
            extra_meta=extra_meta,
        )

    def _record_evaluation(
        self,
        res: CascadeResult,
        wall_dt: float,
        *,
        code: str,
        role: str,
        hypothesis: str,
        parent_cid: str | None,
        round_idx: int,
        generation: int,
        specialist_gated: bool = False,
        niche_target: str | None = None,
        laws_used: list[str] | None = None,
        predicted_overall_delta: float | None = None,
        predicted_regime_effects: dict[str, str] | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> tuple[EliteEntry, CandidateRecord, bool]:
        """Commit a completed cascade to both archives and charge its compute once."""
        cid = res.candidate_id
        prev_best = self.best_score()
        if res.meta.get("specialist_rescued"):
            self.n_specialist_rescues += 1
        if specialist_gated and res.exited_early:
            self.n_crucible_early_exits += 1
        if res.is_full_eval:
            self._update_shard_regime_elites(res.meta)

        cpu_s = float(res.meta.get("eval_cpu_s") or wall_dt)
        reg_means = {str(k): float(v) for k, v in (res.meta.get("regime_means") or {}).items()}
        item_scores = {str(k): float(v) for k, v in (res.meta.get("item_scores") or {}).items()}
        fail_traces = list(res.meta.get("failure_traces") or [])
        extra = dict(res.meta.get("extra") or {})
        if extra_meta:
            extra.update(extra_meta)

        cand = Candidate(
            payload=code,
            candidate_id=cid,
            context=None,
            hypothesis=hypothesis,
            meta={**extra, "role": role, "parent_cid": parent_cid},
        )
        # tell() also snapshots the shared SpecEval ledger.
        with self._se_lock:
            entry = self.evo.tell(
                cand,
                res,
                role=role,
                generation=generation,
                item_scores=item_scores or None,
                slice_scores=reg_means or None,
                failure_traces=fail_traces or None,
                niche_target=niche_target,
            )

        rec = CandidateRecord(
            cid=cid,
            round_idx=round_idx,
            code=code,
            score=float(res.score)
            if (res.score is not None and not res.invalid and not res.exited_early)
            else None,
            regime_scores=reg_means,
            item_scores=item_scores,
            parent_cid=parent_cid,
            hypothesis=hypothesis,
            laws_used=list(laws_used or []),
            predicted_overall_delta=predicted_overall_delta,
            predicted_regime_effects=dict(predicted_regime_effects or {}),
            invalid=bool(res.invalid),
            exited_early=bool(res.exited_early),
            exit_stage=str(res.exit_stage) if res.exit_stage else None,
            exit_reason=str(res.exit_reason or ""),
            predicted_score=float(res.predicted_score) if res.predicted_score is not None else None,
            error=str(res.exit_reason) if res.invalid else None,
            eval_cpu_s=cpu_s,
            eval_items_used=round(res.total_cost) if not res.invalid else 0,
            failure_traces=fail_traces,
            extra={**extra, "niche": entry.niche, "role": role},
        )

        parent = self.ed.log.candidate_by_id(parent_cid) if parent_cid else None
        if (
            parent is not None
            and not rec.invalid
            and not rec.exited_early
            and rec.score is not None
            and parent.score is not None
        ):
            rec.actual_overall_delta = round(rec.score - parent.score, 4)
            rec.actual_regime_deltas = {
                r: round(rec.regime_scores[r] - parent.regime_scores[r], 4)
                for r in self.adapter.regime_names
                if r in rec.regime_scores and r in parent.regime_scores
            }

        self.ed.log.candidates.append(rec)
        self.ed.total_eval_cpu_s += rec.eval_cpu_s
        self.ed._append_journal("iteration", {"candidate": rec.to_journal_dict(include_item_scores=True)})

        improved_global = bool(
            rec.score is not None
            and not rec.invalid
            and not rec.exited_early
            and rec.score > prev_best + 1e-6
        )
        if improved_global:
            self.evals_since_global_best = 0
        else:
            self.evals_since_global_best += 1

        if self.cal_eval_s is None and not rec.invalid and not rec.exited_early and rec.eval_cpu_s > 0.0:
            self.cal_eval_s = float(rec.eval_cpu_s)

        return entry, rec, improved_global

    def _eval_ed_spec_with_bugfix(
        self,
        *,
        round_idx: int,
        spec: dict[str, Any],
        force_full_eval: bool,
        specialist_gated: bool = False,
        role: str,
    ) -> tuple[CandidateRecord, int]:
        self.ed._iter_counter += 1
        base_cid = f"ed_r{round_idx:02d}_i{self.ed._iter_counter:02d}"
        parent_cid = spec.get("parent_cid")
        parent = self.ed.log.candidate_by_id(parent_cid) if parent_cid else self.ed.log.champion()
        extra_meta: dict[str, Any] = {}
        if spec.get("crucible_rival"):
            extra_meta["crucible_rival"] = True
        if spec.get("paradigm_name"):
            extra_meta["paradigm_name"] = str(spec["paradigm_name"])
        if spec.get("exp_class"):
            extra_meta["exp_class"] = str(spec["exp_class"])

        _, best_rec, _ = self._eval_and_sync(
            code=spec["code"],
            cid=base_cid,
            role=role,
            hypothesis=str(spec.get("hypothesis") or ""),
            parent_cid=parent.cid if parent else parent_cid,
            round_idx=round_idx,
            force_full_eval=force_full_eval,
            specialist_gated=specialist_gated,
            laws_used=list(spec.get("laws_used") or []),
            predicted_overall_delta=spec.get("predicted_overall_delta"),
            predicted_regime_effects=dict(spec.get("predicted_regime_effects") or {}),
            extra_meta=extra_meta,
        )
        cur_code = spec["code"]
        bf_used = 0

        for fix_attempt in range(1, self.config.max_bugfix_retries + 1):
            if best_rec.exited_early:
                break
            bug = self.ed._runtime_bug_summary(best_rec)
            if bug is None or self.budget_exhausted():
                break
            self.ed.n_bugfix_reruns += 1
            bf_used += 1
            fixed_code = self.ed._repair_iteration_code(cur_code, bug, best_rec)
            if not fixed_code.strip() or fixed_code.strip() == cur_code.strip():
                break
            cur_code = fixed_code
            _, fixed_rec, _ = self._eval_and_sync(
                code=fixed_code,
                cid=f"{base_cid}_fix{fix_attempt}",
                role=role,
                hypothesis=f"{spec.get('hypothesis') or ''} [bugfix {fix_attempt}]",
                parent_cid=parent.cid if parent else parent_cid,
                round_idx=round_idx,
                force_full_eval=force_full_eval,
                specialist_gated=specialist_gated,
                laws_used=list(spec.get("laws_used") or []),
                predicted_overall_delta=spec.get("predicted_overall_delta"),
                predicted_regime_effects=dict(spec.get("predicted_regime_effects") or {}),
                extra_meta={**extra_meta, "bugfix_of": best_rec.cid},
            )
            old_errs = len(best_rec.extra.get("errors") or [])
            new_errs = len(fixed_rec.extra.get("errors") or [])
            improved = (best_rec.invalid and not fixed_rec.invalid) or (
                not fixed_rec.invalid
                and (
                    new_errs < old_errs
                    or (new_errs == old_errs and (fixed_rec.score or -1e9) > (best_rec.score or -1e9))
                )
            )
            if improved:
                best_rec = fixed_rec
            if self.ed._runtime_bug_summary(fixed_rec) is None:
                break
        return best_rec, bf_used

    def _best_uncrossed_specialist(self, *, allow_seeds: bool) -> tuple[float, str, str] | None:
        champ = self.ed.log.champion()
        champ_cid = champ.cid if champ else None
        champ_regs = self.champion_regimes()
        best_found: tuple[float, str, str] | None = None
        for r, el in self.evo.slice_elites.items():
            cid = el.candidate.candidate_id
            if cid == champ_cid or cid in self.crossed_specialist_cids:
                continue
            is_seed = cid in self.seed_cids
            if is_seed and (
                not allow_seeds or self.gen0_crossovers_done >= self.config.max_gen0_specialist_crossovers
            ):
                continue
            c_sc = champ_regs.get(r)
            if c_sc is None:
                continue
            el_sc = float(el.slice_scores.get(r, c_sc))
            gap = el_sc - float(c_sc)
            if gap >= self.config.specialist_margin_min and (best_found is None or gap > best_found[0]):
                best_found = (gap, str(r), cid)
        return best_found

    def _concise_theory_header(self, *, hide_champion: bool) -> str:
        th = self.ed.log.current_theory()
        rt_note = self.ed._runtime_efficiency_note()
        if th.version <= 0:
            return rt_note
        has_body = bool(
            th.domain_physics
            or (not hide_champion and (th.summary or th.confirmed_laws))
            or rt_note
        )
        if not has_body:
            return ""
        lines = [f"## Working Theory v{th.version} (Domain Physics)"]
        if th.domain_physics:
            for p in th.domain_physics[:8]:
                lines.append(f"- **{p.get('id', 'P?')}:** {str(p.get('claim', ''))[:180]}")
        if not hide_champion:
            if th.summary:
                lines.append(f"\nSummary: {th.summary[:450]}")
            if th.confirmed_laws:
                lines.append("Confirmed mechanisms:")
                for law in th.confirmed_laws[:6]:
                    lines.append(f"- **{law.get('id', 'L?')}:** {str(law.get('claim', ''))[:160]}")
        if rt_note:
            lines.append(f"\n{rt_note}")
        return "\n".join(lines)

    def _propose_evo_slot(self, ctx: ProposalContext) -> tuple[str, str, str | None] | None:
        hide_champ = bool(ctx.hide_champion or ctx.role == "explore")
        skills = self.config.artifact_kind == "skill_deck"
        theory_hdr = self._concise_theory_header(hide_champion=hide_champ)
        role_note = ""
        if skills:
            if ctx.role == "crossover":
                role_note = "\nCombine the strongest complementary cards from both decks.\n"
            elif hide_champ:
                role_note = "\nDesign a fresh advisory deck from the observed failure modes.\n"
        elif ctx.role == "crossover":
            role_note = (
                "\nCROSSOVER FOCUS: Explicitly combine the winning regime mechanisms of BOTH parents "
                "without losing either parent's strong regimes.\n"
            )
        elif hide_champ:
            role_note = (
                "\nCHAMPION-HIDDEN EXPLORE: Champion source is hidden; invent a distinct, clean, "
                "fast architecture grounded in the domain physics and problem constraints.\n"
            )
        prefix = f"{theory_hdr}\n\n" if theory_hdr else ""
        output = _SKILL_OUTPUT if skills else (
            "Return a one-line `HYPOTHESIS: ...` summary followed by ONE complete, self-contained ```python``` block."
        )
        prompt = (
            f"{prefix}"
            f"## SpecEvolve Slot (Generation {ctx.generation}, Role `{ctx.role}`)\n"
            f"{ctx.to_prompt_context()}\n"
            f"{role_note}\n"
            f"{output}"
        )
        parent_cid = ctx.parents[0].candidate.candidate_id if ctx.parents else None
        txt = self.ed._call_llm(prompt, self.adapter.domain_system_prompt, effort=self.config.effort)
        hyp = f"evo_{ctx.role}_c{self.cycle_idx}"
        for ln in txt.splitlines()[:6]:
            if ln.strip().upper().startswith("HYPOTHESIS:"):
                hyp = ln.split(":", 1)[1].strip()[:260]
                break
        code, error = self._read_evo_candidate(txt, retries=self.ed.config.candidate_repair_retries)
        return (code, hyp, parent_cid) if error is None else None

    def _read_evo_candidate(self, text: str, *, retries: int) -> tuple[str, str | None]:
        """Apply the same bounded static repair to batch and steady-state proposals."""
        attempts = 0
        while True:
            try:
                code, error = self.ed._read_candidate(text)
            except (SyntaxError, ValueError, RecursionError) as exc:
                # Some adapters raise on an unparseable draft instead of returning an error.
                code, error = "", str(exc)
            if error is None:
                if attempts:
                    with self._state_lock:
                        self.n_static_repairs += 1
                return code, None
            if attempts >= retries or self.budget_exhausted():
                return code, error
            if self.config.artifact_kind == "skill_deck":
                prompt = _skill_repair_prompt(error, text)
            else:
                previous = f"```python\n{code}\n```" if code else text
                prompt = (
                    f"Static validation failed: {error}\n\nBroken code:\n{previous}\n\n"
                    "Return ONLY one valid ```python``` block."
                )
            text = self.ed._call_llm(prompt, self.adapter.domain_system_prompt, effort="low")
            attempts += 1

    def _run_full_ed_round(
        self,
        *,
        force_crucible: bool = False,
        crucible_reason_override: str = "",
        diag_cap: int | None = None,
    ) -> dict[str, Any]:
        self.ed_round_idx += 1
        r = self.ed_round_idx
        prev_champ = self.ed.log.champion()
        prev_best = float(prev_champ.score) if prev_champ and prev_champ.score is not None else -1e18
        prev_champ_cid = prev_champ.cid if prev_champ else None

        if force_crucible:
            crucible_mode, crucible_reason = True, (crucible_reason_override or "sparse_evo_stall_crucible")
        else:
            crucible_mode, crucible_reason = self.ed._should_run_crucible(r)

        orig_hpr = self.ed.config.hypotheses_per_round
        orig_min_d = self.ed.config.min_diagnostics_per_round
        orig_max_d = self.ed.config.max_diagnostics_per_round
        if diag_cap is not None:
            self.ed.config.hypotheses_per_round = diag_cap
            self.ed.config.min_diagnostics_per_round = min(orig_min_d, diag_cap)
            self.ed.config.max_diagnostics_per_round = diag_cap
        try:
            hyps = self.ed.propose_hypotheses(r, crucible_mode=crucible_mode, crucible_reason=crucible_reason)
            diags: list[DiagnosticRun] = self.ed.run_diagnostics(hyps, crucible_mode=crucible_mode)
        finally:
            self.ed.config.hypotheses_per_round = orig_hpr
            self.ed.config.min_diagnostics_per_round = orig_min_d
            self.ed.config.max_diagnostics_per_round = orig_max_d

        if self.cal_diag_s is None:
            dt_vals = [float(d.elapsed_s) for d in diags if float(d.elapsed_s) > 0.0]
            if dt_vals:
                self.cal_diag_s = float(statistics.mean(dt_vals))

        theory = self.ed.synthesize_theory(r, diags, crucible_mode=crucible_mode)
        promote_eval, gate_reason, best_diag = self.ed._should_promote_to_full_eval(
            r, hyps, diags, crucible_mode=crucible_mode
        )
        eval_skipped = False
        paradigm_switched = False
        bf_used = 0
        eval_recs: list[CandidateRecord] = []

        if not promote_eval or self.budget_exhausted():
            eval_skipped = True
        else:
            design_crucible = bool(
                crucible_mode or (best_diag is not None and best_diag.exp_class == "rival_paradigm")
            )
            design_exp_class = (
                "rival_paradigm"
                if design_crucible
                else (best_diag.exp_class if best_diag and best_diag.exp_class else "incumbent_patch")
            )
            design_diags: list[DiagnosticRun] | None = None
            if design_crucible:
                design_diags = [d for d in diags if d.exp_class == "rival_paradigm"] or diags
            elif best_diag is not None:
                design_diags = [best_diag]

            is_specialist_promo = "regime_specialist_breakthrough" in gate_reason
            specialist_gated = bool(design_crucible or is_specialist_promo)
            role = (
                "crucible"
                if design_crucible
                else ("deduce_specialist" if is_specialist_promo else "deduce")
            )
            spec = self.ed.design_iteration(
                r,
                slot_idx=0,
                crucible_mode=design_crucible,
                crucible_diagnostics=design_diags,
                exp_class=design_exp_class,
            )
            rec = None
            if self.config.artifact_kind == "skill_deck" and not spec["code"]:
                eval_skipped = True
                gate_reason = "invalid_skill_deck"
            else:
                self.ed._consecutive_eval_skips = 0
                rec, bf_used = self._eval_ed_spec_with_bugfix(
                    round_idx=r,
                    spec=spec,
                    force_full_eval=specialist_gated,
                    specialist_gated=specialist_gated,
                    role=role,
                )
                eval_recs.append(rec)
            if (
                design_crucible
                and rec is not None
                and not rec.invalid
                and not rec.exited_early
                and rec.score is not None
                and float(rec.score) > prev_best
            ):
                paradigm_switched = True
                pname = str(rec.extra.get("paradigm_name") or "rival_paradigm")
                self.ed._pending_paradigm_switch = (
                    f"Round {r} Crucible rival `{rec.cid}` (paradigm=`{pname}`, DEV={rec.score:.4g}) "
                    f"dethroned incumbent `{prev_champ_cid}` (DEV={prev_best:.4g})!"
                )

        if eval_skipped:
            self.ed.n_evals_skipped += 1
            self.ed._consecutive_eval_skips += 1
        if crucible_mode:
            self.ed._last_crucible_round = r
            self.ed.n_crucible_rounds += 1
        if paradigm_switched:
            self.ed.n_paradigm_switches += 1
            self.ed._last_paradigm_switch_round = r
            self.crossed_specialist_cids.clear()
            self.gen0_crossovers_done = 0
        self.ed._round_completed = r
        self.ed._append_journal(
            "round_done",
            {
                "round": r,
                "llm_calls": self.ed.llm_calls,
                "n_bugfix_reruns": self.ed.n_bugfix_reruns,
                "crucible": crucible_mode,
                "paradigm_switch": paradigm_switched,
                "eval_skipped": eval_skipped,
                "pending_paradigm_switch": self.ed._pending_paradigm_switch,
            },
        )
        return {
            "mode": "ed_crucible" if crucible_mode else "ed_deduce",
            "reason": crucible_reason if crucible_mode else gate_reason,
            "diags_ok": sum(1 for d in diags if d.ok),
            "n_diags": len(diags),
            "evals": eval_recs,
            "skipped": eval_skipped,
            "bf_used": bf_used,
            "paradigm_switched": paradigm_switched,
            "theory_v": theory.version,
        }

    def _run_evo_batch(self, *, crossover_only: bool = False) -> dict[str, Any]:
        if crossover_only:
            raw_ctx = self.evo.ask(batch_size=max(4, self.config.batch_size), generation=self.cycle_idx)
            xctx = [c for c in raw_ctx if c.role == "crossover"]
            contexts = (xctx or raw_ctx)[:1]
            self.n_archive_crossovers += 1
        else:
            contexts = self.evo.ask(batch_size=self.config.batch_size, generation=self.cycle_idx)

        proposed: list[tuple[ProposalContext, str, str, str | None]] = []
        if self.config.max_llm_workers > 1 and len(contexts) > 1:
            with ThreadPoolExecutor(max_workers=min(self.config.max_llm_workers, len(contexts))) as ex:
                futs = {ex.submit(self._propose_evo_slot, c): c for c in contexts}
                for fut in as_completed(futs):
                    ctx = futs[fut]
                    out = fut.result()
                    if out is not None:
                        proposed.append((ctx, *out))
            proposed.sort(key=lambda t: t[0].slot)
        else:
            for ctx in contexts:
                if self.budget_exhausted():
                    break
                out = self._propose_evo_slot(ctx)
                if out is not None:
                    proposed.append((ctx, *out))

        eval_recs: list[CandidateRecord] = []
        for ctx, code, hyp, parent_cid in proposed:
            if self.budget_exhausted():
                break
            self.evo_cand_seq += 1
            cid = f"ev_c{self.cycle_idx:02d}_{ctx.role[:4]}_{self.evo_cand_seq:03d}"
            _, rec, _ = self._eval_and_sync(
                code=code,
                cid=cid,
                role=ctx.role,
                hypothesis=hyp,
                parent_cid=parent_cid,
                round_idx=max(1, self.ed_round_idx),
                force_full_eval=False,
                niche_target=ctx.niche_target,
            )
            eval_recs.append(rec)

        return self._evo_batch_result(eval_recs, crossover_only=crossover_only)

    def _evo_batch_result(
        self, eval_recs: list[CandidateRecord], *, crossover_only: bool
    ) -> dict[str, Any]:
        if not crossover_only and eval_recs:
            self.evo_batches_since_theory += 1
            if (
                0 < self.config.evo_passive_theory_every <= self.evo_batches_since_theory
                and not self.budget_exhausted()
            ):
                self.evo_batches_since_theory = 0
                try:
                    self.ed_round_idx += 1
                    self.ed.synthesize_theory(self.ed_round_idx, [], crucible_mode=False)
                except Exception as exc:  # noqa: BLE001
                    self._audit(f"cycle {self.cycle_idx}: passive theory update skipped ({exc})")

        return {
            "mode": "evo_crossover" if crossover_only else "evo_batch",
            "reason": "surgical_specialist_crossover" if crossover_only else "specevolve_batch",
            "diags_ok": 0,
            "n_diags": 0,
            "evals": eval_recs,
            "skipped": False,
            "bf_used": 0,
            "paradigm_switched": False,
            "theory_v": self.ed.log.current_theory().version,
        }

    def _call_critic_llm(self, user_prompt: str, system_prompt: str, effort: str) -> str:
        """Charge a separate reviewer to the proposer's atomic call budget."""
        if self.budget_exhausted():
            return ""
        return self.ed._call_llm(user_prompt, system_prompt, effort=effort, llm_fn=self.critic_llm_fn)

    def _review_candidate(
        self, code: str, proposal: PortfolioProposal, theory: str, meta: dict[str, Any]
    ) -> str:
        """Keep the validated draft until a targeted replacement also passes validation."""
        kind = self.config.artifact_kind
        prompt, system = build_empirical_critic_prompt(
            code, proposal.prompt, artifact_kind=kind, prior_art_text=self.portfolio.prior_art_text
        )
        prompt = f"Domain constraints:\n{self.adapter.domain_system_prompt}\n{theory}\n\n{prompt}"
        try:
            reply = self._call_critic_llm(prompt, system, self.config.critic_effort)
            critique = parse_empirical_critique(reply)
            if critique is None:
                return code
            meta.update(
                critic_traps_count=len(critique.traps),
                critic_fatal_flaw=critique.fatal_flaw,
                critic_repaired=False,
            )
            repair = critique.needs_repair or not self.config.critic_only_when_traps
            with self._state_lock:
                self.n_critic_audits += 1
                self.n_critic_fatal_caught += int(critique.fatal_flaw)
                if not repair:
                    self.n_critic_clean_pass += 1
            if not repair or self.budget_exhausted():
                return code

            text = self.ed._call_llm(
                build_empirical_repair_prompt(code, critique, proposal.prompt, artifact_kind=kind),
                self.adapter.domain_system_prompt,
                effort=self.config.critic_repair_effort or proposal.effort,
            )
            repaired, error = self._read_evo_candidate(text, retries=1)
        except (ReplyCutOff, _LLMCallLimitReached):
            return code
        if error is not None:
            return code
        with self._state_lock:
            self.n_critic_repairs += 1
        meta["critic_repaired"] = True
        return repaired

    def _portfolio_trial(
        self,
        proposal: PortfolioProposal,
        theory: str,
        rescue: dict[str, dict[str, float]] | None,
    ) -> _Trial:
        """Worker path. Only code claims, model accounting and SpecEval are shared."""
        prompt = f"{theory}\n\n{proposal.prompt}" if theory else proposal.prompt
        try:
            text = self.ed._call_llm(prompt, self.adapter.domain_system_prompt, effort=proposal.effort)
            code, error = self._read_evo_candidate(text, retries=self.ed.config.candidate_repair_retries)
        except ReplyCutOff:
            if self.config.artifact_kind == "skill_deck":
                return _Trial(error="Response truncated. Provide a shorter complete SkillDeck.")
            return _Trial(error="Response truncated; provide shorter complete code.")

        if error is not None:
            return _Trial(error=str(error)[:300])
        meta: dict[str, Any] = {"arm_name": proposal.arm_name} if proposal.arm_name else {}
        if self.config.enable_empirical_critic and (
            self.config.critic_on_fast_slots or proposal.effort != "low"
        ):
            code = self._review_candidate(code, proposal, theory, meta)
        if not self.portfolio.claim(code):
            return _Trial()

        with self._eval_sem:
            start = time.perf_counter()
            result = evaluate_via_speceval(
                self.se,
                code,
                candidate_id=f"steady_trial_{proposal.serial}",
                specialist_shard_elites=rescue,
                specialist_rescue_margin=self.config.specialist_rescue_margin,
                se_lock=self._se_lock,
            )
            return _Trial(code, result, time.perf_counter() - start, extra_meta=meta)

    def _ingest_trial(self, proposal: PortfolioProposal, trial: _Trial) -> CandidateRecord | None:
        """Only the coordinator updates the archive, journals, and arm statistics."""
        with self._state_lock:
            rec = None
            if trial.result is not None:
                ctx = proposal.context
                self.evo_cand_seq += 1
                if ctx.role == "crossover":
                    self.n_archive_crossovers += 1
                _, rec, _ = self._record_evaluation(
                    trial.result,
                    trial.wall_s,
                    code=trial.code,
                    role=ctx.role,
                    hypothesis=f"evo_{ctx.role}_c{ctx.generation}",
                    parent_cid=ctx.parents[0].candidate.candidate_id if ctx.parents else None,
                    round_idx=max(1, self.ed_round_idx),
                    generation=ctx.generation,
                    niche_target=ctx.niche_target,
                    extra_meta=trial.extra_meta,
                )
            self.portfolio.ingest(proposal.serial, trial.result, error=trial.error)
            return rec

    def _run_steady_state_evolution(self, cycles: int) -> tuple[dict[str, Any], str | None]:
        """Refill each free slot immediately. Cycle boundaries only commit completed work."""
        scheduler = self.portfolio
        batch = self.config.batch_size
        target = scheduler.completed + cycles * batch
        pending: dict[Future[_Trial], PortfolioProposal] = {}
        records: list[CandidateRecord] = []
        best_before, cpu_before = self.best_score(), self.total_compute_s()
        last = self._cycle_result("evo_batch", 0, 0)
        stopped: str | None = None
        misses = 0
        # An evaluation-only budget cannot stop a stream of invalid or duplicate
        # responses. Allow at least the entire opening wave before draining it.
        unbounded_calls = self.budget_exhausted_fn is None and all(
            limit is None or not math.isfinite(limit)
            for limit in (self.config.max_llm_calls, self.config.timeout_s)
        )
        miss_limit = max(len(scheduler.arm_trials), scheduler.batch) if unbounded_calls else math.inf

        with ThreadPoolExecutor(max_workers=scheduler.width) as pool:
            while True:
                width = scheduler.width
                if self.config.plateau_evals > 0:
                    # Reserve only as many slots as can finish before a plateau.
                    # An improvement reopens the window on the next refill.
                    remaining = self.config.plateau_evals - self.evals_since_global_best
                    if scheduler.completed >= batch and remaining <= 0:
                        stopped = "plateau"
                    width = min(width, max(batch - scheduler.completed, remaining))
                while (
                    stopped is None
                    and misses < miss_limit
                    and len(pending) < width
                    and scheduler.completed + len(pending) < target
                ):
                    stopped = self._budget_stop_reason()
                    if stopped is not None:
                        break
                    # ask() reads live SpecEval diversity statistics.
                    with self._se_lock:
                        contexts = self.evo.ask(
                            batch_size=scheduler.batch, generation=1 + scheduler.sequence // scheduler.batch
                        )
                    proposal = scheduler.ask(contexts, self._progress())
                    theory = self._concise_theory_header(hide_champion=proposal.context.hide_champion)
                    elites = self.shard_regime_elites.get("shard_1")
                    rescue = {"shard_1": dict(elites)} if proposal.rescue and elites else None
                    pending[pool.submit(self._portfolio_trial, proposal, theory, rescue)] = proposal

                if not pending:
                    if misses >= miss_limit:
                        stopped = "no_evaluable_candidates"
                    break
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    proposal = pending.pop(future)
                    try:
                        trial = future.result()
                    except RuntimeError as exc:
                        if "llm call limit" not in str(exc).lower():
                            raise
                        scheduler.release(proposal.serial)
                        stopped = "llm_call_limit_reached"
                        continue

                    rec = self._ingest_trial(proposal, trial)
                    if rec is None:
                        misses += 1
                        continue
                    misses = 0
                    records.append(rec)
                    if len(records) == batch:
                        last = self._commit_evo_cycle(records, best_before, cpu_before)
                        records = []
                        best_before, cpu_before = self.best_score(), self.total_compute_s()

        if records:
            last = self._commit_evo_cycle(records, best_before, cpu_before)
        elif stopped is not None:
            # Failures and duplicates consume calls even if no evaluation completed.
            self._save_state()
        return last, stopped

    def _commit_evo_cycle(
        self, records: list[CandidateRecord], best_before: float, cpu_before: float
    ) -> dict[str, Any]:
        self.cycle_idx += 1
        result = self._evo_batch_result(records, crossover_only=False)
        return self._finish_cycle(result, best_before, cpu_before)

    def classify_domain_backbone(self) -> dict[str, Any]:
        """Run one upfront Cycle-0 LLM call to pick ``deductive`` vs. ``evolutionary``.

        - Choosing ``evolutionary`` locks immediately at Cycle 0 (0 s calibration probe cost).
        - Choosing ``deductive`` leaves ``locked_backbone=None`` so Cycle 1 still verifies
          empirically that ``3 * cal_diag_s < 0.5 * cal_eval_s`` (falling back to ``evolutionary``
          if probes on an unfamiliar simulator turn out unexpectedly slow).
        """
        seeds = [c for c in self.ed.log.candidates if c.round_idx == 0 and c.score is not None]
        seed_scores = [float(c.score) for c in seeds if c.score is not None]
        seed_lines = [len(c.code.splitlines()) for c in seeds if c.code]
        seed_eval_times = [float(c.eval_cpu_s) for c in seeds if float(c.eval_cpu_s or 0.0) > 0.0]
        seed_summary = (
            f"{len(seeds)} starter candidates, score range {min(seed_scores):.2f}..{max(seed_scores):.2f}, "
            f"median {int(statistics.median(seed_lines))} lines of code"
            if seed_scores and seed_lines
            else f"{len(seeds)} starter candidates"
        )
        if seed_eval_times:
            seed_summary += f", median starter full-eval time {statistics.median(seed_eval_times):.2f}s"
        budget_parts = []
        if self.config.eval_cpu_budget_s is not None:
            budget_parts.append(
                f"total_run_compute_budget={self.config.eval_cpu_budget_s:.0f}s "
                "(total across the entire run, NOT per candidate)"
            )
        else:
            budget_parts.append("no fixed total compute timer")
        if self.config.max_llm_calls is not None:
            budget_parts.append(f"total_run_max_llm_calls={self.config.max_llm_calls}")
        if self.config.timeout_s is not None:
            budget_parts.append(
                f"total_run_wall_timeout={self.config.timeout_s:.0f}s "
                "(entire run stops at this wall-clock limit)"
            )
        budget_parts.append(f"per_diagnostic_timeout={self.config.diagnostic_timeout_s:.0f}s")
        budget_txt = "; ".join(budget_parts)
        prompt = (
            "=== CYCLE-0 SEARCH BACKBONE CLASSIFICATION ===\n\n"
            "Choose ONE search backbone for this optimization problem before running evaluations:\n\n"
            "1. `evolutionary` (asynchronous steady-state portfolio search with SpecEvolve archive "
            "crossover, specialist exploration, and SpecEval conformal early exit):\n"
            "   Choose `evolutionary` when ANY of these hold:\n"
            "   - Diagnostic scripts pay fixed per-variant compilation, JIT, GPU kernel build, container startup, "
            "or model-training overhead (fixed overhead is paid on every diagnostic variant even when testing only "
            "a few inputs, so running 3 diagnostic probes per round costs a large fraction of — or more than — a "
            "full candidate evaluation).\n"
            "   - Candidate quality is governed by an anytime / time-boxed stochastic search or combinatorial "
            "metaheuristic (fixed per-instance time cap) where short sub-budget probes on a tiny subset are "
            "noisy and poorly predict full-benchmark breakthroughs, so parallel evolutionary search + archive "
            "diversity beats serial hypothesis-testing.\n"
            "   - Total run limits are tight (`total_run_max_llm_calls <= 40` or `total_run_wall_timeout <= 300s`), "
            "favoring parallel single-call proposals over serial 6-8-call deductive rounds.\n\n"
            "2. `deductive` (full EmpiricalDeductionEngine with 2-stage parallel diagnostic prototypes, "
            "cumulative Two-Layer Working Theory, paired-screen skipping, Crucible paradigm switches + "
            "SpecEval specialist-preserving early exit + archive crossover):\n"
            "   Choose `deductive` when ALL of these hold:\n"
            "   - Diagnostic Python scripts run fast and compilation-free (sub-second to a few seconds, "
            "much cheaper than a full evaluation).\n"
            "   - The domain is mechanistically inspectable: measuring intermediate quantities on dev inputs "
            "(such as per-regime breakdowns, residuals, bitrates, hit/miss traces, or paired A/B ablations) "
            "directly explains why candidates fail and reliably predicts full-benchmark gains.\n"
            "   - Compute, wall-clock, and call limits are large enough to amortize iterative hypothesis -> "
            "diagnostic -> theory -> design rounds.\n\n"
            f"DOMAIN: {self.adapter.domain_name}\n"
            f"REGIMES ({len(self.adapter.regime_names)}): {', '.join(self.adapter.regime_names)}\n"
            f"STARTERS: {seed_summary}\n"
            f"LIMITS: {budget_txt}\n\n"
            f"PROBLEM DESCRIPTION:\n{self.adapter.domain_system_prompt[:3000]}\n\n"
            f"DIAGNOSTIC SANDBOX CAPABILITIES:\n{self.adapter.diagnostic_api_docs[:2500]}\n\n"
            "Return ONLY one JSON block:\n"
            "```json\n"
            '{"backbone": "deductive" | "evolutionary", "confidence": "high" | "medium" | "low", '
            '"reason": "One concise sentence naming the decisive domain property."}\n'
            "```"
        )
        sys_prompt = (
            "You are a concise, calibrated optimization-systems router. Classify the problem strictly from "
            "its evaluation physics, diagnostic informativeness, and resource limits. Return valid JSON."
        )
        try:
            txt = self.ed._call_llm(prompt, sys_prompt, effort=self.config.classifier_effort)
            parsed = extract_json_object(txt)
        except Exception as exc:  # noqa: BLE001
            self.cycle0_backbone = "fallback_timing"
            self.cycle0_confidence = "low"
            self.cycle0_reason = f"classifier_error ({type(exc).__name__}: {exc})"
            self._audit(f"CYCLE-0 ROUTER fallback to Cycle-1 timing ({self.cycle0_reason})")
            return {
                "backbone": None,
                "confidence": self.cycle0_confidence,
                "reason": self.cycle0_reason,
            }

        choice = str(parsed.get("backbone") or "").strip().lower()
        conf = str(parsed.get("confidence") or "medium").strip().lower()
        reason = str(parsed.get("reason") or "").strip()[:240]
        if choice not in ("deductive", "evolutionary"):
            self.cycle0_backbone = "fallback_timing"
            self.cycle0_confidence = "low"
            self.cycle0_reason = f"unparseable_choice({choice!r})"
            self._audit(f"CYCLE-0 ROUTER fallback to Cycle-1 timing ({self.cycle0_reason})")
            return {
                "backbone": None,
                "confidence": self.cycle0_confidence,
                "reason": self.cycle0_reason,
            }

        self.cycle0_backbone = choice
        self.cycle0_confidence = conf if conf in ("high", "medium", "low") else "medium"
        self.cycle0_reason = reason
        if choice == "evolutionary":
            self.locked_backbone = "evolutionary"
            self.backbone_source = "cycle0_llm"
            self._audit(
                f"CYCLE-0 ROUTER -> LOCKED BACKBONE=evolutionary "
                f"(confidence={self.cycle0_confidence}; 0s calibration tax): {reason}"
            )
        else:
            self._audit(
                f"CYCLE-0 ROUTER -> deductive (confidence={self.cycle0_confidence}; "
                f"pending Cycle-1 timing backstop): {reason}"
            )
        return {
            "backbone": choice,
            "confidence": self.cycle0_confidence,
            "reason": reason,
        }

    def _maybe_lock_backbone(self) -> None:
        if self.locked_backbone is None and self.cal_diag_s is not None and self.cal_eval_s is not None:
            self.cal_ratio = (3.0 * self.cal_diag_s) / max(0.1, self.cal_eval_s)
            timing_pick = "deductive" if self.cal_ratio < 0.50 else "evolutionary"
            self.locked_backbone = timing_pick
            if self.cycle0_backbone == "deductive":
                self.backbone_source = (
                    "cycle0_llm+cycle1_verified"
                    if timing_pick == "deductive"
                    else "cycle1_timing_override"
                )
            else:
                self.backbone_source = "cycle1_timing"
            self._audit(
                f"LOCKED BACKBONE={self.locked_backbone} [{self.backbone_source}] "
                f"(cal_diag={self.cal_diag_s:.2f}s, cal_eval={self.cal_eval_s:.2f}s, 3d/e={self.cal_ratio:.2f})"
            )

    def run_cycle(self) -> dict[str, Any]:
        """Run one cycle of Epistemic Evolution and persist crash-safe state."""
        result, _ = self._advance(continuous=False)
        return result

    def _advance(self, *, continuous: bool) -> tuple[dict[str, Any], str | None]:
        if (
            self.locked_backbone is None
            and self.cycle0_backbone is None
            and self.config.backbone_mode == "auto"
        ):
            self.classify_domain_backbone()

        self._maybe_lock_backbone()

        if self.locked_backbone == "evolutionary":
            stall_limit = self.config.evo_stall_crucible_evals
            budget_s = float(self.config.eval_cpu_budget_s or 480.0)
            diag_cap_ok = self.ed.total_diagnostic_cpu_s < self.config.evo_max_diag_budget_share * budget_s
            can_stall_crucible = (
                stall_limit > 0
                and self.evals_since_global_best >= stall_limit
                and self.cycle_idx + 1 - self.last_evo_crucible_cycle >= self.config.evo_crucible_cooldown_cycles
                and diag_cap_ok
            )
            if not can_stall_crucible:
                cycles = max(0, self.config.max_cycles - self.cycle_idx)
                if not continuous or stall_limit > 0:
                    cycles = min(1, cycles)
                return self._run_steady_state_evolution(cycles)

        self.cycle_idx += 1
        best_before = self.best_score()
        cpu_before = self.total_compute_s()
        last_mode = self.mode_history[-1].get("mode") if self.mode_history else None

        if self.locked_backbone is None:
            if self.cal_diag_s is None:
                res = self._run_full_ed_round()
            else:
                spec = self._best_uncrossed_specialist(allow_seeds=True)
                if spec is not None:
                    _, _, cid = spec
                    self.crossed_specialist_cids.add(cid)
                    if cid in self.seed_cids:
                        self.gen0_crossovers_done += 1
                    res = self._run_evo_batch(crossover_only=True)
                else:
                    res = self._run_evo_batch(crossover_only=False)
            self._maybe_lock_backbone()
        elif self.locked_backbone == "deductive":
            spec = self._best_uncrossed_specialist(allow_seeds=True)
            if spec is not None and last_mode != "evo_crossover":
                gap, reg, cid = spec
                self.crossed_specialist_cids.add(cid)
                if cid in self.seed_cids:
                    self.gen0_crossovers_done += 1
                res = self._run_evo_batch(crossover_only=True)
                res["reason"] = f"archive_specialist_fusion({cid} +{gap:.2f} on {reg})"
            else:
                res = self._run_full_ed_round()
        else:
            self.last_evo_crucible_cycle = self.cycle_idx
            res = self._run_full_ed_round(
                force_crucible=True,
                crucible_reason_override=(
                    f"evo_backbone_stall({self.evals_since_global_best} evals, "
                    f"diag_s={self.ed.total_diagnostic_cpu_s:.1f}s)"
                ),
                diag_cap=2,
            )
        return self._finish_cycle(res, best_before, cpu_before), None

    def _finish_cycle(self, res: dict[str, Any], best_before: float, cpu_before: float) -> dict[str, Any]:
        mode = str(res["mode"])
        self.mode_counts[mode] = self.mode_counts.get(mode, 0) + 1
        best_after = self.best_score()
        cycle_cpu_s = max(0.0, self.total_compute_s() - cpu_before)
        eval_recs: list[CandidateRecord] = list(res["evals"])

        self.mode_history.append(
            {
                "cycle": self.cycle_idx,
                "backbone": self.locked_backbone,
                "mode": mode,
                "n_diags": res["n_diags"],
                "diags_ok": res["diags_ok"],
                "n_evals": len(eval_recs),
                "skipped": bool(res["skipped"]),
                "bf_used": int(res["bf_used"]),
                "paradigm_switched": bool(res["paradigm_switched"]),
                "best_before": round(best_before, 4),
                "best_after": round(best_after, 4),
                "global_gain": round(max(0.0, best_after - best_before), 4),
                "cpu_s": round(cycle_cpu_s, 3),
                "reason": str(res["reason"])[:180],
            }
        )
        if mode in ("evo_batch", "evo_crossover"):
            # The deduction journal rolls back everything past its last round_done.
            self.ed._append_journal(
                "round_done",
                {
                    "round": self.ed_round_idx,
                    "llm_calls": self.ed.llm_calls,
                    "pending_paradigm_switch": self.ed._pending_paradigm_switch,
                },
            )
        self._save_state()

        ev_bits = ", ".join(
            f"{r.extra.get('role', 'ev')}:{r.score:.2f}"
            if (r.score is not None and not r.invalid and not r.exited_early)
            else (f"{r.extra.get('role', 'ev')}:EXIT" if r.exited_early else f"{r.extra.get('role', 'ev')}:INV")
            for r in eval_recs
        )
        sw_tag = " +SWITCH" if res["paradigm_switched"] else ""
        bf_tag = f" bf={res['bf_used']}" if res["bf_used"] else ""
        self._audit(
            f"CYCLE {self.cycle_idx:02d} [{self.locked_backbone or 'cal'}] mode={mode}{sw_tag} "
            f"({str(res['reason'])[:100]}) | diags={res['diags_ok']}/{res['n_diags']} "
            f"evals=[{ev_bits}]{bf_tag} best={best_after:.3f} "
            f"| cpu={self.total_compute_s():.1f}s (diag={self.ed.total_diagnostic_cpu_s:.1f}s "
            f"eval={self.ed.total_eval_cpu_s:.1f}s) llm_calls={self.ed.llm_calls}"
        )
        if self.on_cycle_end is not None:
            self.on_cycle_end()
        return self._cycle_result(mode, res["n_diags"], len(eval_recs))

    def _cycle_result(self, mode: str, n_diags: int, n_evals: int) -> dict[str, Any]:
        return {
            "cycle_idx": self.cycle_idx,
            "backbone": self.locked_backbone,
            "mode": mode,
            "n_diags": n_diags,
            "n_evals": n_evals,
            "best_score": self.best_score(),
            "total_cpu_s": self.total_compute_s(),
        }

    def run(self) -> dict[str, Any]:
        """Run Epistemic Evolution until ``max_cycles`` or compute/call/time limits."""
        stopped_reason = "completed_cycles"
        while self.cycle_idx < self.config.max_cycles:
            reason = self._budget_stop_reason()
            if reason is not None:
                stopped_reason = reason
                break
            try:
                _, reason = self._advance(continuous=True)
                if reason is not None:
                    stopped_reason = reason
                    break
            except ReplyCutOff as exc:
                self._audit(f"cycle {self.cycle_idx}: ReplyCutOff ({exc}); continuing")
            except RuntimeError as exc:
                low = str(exc).lower()
                if "llm call limit" in low:
                    stopped_reason = "llm_call_limit_reached"
                    self._audit(f"STOPPED: {exc}")
                    break
                raise

        summary = self.build_summary(stopped_reason=stopped_reason)
        self._write_json(self.out_dir / "summary.json", summary)
        (self.out_dir / "theory_final.md").write_text(
            self.ed.log.current_theory().to_markdown(),
            encoding="utf-8",
        )
        return summary

    def build_summary(self, *, stopped_reason: str = "in_progress") -> dict[str, Any]:
        with self._state_lock, self._se_lock:
            return self._build_summary(stopped_reason)

    def _build_summary(self, stopped_reason: str) -> dict[str, Any]:
        evo_res = self.evo.summary(stopped_reason=stopped_reason)
        champ = self.ed.log.champion()
        evolved = [c for c in self.ed.log.candidates if c.round_idx > 0]
        th = self.ed.log.current_theory()
        tot_cpu = self.total_compute_s()
        return {
            "domain": self.adapter.domain_name,
            "engine": "epistemic_evolution",
            "seed": self.config.seed,
            "backbone_mode": self.config.backbone_mode,
            "locked_backbone": self.locked_backbone,
            "backbone_source": self.backbone_source,
            "cycle0_backbone": self.cycle0_backbone,
            "cycle0_confidence": self.cycle0_confidence,
            "cycle0_reason": self.cycle0_reason,
            "cal_diag_s": round(self.cal_diag_s, 3) if self.cal_diag_s is not None else None,
            "cal_eval_s": round(self.cal_eval_s, 3) if self.cal_eval_s is not None else None,
            "cal_ratio": round(self.cal_ratio, 3) if self.cal_ratio is not None else None,
            "stopped_reason": stopped_reason,
            "cycles_completed": self.cycle_idx,
            "ed_rounds_completed": self.ed_round_idx,
            "mode_counts": dict(self.mode_counts),
            "mode_history": list(self.mode_history),
            "n_diagnostics": len(self.ed.log.diagnostics),
            "n_diagnostics_ok": sum(1 for d in self.ed.log.diagnostics if d.ok),
            "n_deductive_skips": self.ed.n_evals_skipped,
            "n_crucibles": self.ed.n_crucible_rounds,
            "n_paradigm_switches": self.ed.n_paradigm_switches,
            "n_bugfix_reruns": self.ed.n_bugfix_reruns,
            "n_archive_crossovers": self.n_archive_crossovers,
            "n_force_full_evals": self.n_force_full_evals,
            "n_specialist_rescues": self.n_specialist_rescues,
            "n_crucible_early_exits": self.n_crucible_early_exits,
            **self._review_counts(),
            "n_evaluated": len(evolved),
            "n_early_exits": sum(1 for c in evolved if c.exited_early),
            "n_invalid": sum(1 for c in evolved if c.invalid),
            "n_niches": len(evo_res.elites),
            "n_pareto_front": len(evo_res.pareto_front),
            "slice_elite_scores": {
                r: round(float(el.slice_scores.get(r, 0.0)), 4) for r, el in evo_res.slice_elites.items()
            },
            "theory_versions": th.version,
            "n_domain_physics": len(th.domain_physics),
            "n_confirmed_laws": len(th.confirmed_laws),
            "n_falsified_hypotheses": len(th.falsified_hypotheses),
            "best_cid": champ.cid if champ else None,
            "best_dev": round(float(champ.score), 4)
            if champ and champ.score is not None
            else round(self.best_score(), 4),
            "best_dev_regimes": {k: round(v, 4) for k, v in self.champion_regimes().items()},
            "total_diagnostic_cpu_s": round(self.ed.total_diagnostic_cpu_s, 3),
            "total_eval_cpu_s": round(self.ed.total_eval_cpu_s, 3),
            "total_cpu_s": round(tot_cpu, 3),
            "diag_cpu_share": round(self.ed.total_diagnostic_cpu_s / max(1e-6, tot_cpu), 4),
            "speceval_stats": dict(evo_res.eval_stats),
            "role_counts": dict(evo_res.role_counts),
            "role_improvements": dict(evo_res.role_improvements),
            "llm_calls": self.ed.llm_calls,
            "wall_s": round(time.perf_counter() - self.wall_t0, 2),
        }
