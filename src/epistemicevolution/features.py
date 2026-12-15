"""Zero-dependency code and text features, adaptive AST niching, error normalization,
and trajectory digest formatting for ``SpecEvolve``.

All utilities run in pure Python standard library math so ``epistemicevolution`` keeps zero
third-party runtime dependencies.
"""

from __future__ import annotations

import ast
import math
import re
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

from .skills import SkillDeck, try_parse_skill_deck

AST_FEATURE_NAMES: tuple[str, ...] = (
    "ast_depth",
    "cyclomatic_complexity",
    "loop_count",
    "loop_nesting_max",
    "branch_count",
    "function_def_count",
    "comprehension_count",
    "call_count",
    "comparison_count",
    "subscript_count",
    "numeric_literal_count",
    "math_op_count",
    "import_count",
    "code_length",
)
N_AST_FEATURES: int = len(AST_FEATURE_NAMES)

TEXT_FEATURE_NAMES: tuple[str, ...] = (
    "active_card_count",
    "unique_trigger_tokens",
    "unique_guidance_tokens",
    "cards_with_escalation",
    "cards_with_anti_pattern",
    "mean_card_length",
    "max_card_length",
    "bullet_count",
    "conditional_count",
    "negation_count",
    "identifier_count",
    "trace_grounded_cards",
    "vocabulary_size",
    "rendered_prompt_length",
)

_CODE_CONSTRUCT_NODES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.Import,
    ast.ImportFrom,
    ast.Assign,
    ast.AugAssign,
    ast.AnnAssign,
    ast.Return,
    ast.Lambda,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
)

_LOOP_NODES = (ast.For, ast.AsyncFor, ast.While)
_COMP_NODES = (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp)

_ERROR_FRAME_RE = re.compile(
    r"^\s*ERROR\s*\([^)]*\)\s*(?:at\s+gen=\d+\s+slot=\d+\s+role=\S+\s*)?:\s*",
    re.IGNORECASE,
)
_HEX_RE = re.compile(r"0x[0-9a-f]+", re.IGNORECASE)
_PATH_RE = re.compile(r"(?:/[\w.\-]+)+")
_NON_ALPHA_RE = re.compile(r"[^a-z_\s]+")


def ast_structural_features(
    code: Any,
    *,
    require_code: bool = False,
) -> tuple[float, ...] | None:
    """Compute a 14-dimensional ``log1p``-damped structural AST fingerprint for Python code.

    Returns ``None`` if ``code`` is not a non-empty string or cannot be parsed as Python.
    When ``require_code=True``, also returns ``None`` for trivial bare identifiers/literals
    that lack any Python code-defining construct (preventing plain text labels from being
    treated as source code).
    """
    if not isinstance(code, str) or not code.strip():
        return None
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError):
        return None

    has_code_construct = False
    max_depth = 0
    max_loop_nesting = 0
    cyclomatic = 1
    loop_count = 0
    branch_count = 0
    fn_def_count = 0
    comp_count = 0
    call_count = 0
    cmp_count = 0
    sub_count = 0
    num_count = 0
    math_op_count = 0
    import_count = 0

    # Single iterative DFS traversal avoids CPython recursion limits on deep ASTs.
    stack: list[tuple[ast.AST, int, int]] = [(tree, 1, 0)]
    while stack:
        node, depth, loop_nest = stack.pop()
        max_depth = max(max_depth, depth)
        max_loop_nesting = max(max_loop_nesting, loop_nest)

        if not has_code_construct and isinstance(node, _CODE_CONSTRUCT_NODES):
            has_code_construct = True

        is_loop = isinstance(node, _LOOP_NODES)
        if isinstance(node, (ast.If, ast.ExceptHandler)) or is_loop:
            cyclomatic += 1
        elif isinstance(node, ast.BoolOp):
            cyclomatic += max(0, len(node.values) - 1)

        if is_loop:
            loop_count += 1
        if isinstance(node, ast.If):
            branch_count += 1
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_def_count += 1
        if isinstance(node, _COMP_NODES):
            comp_count += 1
        if isinstance(node, ast.Call):
            call_count += 1
        if isinstance(node, ast.Compare):
            cmp_count += 1
        if isinstance(node, ast.Subscript):
            sub_count += 1
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            num_count += 1
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            math_op_count += 1
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_count += 1

        next_loop = loop_nest + 1 if is_loop else loop_nest
        max_loop_nesting = max(max_loop_nesting, next_loop)
        next_depth = depth + 1
        for child in ast.iter_child_nodes(node):
            stack.append((child, next_depth, next_loop))

    if require_code and not has_code_construct:
        return None

    raw = (
        max_depth,
        cyclomatic,
        loop_count,
        max_loop_nesting,
        branch_count,
        fn_def_count,
        comp_count,
        call_count,
        cmp_count,
        sub_count,
        num_count,
        math_op_count,
        import_count,
        len(code),
    )
    return tuple(math.log1p(float(v)) for v in raw)


_WORD = re.compile(r"\w+(?:['’]\w+)?")
_STEP_MARKER = r"(?:\d+[.)]|step[ \t]+\d+[:.)]?)"
_BULLET = re.compile(rf"^[ \t]*(?:[-*+•]|{_STEP_MARKER})[ \t]+", re.IGNORECASE | re.MULTILINE)
_STEP = re.compile(rf"^{_STEP_MARKER}[ \t]+", re.IGNORECASE)
_CONDITIONAL = re.compile(r"\b(?:only if|if|when|unless|before|whenever)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:never|do not|must not|not|don['’]t|without|avoid)\b", re.IGNORECASE)
_ESCALATION = re.compile(r"\b(?:escalat\w*|before dismissing|seek help)\b", re.IGNORECASE)
_IDENTIFIER = re.compile(
    r"`[^`\n]+`|(?:\b[\w.-]+)?(?:/[\w.-]+)+|\b[\w.-]+:(?:\d+|line)\b"
    r"|\b\w+_\w+\b|\b[A-Za-z]*[a-z][A-Z]\w*\b"
)


def _text_vector(
    text: str,
    lengths: list[int],
    counts: tuple[int, int, int, int, int],
    bullet_count: int,
    grounded_or_numbered: int,
    total_length: int,
) -> tuple[float, ...]:
    raw = (
        *counts,
        sum(lengths) / max(1, len(lengths)),
        max(lengths, default=0),
        bullet_count,
        len(_CONDITIONAL.findall(text)),
        len(_NEGATION.findall(text)),
        len(_IDENTIFIER.findall(text)),
        grounded_or_numbered,
        len(set(_WORD.findall(text.lower()))),
        total_length,
    )
    return tuple(math.log1p(value) for value in raw)


def _skill_deck_features(deck: SkillDeck) -> tuple[float, ...]:
    cards = deck.active_cards()
    texts = ["\n".join(s.strip() for s in card._fields() if s.strip()) for card in cards]
    guidance = "\n".join(card.guidance for card in cards)
    return _text_vector(
        "\n".join(texts),
        [len(s) for s in texts],
        (
            len(cards),
            len({token for card in cards for token in _WORD.findall(card.trigger.lower())}),
            len(set(_WORD.findall(guidance.lower()))),
            sum(bool(card.escalation_rule.strip()) for card in cards),
            sum(bool(card.anti_pattern.strip()) for card in cards),
        ),
        len(_BULLET.findall(guidance)),
        sum(bool(card.source_traces) for card in cards),
        len(deck.render_prompt()),
    )


def text_structural_features(text: Any) -> tuple[float, ...] | None:
    """Return 14 log-damped features for a serialized deck or free-form prompt."""
    if not isinstance(text, str) or not text.strip():
        return None
    deck = try_parse_skill_deck(text)
    if deck is not None:
        return deck.structural_features()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return _text_vector(
        text,
        [len(line) for line in lines],
        (
            sum(line.startswith("#") or line.endswith(":") for line in lines),
            len(set(lines)),
            len(set(_WORD.findall(text))),
            sum(bool(_ESCALATION.search(line)) for line in lines),
            sum(bool(_NEGATION.search(line)) or "anti-pattern" in line.lower() for line in lines),
        ),
        len(_BULLET.findall(text)),
        sum(bool(_STEP.match(line)) for line in lines),
        len(text),
    )


def artifact_structural_features(artifact: Any, *, require_code: bool = False) -> tuple[float, ...] | None:
    """Use Python features for code and textual features for prompts and skill decks."""
    vec = ast_structural_features(artifact, require_code=require_code)
    if require_code:
        return vec
    if vec is None:
        return text_structural_features(artifact)
    # JSON dictionaries (even ones with true/false names) are also Python expressions.
    deck = try_parse_skill_deck(artifact)
    return deck.structural_features() if deck is not None else vec


class _WelfordStandardizer:
    """Online per-dimension Welford z-score standardizer (pure Python)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0
        self.mean = [0.0] * dim
        self.m2 = [0.0] * dim

    def update(self, vec: Sequence[float]) -> None:
        self.n += 1
        inv_n = 1.0 / self.n
        for i in range(self.dim):
            x = float(vec[i])
            delta = x - self.mean[i]
            self.mean[i] += delta * inv_n
            delta2 = x - self.mean[i]
            self.m2[i] += delta * delta2

    def transform(self, vec: Sequence[float]) -> list[float]:
        if self.n < 2:
            return [float(vec[i]) - self.mean[i] for i in range(self.dim)]
        denom = float(self.n - 1)
        out = [0.0] * self.dim
        for i in range(self.dim):
            var = self.m2[i] / denom
            std = math.sqrt(var) if var > 1e-9 else 1.0
            out[i] = (float(vec[i]) - self.mean[i]) / std
        return out


def _sq_dist(a: Sequence[float], b: Sequence[float]) -> float:
    return sum((x - y) * (x - y) for x, y in zip(a, b))


class AstClusterArchive:
    """Cluster Python code or, with allow_text_features, text and skill decks.

    Uses online Welford standardization over the 14-d AST structural fingerprint so no
    single metric (such as source length) dominates clustering, and warm-starts periodic
    re-clustering from existing centroids so cell identities (``ast_0..ast_{k-1}``) stay
    continuous across generations.
    """

    def __init__(
        self,
        *,
        n_clusters: int = 8,
        min_samples: int = 6,
        recluster_every: int = 12,
        allow_text_features: bool = False,
    ) -> None:
        self.n_clusters = max(2, int(n_clusters))
        self.min_samples = max(2, int(min_samples))
        self.recluster_every = max(2, int(recluster_every))
        self.allow_text_features = allow_text_features
        self._stats = _WelfordStandardizer(N_AST_FEATURES)
        self._samples: list[tuple[Hashable, tuple[float, ...]]] = []
        self._warmup_centers: list[tuple[float, ...]] = []
        self._centroids: list[list[float]] = []
        self._admits_since_recluster: int = 0

    def _vector(self, vec: tuple[float, ...] | str | None, code: Any) -> tuple[float, ...] | None:
        if isinstance(vec, str):
            code = vec
        elif vec is not None:
            return vec
        if self.allow_text_features:
            return artifact_structural_features(code)
        return ast_structural_features(code, require_code=True)

    def assign(self, vec: tuple[float, ...] | str | None = None, *, code: Any = None) -> str:
        """Assign a vector or payload without mutating archive state."""
        vec = self._vector(vec, code)
        if vec is None:
            return "default"
        z = self._stats.transform(vec)
        if self._centroids:
            best_idx = min(range(len(self._centroids)), key=lambda i: _sq_dist(z, self._centroids[i]))
            return f"ast_{best_idx}"
        if self._warmup_centers:
            best_idx = min(
                range(len(self._warmup_centers)),
                key=lambda i: _sq_dist(z, self._stats.transform(self._warmup_centers[i])),
            )
            return f"ast_{best_idx}"
        return "ast_0"

    def add(
        self, key: Hashable, vec: tuple[float, ...] | str | None = None, *, code: Any = None
    ) -> tuple[str, dict[Hashable, str] | None]:
        """Admit a vector or payload, returning ``(niche, optional_recluster_map)``."""
        vec = self._vector(vec, code)
        if vec is None:
            return "default", None
        self._stats.update(vec)
        self._samples.append((key, vec))
        self._admits_since_recluster += 1

        z = self._stats.transform(vec)
        n = len(self._samples)

        # Before reaching min_samples, open distinct cells lazily for structurally different code
        # so MAP-Elites diversity works immediately from Gen 0 without waiting for a large archive.
        if n < self.min_samples:
            if not self._warmup_centers:
                self._warmup_centers.append(vec)
                return "ast_0", None
            best_idx = min(
                range(len(self._warmup_centers)),
                key=lambda i: _sq_dist(z, self._stats.transform(self._warmup_centers[i])),
            )
            dist_sq = _sq_dist(z, self._stats.transform(self._warmup_centers[best_idx]))
            if dist_sq > 2.25 and len(self._warmup_centers) < self.n_clusters:
                self._warmup_centers.append(vec)
                return f"ast_{len(self._warmup_centers) - 1}", None
            return f"ast_{best_idx}", None

        should_recluster = n == self.min_samples or self._admits_since_recluster >= self.recluster_every
        if should_recluster:
            remap = self._recluster()
            self._admits_since_recluster = 0
            return remap[key], remap

        return self.assign(vec), None

    def _recluster(self) -> dict[Hashable, str]:
        points = [self._stats.transform(vec) for _, vec in self._samples]
        unique_keys = {tuple(round(v, 5) for v in p) for p in points}
        k = max(1, min(self.n_clusters, len(unique_keys)))

        # Warm-start from prior centroids (or warmup seeds on the first full fit)
        # so cell IDs stay continuous across re-clusters.
        if self._centroids:
            centers = [list(c) for c in self._centroids[:k]]
        elif self._warmup_centers:
            centers = [self._stats.transform(v) for v in self._warmup_centers[:k]]
        else:
            centers = [list(points[0])]

        # Pad remaining centers via deterministic farthest-point (K-Means++ style) seeding.
        while len(centers) < k:
            best_p = max(points, key=lambda p: min(_sq_dist(p, c) for c in centers))
            centers.append(list(best_p))

        assignments = [0] * len(points)
        dim = N_AST_FEATURES
        for _ in range(20):
            changed = False
            for idx, p in enumerate(points):
                nearest = min(range(k), key=lambda ci: _sq_dist(p, centers[ci]))
                if assignments[idx] != nearest:
                    assignments[idx] = nearest
                    changed = True

            sums = [[0.0] * dim for _ in range(k)]
            counts = [0] * k
            for p, ci in zip(points, assignments):
                counts[ci] += 1
                s = sums[ci]
                for d in range(dim):
                    s[d] += p[d]

            for ci in range(k):
                if counts[ci] > 0:
                    inv = 1.0 / counts[ci]
                    centers[ci] = [v * inv for v in sums[ci]]
            if not changed:
                break

        self._centroids = centers
        return {key: f"ast_{ci}" for (key, _), ci in zip(self._samples, assignments)}


def error_signature(message: str, *, max_words: int = 8) -> str:
    """Collapse variable numbers/paths/framing into a compact domain-agnostic error key.

    Example: ``"ValueError: Job 14 op 3 violates precedence"`` and
    ``"ValueError: Job 9 op 1 violates precedence"`` both map to
    ``"valueerror job op violates precedence"``.
    """
    if not message:
        return ""
    cleaned = _ERROR_FRAME_RE.sub("", str(message).strip())
    cleaned = _HEX_RE.sub(" ", cleaned.lower())
    cleaned = _PATH_RE.sub(" ", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    words = [w for w in cleaned.split() if len(w) > 1 or w in ("x", "y", "k", "n")]
    if not words:
        words = cleaned.split()
    return " ".join(words[: max(1, int(max_words))])


def format_trajectory_digest(digest: Mapping[str, Any]) -> str:
    """Render a compact, LLM-ready summary of ``SpecEvolve.trajectory_digest()``."""
    gen = digest.get("generation", 0)
    total = digest.get("total_evaluated", 0)
    valid = digest.get("valid_count", 0)
    exits = digest.get("early_exits", 0)
    invalids = digest.get("invalid_count", 0)
    best = digest.get("best_score")
    best_txt = f"{best:.4g}" if isinstance(best, (int, float)) else "N/A"
    stag = digest.get("stagnant_generations", 0)
    vel = digest.get("improvement_velocity", 0.0)
    acc_pct = 100.0 * float(digest.get("accept_rate", 0.0))

    lines = [
        (
            f"Progress: gen={gen} | evaluated={total} (valid={valid}, early_exits={exits}, "
            f"invalid={invalids}, valid_rate={acc_pct:.0f}%) | best={best_txt} | "
            f"stagnant_gens={stag} | velocity={vel}"
        )
    ]

    leaders = digest.get("leaders") or []
    if leaders:
        top_bits = []
        for row in leaders[:4]:
            sc = row.get("score")
            sc_s = f"{sc:.4g}" if isinstance(sc, (int, float)) else "N/A"
            top_bits.append(
                f"{row.get('candidate_id')}[{row.get('niche')}, g={row.get('generation')}]={sc_s}"
            )
        lines.append("Leaders: " + " | ".join(top_bits))

    improving = digest.get("improving_niches") or []
    if improving:
        imp_bits = [
            f"{r['niche']} (best={r['best_score']:.4g}, g={r['elite_generation']}, tries={r['attempts']})"
            for r in improving[:4]
        ]
        lines.append("Improving niches (recent gains): " + "; ".join(imp_bits))

    saturated = digest.get("saturated_niches") or []
    if saturated:
        sat_bits = [
            f"{r['niche']} (best={r['best_score']:.4g}, tries={r['attempts']}, stale={r['stale_generations']}g)"
            for r in saturated[:4]
        ]
        lines.append("Saturated niches (busy, no recent gain — avoid minor tweaks): " + "; ".join(sat_bits))

    under = digest.get("under_explored_niches") or []
    if under:
        und_bits = [f"{r['niche']} (best={r['best_score']:.4g}, tries={r['attempts']})" for r in under[:4]]
        lines.append("Under-explored niches (high potential): " + "; ".join(und_bits))

    rec_errs = digest.get("recurring_errors") or []
    if rec_errs:
        err_bits = [f"({r['count']}x) {r['sample']}" for r in rec_errs[:4]]
        lines.append("Recurring failure modes: " + " | ".join(err_bits))

    return "\n".join(lines)
