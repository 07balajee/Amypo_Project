"""Decision engine (CLAUDE.md §7): pick cache | local_model | cloud_api | offline_fallback.

Pure function of (complexity, snapshot, cache hit, config): no I/O, so it is cheap (< 20 ms p95)
and table-testable. cloud_api is considered when the caller passes a RemoteContext (pricing,
breaker state, prompt size); its cost is the metered price x scarcity, where
scarcity = 1 + k * (1 - quota_remaining / daily_limit). RAM / CPU / bandwidth feasibility uses the
hysteresis flags the sampler put in the snapshot when present (raw comparison otherwise), and says so
when a flag is holding a state the raw reading disagrees with. The retrieval-backed fallback quality
lands later in M5 without changing this interface.

    required  = REQUIRED[complexity]
    cache hit with quality >= required            -> cache
    candidates = feasible tiers + offline_fallback (always)
    ok   = [c for c in candidates if c.quality >= required] or [highest-quality candidate]
    best = argmin  W_COST*cost + W_LAT*latency_s + W_Q*max(0, required - quality)

The reasoning string is built from the same numbers that decided, so it can be audited.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from app.core.cache.exact import CacheHit
from app.core.config import RouterConfig
from app.core.inference.remote import RemotePricing
from app.core.monitor.snapshot import Snapshot
from app.router.complexity import ComplexityResult

TIER_PATH = {"local": "local_model", "remote": "cloud_api"}
# Offline fallback answers instantly and, until M5 adds FAQ/past-answer retrieval, can only say
# "try again later", so it contributes no quality.
OFFLINE_LATENCY_S = 0.05
OFFLINE_QUALITY = 0


@dataclass(frozen=True)
class Candidate:
    path: str
    quality: int
    cost: float
    latency_s: float
    score: float = 0.0
    price: float = 0.0  # metered INR estimate (cloud_api); `cost` adds the scarcity factor

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    path: str
    required: int
    candidates: tuple[Candidate, ...]
    infeasible: dict[str, str]      # path -> why, with the numbers
    cache_hit: CacheHit | None      # the hit that was used (path == "cache"), else None
    reasoning: str

    @property
    def chosen(self) -> Candidate | None:
        return next((c for c in self.candidates if c.path == self.path), None)


@dataclass(frozen=True)
class RemoteContext:
    """What the decision needs to consider cloud_api, read by the caller at decision time."""
    pricing: RemotePricing
    breaker_state: str        # "closed" | "half_open" | "open (...)" (CircuitBreaker.describe())
    prompt_tokens: int        # estimated input tokens of this request

    @property
    def breaker_open(self) -> bool:
        return self.breaker_state.startswith("open")


def _check(snap: Snapshot, cfg: RouterConfig, field: str, raw_ok: bool, text: str, threshold: float,
           floor: bool, unit: str) -> tuple[bool, str]:
    """Apply the snapshot's hysteresis flag for `field`; explain when it overrides the raw reading."""
    flag = snap.feasible.get(field) if snap.feasible else None
    if flag is None or flag == raw_ok:
        return raw_ok, text
    m = cfg.hysteresis.margin_pct / 100
    n = cfg.hysteresis.samples
    if flag:  # still feasible although the raw reading is past the threshold
        edge = threshold * (1 - m) if floor else threshold * (1 + m)
        when = f"{'below' if floor else 'at/above'} {edge:g}{unit}"
        return True, f"{text}, held feasible by hysteresis (flips after {n} samples {when})"
    edge = threshold * (1 + m) if floor else threshold * (1 - m)
    when = f"{'at/above' if floor else 'below'} {edge:g}{unit}"
    return False, f"{text}, held infeasible by hysteresis (recovers after {n} samples {when})"


def local_feasibility(snap: Snapshot, cfg: RouterConfig) -> tuple[bool, str]:
    th = cfg.thresholds
    ram_raw = snap.ram_available_mb >= th.local_min_ram_mb
    cpu_raw = snap.cpu_load_pct < th.local_max_cpu_pct
    queue_ok = snap.local_queue < th.local_max_queue
    checks = [
        _check(snap, cfg, "ram_available_mb", ram_raw,
               f"RAM {snap.ram_available_mb:.0f} MB {'>=' if ram_raw else '<'} "
               f"{th.local_min_ram_mb} MB floor", th.local_min_ram_mb, True, " MB"),
        _check(snap, cfg, "cpu_load_pct", cpu_raw,
               f"CPU {snap.cpu_load_pct:.0f}% {'<' if cpu_raw else '>='} "
               f"{th.local_max_cpu_pct}% ceiling", th.local_max_cpu_pct, False, "%"),
        (queue_ok, f"queue {snap.local_queue} {'<' if queue_ok else '>='} {th.local_max_queue} max"),
    ]
    failed = [text for ok, text in checks if not ok]
    if failed:
        return False, "; ".join(failed)
    return True, ", ".join(text for _, text in checks)


def remote_feasibility(snap: Snapshot, cfg: RouterConfig, remote: RemoteContext,
                       complexity: str) -> tuple[bool, str]:
    th = cfg.thresholds
    limit = remote.pricing.daily_limit
    quota = snap.api_quota_remaining
    bw_raw = snap.bandwidth_kbps >= th.remote_min_bw_kbps
    bw_ok, bw = _check(snap, cfg, "bandwidth_kbps", bw_raw,
                       f"bandwidth {snap.bandwidth_kbps:.0f} kbps {'>=' if bw_raw else '<'} "
                       f"{th.remote_min_bw_kbps} kbps floor", th.remote_min_bw_kbps, True, " kbps")
    failed = [] if bw_ok else [bw]
    if quota <= 0:
        failed.append(f"quota exhausted (0 of {limit:.0f} {remote.pricing.quota_unit} left)")
    elif complexity != "high" and limit > 0 and quota / limit * 100 < cfg.quota_reserve_pct:
        failed.append(f"quota {quota:.0f}/{limit:.0f} ({quota / limit:.0%}) < "
                      f"{cfg.quota_reserve_pct:.0f}% reserve kept for high complexity")
    if remote.breaker_open:
        failed.append(f"breaker {remote.breaker_state}")
    if snap.remote_queue >= th.remote_max_queue:
        failed.append(f"queue {snap.remote_queue} >= {th.remote_max_queue} max")
    if failed:
        return False, "; ".join(failed)
    return True, f"{bw}, quota {quota:.0f}/{limit:.0f}, breaker {remote.breaker_state}"


def scarcity(snap: Snapshot, cfg: RouterConfig, daily_limit: float) -> float:
    if daily_limit <= 0:
        return 1.0 + cfg.scarcity_k
    left = min(max(snap.api_quota_remaining / daily_limit, 0.0), 1.0)
    return 1.0 + cfg.scarcity_k * (1.0 - left)


def remote_latency_s(snap: Snapshot, remote: RemoteContext, out_tokens: int) -> float:
    """Simulated network round trip + generation, behind whatever is already queued remotely."""
    per_request = out_tokens / max(snap.remote_tps, 0.1)
    return remote.pricing.rtt_s(snap.bandwidth_kbps) + (snap.remote_queue + 1) * per_request


def local_latency_s(snap: Snapshot, cfg: RouterConfig, out_tokens: int) -> float:
    """Queue wait (requests ahead, served `concurrency` at a time) + our own generation."""
    per_request = out_tokens / max(snap.local_tps, 0.1)
    return snap.local_queue * per_request / cfg.concurrency.local + per_request


def _score(c: Candidate, required: int, cfg: RouterConfig) -> float:
    w = cfg.weights
    return w.cost * c.cost + w.latency * c.latency_s + w.quality * max(0, required - c.quality)


def decide(
    comp: ComplexityResult,
    snap: Snapshot,
    cfg: RouterConfig,
    hit: CacheHit | None,
    max_tokens: int,
    exclude: frozenset[str] = frozenset(),
    remote: RemoteContext | None = None,
    fallback_quality: int = OFFLINE_QUALITY,
) -> Decision:
    required = getattr(cfg.required, comp.label)
    head = f"complexity {comp.label} (p={comp.prob:.2f}) needs quality >= {required}."

    if hit is not None and hit.entry.quality >= required:
        source = TIER_PATH.get(hit.entry.tier, hit.entry.tier)
        reason = (f"{head} {hit.level} cache hit (stored from {source}, quality {hit.entry.quality} "
                  f">= {required}) -> cache.")
        cand = Candidate("cache", hit.entry.quality, 0.0, 0.0)
        return Decision("cache", required, (cand,), {}, hit, reason)

    notes = [head]
    if hit is not None:
        notes.append(f"cache: {hit.level} hit has quality {hit.entry.quality} < {required}, not used.")
    else:
        notes.append("cache: miss.")

    raw: list[Candidate] = []
    infeasible: dict[str, str] = {}
    if "local_model" in exclude:
        infeasible["local_model"] = "excluded after failure"
    else:
        ok, why = local_feasibility(snap, cfg)
        if ok:
            lat = local_latency_s(snap, cfg, max_tokens)
            raw.append(Candidate("local_model", getattr(cfg.quality.local, comp.label), 0.0, lat))
            notes.append(f"local_model: feasible ({why}); quality {raw[-1].quality}, "
                         f"est. {lat:.1f} s at {snap.local_tps:.1f} tok/s.")
        else:
            infeasible["local_model"] = why
            notes.append(f"local_model: infeasible ({why}).")
    if "cloud_api" in exclude:
        infeasible["cloud_api"] = "excluded after failure"
    elif remote is None:
        infeasible["cloud_api"] = "remote tier not configured"
    else:
        ok, why = remote_feasibility(snap, cfg, remote, comp.label)
        if ok:
            price = remote.pricing.price(remote.prompt_tokens, max_tokens)
            factor = scarcity(snap, cfg, remote.pricing.daily_limit)
            lat = remote_latency_s(snap, remote, max_tokens)
            raw.append(Candidate("cloud_api", getattr(cfg.quality.remote, comp.label),
                                 round(price * factor, 4), lat, price=price))
            notes.append(f"cloud_api: feasible ({why}); quality {raw[-1].quality}, est. {lat:.1f} s, "
                         f"cost {price:.2f} {remote.pricing.currency} x scarcity {factor:.2f} "
                         f"= {raw[-1].cost:.2f}.")
        else:
            infeasible["cloud_api"] = why
            notes.append(f"cloud_api: infeasible ({why}).")
    raw.append(Candidate("offline_fallback", fallback_quality, 0.0, OFFLINE_LATENCY_S))

    cands = tuple(Candidate(c.path, c.quality, c.cost, c.latency_s,
                            round(_score(c, required, cfg), 3), c.price) for c in raw)
    ok = [c for c in cands if c.quality >= required]
    if not ok:
        top = max(c.quality for c in cands)
        ok = [c for c in cands if c.quality == top]
        notes.append(f"no candidate reaches quality {required}; best available is {top}.")
    best = min(ok, key=lambda c: c.score)

    w = cfg.weights
    notes.append(
        f"-> {best.path}: score {best.score} = cost {best.cost:.2f} + {w.latency}x{best.latency_s:.1f} s"
        f" + {w.quality}x{max(0, required - best.quality)} quality gap"
        + (f" (vs {', '.join(f'{c.path} {c.score}' for c in cands if c is not best)})."
           if len(cands) > 1 else ".")
    )
    return Decision(best.path, required, cands, infeasible, None, " ".join(notes))
