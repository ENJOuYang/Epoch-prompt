"""Prompt epoch coordination for append-only dynamic prompt fragments.

The coordinator is deliberately independent from AstrBot.  The host plugin only
needs to provide fragment builders and call :meth:`append_to_user_context` at the
LLM boundary.  Stable system prompts are never rewritten by this module.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from html import escape
from typing import Any, Awaitable, Optional

logger = logging.getLogger(__name__)

Builder = Callable[..., Any]
TokenEstimator = Callable[[str], int]


@dataclass(frozen=True)
class FragmentDefinition:
    fragment_id: str
    builder: Builder
    estimate_tokens: TokenEstimator
    interval: float = 60.0
    priority: int = 100
    max_chars: int = 12000
    max_tokens: int = 2400


@dataclass
class FragmentState:
    fragment_id: str
    version: int = 0
    source_version: str = "0"
    text: str = ""
    estimated_tokens: int = 0
    last_rebuilt_at: float | None = None
    last_rebuilt_epoch: int = 0
    dirty: bool = True
    dirty_reason: str = "initial"

    def copy(self) -> "FragmentState":
        return FragmentState(**self.__dict__)


@dataclass
class SessionState:
    current_epoch: int = 0
    pending_epoch: int | None = None
    fragments: dict[str, FragmentState] = field(default_factory=dict)
    appendix_tokens: int = 0
    last_commit_at: float | None = None
    last_compaction_at: float | None = None
    summary: str = ""
    dirty_since: float | None = None
    request_count: int = 0


@dataclass(frozen=True)
class PromptSnapshot:
    session_key: str
    epoch: int
    fragments: tuple[FragmentState, ...]
    appendix_tokens: int
    created_at: float
    compacted_summary: str = ""

    @property
    def fragment_ids(self) -> tuple[str, ...]:
        return tuple(fragment.fragment_id for fragment in self.fragments if fragment.text)

    def fragment_map(self) -> dict[str, FragmentState]:
        return {fragment.fragment_id: fragment for fragment in self.fragments}


@dataclass(frozen=True)
class CostEstimate:
    total_input_tokens: int
    cached_tokens: int
    uncached_tokens: int
    appendix_tokens: int
    price_ratio: float
    current_cost_units: float
    rebuild_cost_units: float
    saving_per_turn_units: float
    expected_turns: int
    break_even_turns: float
    should_rebuild: bool
    reason: str


@dataclass(frozen=True)
class RebuildDecision:
    should_rebuild: bool
    reason: str
    dirty_fragments: tuple[str, ...]
    cost: CostEstimate


@dataclass(frozen=True)
class BuildOutcome:
    session_key: str
    epoch: int
    snapshot: PromptSnapshot
    rebuilt_fragments: tuple[str, ...]
    failed_fragments: tuple[str, ...]
    cost: CostEstimate


@dataclass(frozen=True)
class CoordinatorEvent:
    timestamp: float
    event: str
    session_key: str
    epoch: int
    detail: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "event": self.event,
            "session_key": self.session_key,
            "epoch": self.epoch,
            "detail": dict(self.detail),
        }


class RequestLease(AbstractContextManager[PromptSnapshot]):
    """Pin one snapshot for the complete request/tool-call lifecycle."""

    def __init__(self, coordinator: "PromptEpochCoordinator", session_key: str, snapshot: PromptSnapshot):
        self.coordinator = coordinator
        self.session_key = session_key
        self.snapshot = snapshot
        self._closed = False

    @property
    def epoch(self) -> int:
        return self.snapshot.epoch

    def __enter__(self) -> PromptSnapshot:
        self.coordinator._lease_open(self.session_key, self.snapshot.epoch)
        return self.snapshot

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._closed:
            self._closed = True
            self.coordinator._lease_close(self.session_key, self.snapshot.epoch)


class PromptEpochCoordinator:
    """Coordinate append-only prompt fragments with atomic epoch commits.

    A coordinator can serve many sessions.  Fragment definitions are shared, while
    text, versions, dirty state, and compaction summaries are isolated per session.
    """

    MAX_FRAGMENTS = 10

    def __init__(
        self,
        *,
        max_fragments: int = MAX_FRAGMENTS,
        aggregation_window: float = 60.0,
        default_price_ratio: float = 50.0,
        event_capacity: int = 500,
    ) -> None:
        self.max_fragments = max(1, min(int(max_fragments), self.MAX_FRAGMENTS))
        self.aggregation_window = max(0.0, float(aggregation_window))
        self.default_price_ratio = max(1.0, float(default_price_ratio))
        self._definitions: dict[str, FragmentDefinition] = {}
        self._sessions: dict[str, SessionState] = {}
        self._leases: dict[str, int] = {}
        self._lock = threading.RLock()
        self._events: deque[CoordinatorEvent] = deque(maxlen=max(10, event_capacity))

    # ---------- registration and state ----------
    def register(
        self,
        fragment_id: str,
        builder: Builder,
        estimate_tokens: TokenEstimator | None = None,
        interval: float = 60.0,
        priority: int = 100,
        *,
        max_chars: int = 12000,
        max_tokens: int = 2400,
    ) -> None:
        fragment_id = str(fragment_id).strip()
        if not fragment_id or len(fragment_id) > 80:
            raise ValueError("fragment_id must be a non-empty short string")
        with self._lock:
            if fragment_id not in self._definitions and len(self._definitions) >= self.max_fragments:
                raise ValueError(f"at most {self.max_fragments} fragments are supported")
            self._definitions[fragment_id] = FragmentDefinition(
                fragment_id=fragment_id,
                builder=builder,
                estimate_tokens=estimate_tokens or default_token_estimator,
                interval=max(0.0, float(interval)),
                priority=int(priority),
                max_chars=max(100, int(max_chars)),
                max_tokens=max(1, int(max_tokens)),
            )
            for session_key, session in self._sessions.items():
                session.fragments.setdefault(fragment_id, FragmentState(fragment_id=fragment_id))
                session.fragments[fragment_id].dirty = True
                session.fragments[fragment_id].dirty_reason = "registered"
                session.dirty_since = session.dirty_since or time.time()
            self._record("registered", "*", 0, {"fragment_id": fragment_id})

    def mark_dirty(self, fragment_id: str, reason: str = "changed", session_key: str | None = None) -> None:
        with self._lock:
            if fragment_id not in self._definitions:
                raise KeyError(f"unknown fragment: {fragment_id}")
            sessions = [self._session(session_key)] if session_key is not None else list(self._sessions.values())
            if not sessions and session_key is not None:
                sessions = [self._session(session_key)]
            for session in sessions:
                state = session.fragments.setdefault(fragment_id, FragmentState(fragment_id=fragment_id))
                state.dirty = True
                state.dirty_reason = str(reason)[:240]
                state.source_version = str(_next_source_version(state.source_version))
                session.dirty_since = session.dirty_since or time.time()
            self._record("marked_dirty", session_key or "*", self._session(session_key).current_epoch if session_key else 0, {"fragment_id": fragment_id, "reason": reason})

    def current_snapshot(self, session_key: str) -> PromptSnapshot:
        with self._lock:
            session = self._session(session_key)
            ordered = self._ordered_states(session)
            return PromptSnapshot(
                session_key=session_key,
                epoch=session.current_epoch,
                fragments=tuple(state.copy() for state in ordered),
                appendix_tokens=session.appendix_tokens,
                created_at=time.time(),
                compacted_summary=session.summary,
            )

    def acquire_request(self, session_key: str) -> RequestLease:
        snapshot = self.current_snapshot(session_key)
        return RequestLease(self, session_key, snapshot)

    # ---------- rebuild and cost ----------
    def estimate_cost(
        self,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        appendix_tokens: int,
        price_ratio: float | None = None,
        rebuild_cost_tokens: int | None = None,
        expected_turns: int = 1,
    ) -> CostEstimate:
        ratio = max(1.0, float(price_ratio or self.default_price_ratio))
        total = max(0, int(prompt_tokens))
        cached = min(total, max(0, int(cached_tokens)))
        uncached = total - cached
        appendix = max(0, int(appendix_tokens))
        current = uncached + cached / ratio
        rebuild_tokens = max(appendix, int(rebuild_cost_tokens if rebuild_cost_tokens is not None else appendix))
        # The appendix is the prefix that becomes reusable on future requests.
        saving = appendix * (1.0 - 1.0 / ratio)
        break_even = float("inf") if saving <= 0 else rebuild_tokens / saving
        turns = max(1, int(expected_turns))
        rebuild_cost = rebuild_tokens
        should = saving > 0 and rebuild_cost < saving * turns
        if saving <= 0:
            reason = "no_cacheable_appendix"
        elif should:
            reason = "expected_savings_cover_rebuild"
        else:
            reason = "below_break_even"
        return CostEstimate(total, cached, uncached, appendix, ratio, current, rebuild_cost, saving, turns, break_even, should, reason)

    def maybe_rebuild(
        self,
        session_key: str,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        price_ratio: float | None = None,
        expected_turns: int = 3,
        now: float | None = None,
    ) -> RebuildDecision:
        now = time.time() if now is None else float(now)
        with self._lock:
            session = self._session(session_key)
            dirty = [state for state in self._ordered_states(session) if state.dirty]
            if not dirty:
                cost = self.estimate_cost(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, appendix_tokens=0, price_ratio=price_ratio, expected_turns=expected_turns)
                decision = RebuildDecision(False, "clean", (), cost)
            else:
                if session.dirty_since is not None and now - session.dirty_since < self.aggregation_window:
                    appendix = sum(state.estimated_tokens for state in dirty)
                    cost = self.estimate_cost(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, appendix_tokens=appendix, price_ratio=price_ratio, expected_turns=expected_turns)
                    decision = RebuildDecision(False, "aggregation_window", tuple(state.fragment_id for state in dirty), cost)
                else:
                    appendix = sum(max(1, state.estimated_tokens) for state in dirty)
                    cost = self.estimate_cost(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, appendix_tokens=appendix, price_ratio=price_ratio, expected_turns=expected_turns)
                    decision = RebuildDecision(cost.should_rebuild, cost.reason, tuple(state.fragment_id for state in dirty), cost)
            self._record("rebuild_decision", session_key, session.current_epoch, {"should_rebuild": decision.should_rebuild, "reason": decision.reason, "dirty_fragments": list(decision.dirty_fragments), "break_even_turns": decision.cost.break_even_turns})
            return decision

    async def rebuild(
        self,
        session_key: str,
        *,
        prompt_tokens: int,
        cached_tokens: int,
        price_ratio: float | None = None,
        expected_turns: int = 3,
        force: bool = False,
    ) -> BuildOutcome | None:
        decision = self.maybe_rebuild(session_key, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, price_ratio=price_ratio, expected_turns=expected_turns)
        if not decision.should_rebuild and not force:
            return None
        with self._lock:
            session = self._session(session_key)
            base_epoch = session.current_epoch
            target_epoch = base_epoch + 1
            session.pending_epoch = target_epoch
            states = {key: value.copy() for key, value in session.fragments.items()}
            definitions = {key: self._definitions[key] for key in states if key in self._definitions}
            dirty_ids = [key for key, state in states.items() if state.dirty]
        rebuilt: list[str] = []
        failed: list[str] = []
        for fragment_id in sorted(dirty_ids, key=lambda key: definitions[key].priority):
            definition = definitions[fragment_id]
            old = states[fragment_id]
            try:
                value = definition.builder(session_key=session_key, previous=old.text, previous_version=old.source_version)
                if inspect.isawaitable(value):
                    value = await value
                text = "" if value is None else str(value)
                text = text[: definition.max_chars]
                estimate = max(0, min(definition.max_tokens, int(definition.estimate_tokens(text))))
                states[fragment_id] = FragmentState(fragment_id, old.version + 1, old.source_version, text, estimate, time.time(), target_epoch, False, "rebuilt")
                rebuilt.append(fragment_id)
            except Exception as exc:  # a failed fragment must never block the main reply
                failed.append(fragment_id)
                logger.exception("epoch fragment build failed: %s", fragment_id)
                states[fragment_id] = old
                # Keep it dirty so a transient builder failure can be retried on
                # a later request while the previous text remains active.
                states[fragment_id].dirty = True
                states[fragment_id].dirty_reason = f"build_failed:{type(exc).__name__}"
        cost = self.estimate_cost(prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, appendix_tokens=sum(s.estimated_tokens for s in states.values()), price_ratio=price_ratio, rebuild_cost_tokens=sum(s.estimated_tokens for s in states.values()), expected_turns=expected_turns)
        with self._lock:
            live = self._session(session_key)
            stale = [fragment_id for fragment_id, state in states.items() if live.fragments.get(fragment_id, state).source_version != state.source_version]
            if stale:
                live.pending_epoch = None
                live.dirty_since = live.dirty_since or time.time()
                self._record("rebuild_discarded_stale", session_key, live.current_epoch, {"fragments": stale})
                return None
        snapshot = self.commit(target_epoch, states, session_key=session_key, cost=cost)
        return BuildOutcome(session_key, target_epoch, snapshot, tuple(rebuilt), tuple(failed), cost)

    def commit(
        self,
        epoch: int,
        fragments: Mapping[str, FragmentState] | Iterable[FragmentState],
        *,
        session_key: str | None = None,
        cost: CostEstimate | None = None,
    ) -> PromptSnapshot:
        """Atomically commit all fragment versions for one session and epoch."""
        if session_key is None:
            raise ValueError("session_key is required for an atomic commit")
        with self._lock:
            session = self._session(session_key)
            if epoch != session.current_epoch + 1:
                raise ValueError(f"epoch {epoch} does not follow current epoch {session.current_epoch}")
            candidate = dict(fragments) if isinstance(fragments, Mapping) else {item.fragment_id: item for item in fragments}
            if set(candidate) != set(self._definitions):
                # Missing fragments inherit their previous state, preserving a full epoch.
                candidate = {fragment_id: candidate.get(fragment_id, session.fragments.get(fragment_id, FragmentState(fragment_id=fragment_id))) for fragment_id in self._definitions}
            session.fragments = {key: value.copy() for key, value in candidate.items()}
            session.current_epoch = epoch
            session.pending_epoch = None
            session.last_commit_at = time.time()
            session.dirty_since = None
            session.appendix_tokens = sum(max(0, value.estimated_tokens) for value in session.fragments.values())
            self._record("committed", session_key, epoch, {"fragments": list(self._ordered_states(session)[0:] and [s.fragment_id for s in self._ordered_states(session)]), "appendix_tokens": session.appendix_tokens, "cost_reason": cost.reason if cost else None})
            return self.current_snapshot(session_key)

    # ---------- history compaction barrier ----------
    def commit_compaction(
        self,
        session_key: str,
        *,
        epoch: int,
        summary: str,
        fragments: Mapping[str, FragmentState] | Iterable[FragmentState],
    ) -> PromptSnapshot:
        with self._lock:
            session = self._session(session_key)
            if epoch != session.current_epoch + 1:
                raise ValueError("compaction epoch is stale")
            snapshot = self.commit(epoch, fragments, session_key=session)
            session.summary = str(summary)
            session.last_compaction_at = time.time()
            self._record("compaction_committed", session_key, epoch, {"summary_chars": len(session.summary)})
            return self.current_snapshot(session_key)

    def begin_compaction(self, session_key: str) -> tuple[int, PromptSnapshot]:
        with self._lock:
            session = self._session(session_key)
            epoch = session.current_epoch + 1
            session.pending_epoch = epoch
            return epoch, self.current_snapshot(session_key)

    # ---------- append-only wire formatting ----------
    @staticmethod
    def render_appendix(snapshot: PromptSnapshot) -> str:
        fragments = [fragment for fragment in snapshot.fragments if fragment.text]
        if not fragments:
            return ""
        ids = ",".join(fragment.fragment_id for fragment in fragments)
        body = "\n".join(f"[{fragment.fragment_id}]\n{fragment.text}" for fragment in fragments)
        return f'<prompt_appendix epoch="{snapshot.epoch}" fragments="{escape(ids)}">\n{body}\n</prompt_appendix>'

    @classmethod
    def append_to_user_context(cls, user_text: str, snapshot: PromptSnapshot) -> str:
        appendix = cls.render_appendix(snapshot)
        return f"{appendix}\n{user_text}" if appendix else user_text

    @staticmethod
    def inject_messages(messages: Sequence[Mapping[str, Any]], snapshot: PromptSnapshot) -> list[dict[str, Any]]:
        """Copy-on-write injection that leaves system messages untouched."""
        appendix = PromptEpochCoordinator.render_appendix(snapshot)
        copied = [dict(message) for message in messages]
        if not appendix:
            return copied
        for message in reversed(copied):
            if str(message.get("role", "")).lower() == "user":
                content = message.get("content", "")
                if isinstance(content, str):
                    message["content"] = f"{appendix}\n{content}"
                elif isinstance(content, list):
                    message["content"] = [{"type": "text", "text": appendix}] + list(content)
                else:
                    message["content"] = f"{appendix}\n{content}"
                return copied
        copied.append({"role": "user", "content": appendix})
        return copied

    # ---------- observability ----------
    def events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            return [event.as_dict() for event in list(self._events)[-max(1, int(limit)):]]

    def session_status(self, session_key: str) -> dict[str, Any]:
        with self._lock:
            session = self._session(session_key)
            return {
                "session_key": session_key,
                "current_epoch": session.current_epoch,
                "pending_epoch": session.pending_epoch,
                "appendix_tokens": session.appendix_tokens,
                "last_commit_at": session.last_commit_at,
                "last_compaction_at": session.last_compaction_at,
                "dirty_fragments": [s.fragment_id for s in self._ordered_states(session) if s.dirty],
                "fragments": [self._state_dict(s) for s in self._ordered_states(session)],
            }

    def dashboard_payload(self, session_key: str | None = None) -> dict[str, Any]:
        with self._lock:
            sessions = [session_key] if session_key is not None else list(self._sessions)
            return {
                "max_fragments": self.max_fragments,
                "aggregation_window": self.aggregation_window,
                "price_ratio": self.default_price_ratio,
                "registered_fragments": list(self._definitions),
                "sessions": [self.session_status(key) for key in sessions],
                "events": self.events(80),
            }

    # ---------- internals ----------
    def _session(self, session_key: str | None) -> SessionState:
        if session_key is None:
            raise ValueError("session_key is required")
        key = str(session_key)
        session = self._sessions.get(key)
        if session is None:
            session = SessionState(fragments={key: FragmentState(fragment_id=key) for key in ()})
            session.fragments = {fragment_id: FragmentState(fragment_id=fragment_id) for fragment_id in self._definitions}
            self._sessions[key] = session
        else:
            for fragment_id in self._definitions:
                session.fragments.setdefault(fragment_id, FragmentState(fragment_id=fragment_id))
        return session

    def _ordered_states(self, session: SessionState) -> list[FragmentState]:
        return sorted(session.fragments.values(), key=lambda state: (self._definitions.get(state.fragment_id, FragmentDefinition(state.fragment_id, lambda: "", default_token_estimator)).priority, state.fragment_id))

    def _lease_open(self, session_key: str, epoch: int) -> None:
        with self._lock:
            current = self._leases.get(session_key)
            if current is not None and current != epoch:
                raise RuntimeError(f"request already pinned to epoch {current}")
            self._leases[session_key] = epoch
            self._session(session_key).request_count += 1

    def _lease_close(self, session_key: str, epoch: int) -> None:
        with self._lock:
            if self._leases.get(session_key) == epoch:
                self._leases.pop(session_key, None)

    def _record(self, event: str, session_key: str, epoch: int, detail: Mapping[str, Any]) -> None:
        self._events.append(CoordinatorEvent(time.time(), event, session_key, epoch, dict(detail)))

    @staticmethod
    def _state_dict(state: FragmentState) -> dict[str, Any]:
        return {
            "fragment_id": state.fragment_id,
            "version": state.version,
            "source_version": state.source_version,
            "text": state.text,
            "estimated_tokens": state.estimated_tokens,
            "last_rebuilt_at": state.last_rebuilt_at,
            "last_rebuilt_epoch": state.last_rebuilt_epoch,
            "dirty": state.dirty,
            "dirty_reason": state.dirty_reason,
        }


def _next_source_version(value: str) -> int:
    try:
        return int(value) + 1
    except (TypeError, ValueError):
        return 1


def default_token_estimator(text: str) -> int:
    """Conservative, dependency-free approximation for mixed Chinese/Latin text."""
    if not text:
        return 0
    chinese = sum("\u4e00" <= char <= "\u9fff" for char in text)
    ascii_words = len(text.encode("utf-8")) - chinese * 3
    return max(1, chinese + int(max(0, ascii_words) / 4))


__all__ = [
    "BuildOutcome", "CostEstimate", "FragmentDefinition", "FragmentState", "PromptEpochCoordinator",
    "PromptSnapshot", "RebuildDecision", "RequestLease", "default_token_estimator",
]
