"""AstrBot adapter for the Prompt Epoch append-only coordinator."""
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
from pathlib import Path
from typing import Any

try:
    from .coordinator import PromptEpochCoordinator, PromptSnapshot, default_token_estimator
    from .dashboard import EpochDashboard
except ImportError:
    from coordinator import PromptEpochCoordinator, PromptSnapshot, default_token_estimator
    from dashboard import EpochDashboard

logger = logging.getLogger(__name__)

try:  # AstrBot is optional so the core can be used and packaged offline.
    from astrbot.api import logger as astrbot_logger
    from astrbot.api.event import AstrMessageEvent, filter
    from astrbot.api.star import Context, Star, StarTools, register
except Exception:  # pragma: no cover - exercised in offline packaging environments
    astrbot_logger = logger

    class _Filter:
        def __getattr__(self, _name: str):
            def decorator(*_args: Any, **_kwargs: Any):
                return lambda fn: fn
            return decorator

    filter = _Filter()  # type: ignore[assignment]

    class Star:  # type: ignore[no-redef]
        def __init__(self, context: Any = None):
            self.context = context

    class StarTools:  # type: ignore[no-redef]
        @staticmethod
        def get_data_dir(_name: str) -> str:
            return "."

    def register(*_args: Any, **_kwargs: Any):  # type: ignore[no-redef]
        return lambda cls: cls


PLUGIN_NAME = "astrbot_plugin_epoch_prompt"
PLUGIN_VERSION = "0.1.0"


def _hook(name: str, **kwargs: Any):
    method = getattr(filter, name, None)
    if not callable(method):
        return lambda fn: fn
    try:
        return method(**kwargs)
    except TypeError:
        return method()


@register(PLUGIN_NAME, "Epoch Prompt", "Append-only dynamic prompt fragments with cache-aware epochs", PLUGIN_VERSION)
class EpochPromptPlugin(Star):
    """Install the coordinator at AstrBot's LLM request boundary."""

    def __init__(self, context: Any) -> None:
        super().__init__(context)
        self.context = context
        self.data_dir = Path(self._data_dir())
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.data_dir / "epoch_prompt_state.json"
        settings = self._settings()
        self.coordinator = PromptEpochCoordinator(
            default_price_ratio=settings["price_ratio"],
            aggregation_window=settings["aggregation_window"],
            max_fragments=settings["max_fragments"],
        )
        self.dashboard = EpochDashboard(self.coordinator)
        self._values: dict[str, str] = {"core_memory": "", "history_summary": ""}
        self._request_snapshots: dict[str, PromptSnapshot] = {}
        self._load_state()
        self.coordinator.register("core_memory", self._build_core_memory, default_token_estimator, interval=90, priority=10, max_chars=12000, max_tokens=2400)
        self.coordinator.register("history_summary", self._build_history_summary, default_token_estimator, interval=120, priority=20, max_chars=16000, max_tokens=3000)

    async def initialize(self) -> None:
        try:
            await self.dashboard.register_with(self.context)
        except Exception:
            logger.exception("Prompt Epoch dashboard registration failed")

    async def terminate(self) -> None:
        self._save_state()

    # Public API for other plugins.
    def set_fragment(self, fragment_id: str, text: str, *, session_key: str | None = None, reason: str = "source_changed") -> None:
        if fragment_id not in self._values:
            raise KeyError(fragment_id)
        self._values[fragment_id] = str(text)
        self.coordinator.mark_dirty(fragment_id, reason, session_key=session_key)
        self._save_state()

    def mark_dirty(self, fragment_id: str, reason: str = "changed", session_key: str | None = None) -> None:
        self.coordinator.mark_dirty(fragment_id, reason, session_key=session_key)

    def set_price_ratio(self, ratio: float) -> float:
        """Set cache miss / hit price ratio at runtime; 50 means 1:50."""
        self.coordinator.default_price_ratio = max(1.0, float(ratio))
        return self.coordinator.default_price_ratio

    def snapshot(self, session_key: str) -> PromptSnapshot:
        return self.coordinator.current_snapshot(session_key)

    async def rebuild(self, session_key: str, *, prompt_tokens: int, cached_tokens: int, expected_turns: int = 3, price_ratio: float | None = None, force: bool = False):
        return await self.coordinator.rebuild(session_key, prompt_tokens=prompt_tokens, cached_tokens=cached_tokens, expected_turns=expected_turns, price_ratio=price_ratio, force=force)

    @_hook("on_llm_request", priority=250000)
    async def on_llm_request(self, event: Any, *_args: Any, **_kwargs: Any) -> None:
        """Inject one pinned epoch into the current user context.

        The adapter accepts the common AstrBot shapes (`event.req.contexts`,
        `event.request.messages`, or `event.contexts`) and performs a copy-on-write
        message projection.  It never edits a system message.
        """
        session_key = self._session_key(event)
        request_key = self._request_key(event, session_key)
        snapshot = self._request_snapshots.get(request_key)
        if snapshot is None:
            snapshot = self.coordinator.current_snapshot(session_key)
            self._request_snapshots[request_key] = snapshot
        self._inject_event(event, snapshot)
        self._trim_request_cache()

    @_hook("on_agent_done")
    async def on_agent_done(self, event: Any, *_args: Any, **_kwargs: Any) -> None:
        self._request_snapshots.pop(self._request_key(event, self._session_key(event)), None)

    @_hook("on_decorating_result")
    async def on_decorating_result(self, event: Any, *_args: Any, **_kwargs: Any) -> None:
        # Keep the hook intentionally empty: response decoration must not mutate
        # the stable system prompt or historical appendix messages.
        return None

    def dashboard_html(self, session_key: str | None = None) -> str:
        return self.dashboard.render(session_key)

    def _settings(self) -> dict[str, float | int]:
        raw = getattr(self, "config", None)
        if not isinstance(raw, dict):
            raw = getattr(self.context, "config", None)
        if not isinstance(raw, dict):
            raw = {}
        def number(key: str, default: float) -> float:
            value = raw.get(key, os.getenv(f"EPOCH_PROMPT_{key.upper()}" , default))
            try:
                return float(value)
            except (TypeError, ValueError):
                return default
        return {
            "price_ratio": max(1.0, number("price_ratio", 50.0)),
            "aggregation_window": max(0.0, number("aggregation_window", 60.0)),
            "max_fragments": max(1, min(10, int(number("max_fragments", 10)))),
        }

    # ---------- builders and persistence ----------
    def _build_core_memory(self, **_kwargs: Any) -> str:
        return self._values.get("core_memory", "")

    def _build_history_summary(self, **_kwargs: Any) -> str:
        return self._values.get("history_summary", "")

    def _data_dir(self) -> str:
        try:
            return str(StarTools.get_data_dir(PLUGIN_NAME))
        except Exception:
            return ".astrbot_epoch_prompt"

    def _load_state(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            values = data.get("values", {})
            if isinstance(values, dict):
                for key in self._values:
                    if key in values:
                        self._values[key] = str(values[key])
        except (FileNotFoundError, OSError, ValueError):
            return

    def _save_state(self) -> None:
        try:
            self.state_path.write_text(json.dumps({"values": self._values}, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError:
            logger.exception("unable to persist Prompt Epoch source values")

    # ---------- AstrBot request compatibility ----------
    @staticmethod
    def _session_key(event: Any) -> str:
        for name in ("unified_msg_origin", "session_id", "conversation_id", "conversation_uid"):
            value = getattr(event, name, None)
            if value:
                return str(value)
        for container_name in ("req", "request", "llm_request"):
            container = getattr(event, container_name, None)
            if container is not None:
                for name in ("session_id", "conversation_id", "conversation_uid"):
                    value = getattr(container, name, None)
                    if value:
                        return str(value)
        return "default"

    @staticmethod
    def _request_key(event: Any, session_key: str) -> str:
        for name in ("request_id", "event_id", "message_id", "turn_id"):
            value = getattr(event, name, None)
            if value:
                return f"{session_key}:{value}"
        return f"{session_key}:{id(event)}"

    def _inject_event(self, event: Any, snapshot: PromptSnapshot) -> bool:
        for owner in (event, getattr(event, "req", None), getattr(event, "request", None), getattr(event, "llm_request", None)):
            if owner is None:
                continue
            for attr in ("contexts", "messages"):
                messages = getattr(owner, attr, None)
                if isinstance(messages, list):
                    setattr(owner, attr, self.coordinator.inject_messages(messages, snapshot))
                    return True
                if isinstance(messages, tuple):
                    setattr(owner, attr, self.coordinator.inject_messages(list(messages), snapshot))
                    return True
        return False

    def _trim_request_cache(self) -> None:
        if len(self._request_snapshots) > 512:
            for key in list(self._request_snapshots)[:128]:
                self._request_snapshots.pop(key, None)


__all__ = ["EpochPromptPlugin", "PLUGIN_NAME", "PLUGIN_VERSION"]
