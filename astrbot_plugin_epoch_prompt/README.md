# AstrBot Prompt Epoch

Prompt Epoch keeps dynamic prompt fragments in append-only user context blocks while leaving the stable `system_prompt` unchanged. It coordinates up to ten fragments, pins one `prompt_epoch` for a request and its tool calls, and commits updates atomically.

## Included

- `PromptEpochCoordinator`: registration, dirty aggregation, copy-on-write injection, atomic commits, request leases, and compaction barriers.
- Cache-aware `1:a` cost model with break-even turns and explicit skip reasons.
- Failure fallback per fragment, length and token caps, idempotent versions, and in-memory observability events.
- AstrBot adapter with `core_memory` and `history_summary` builders.
- Dependency-free local dashboard at `/epoch-prompt` when the host exposes a web route registration method.

## Install

Copy the `astrbot_plugin_epoch_prompt` directory into AstrBot's plugin directory and restart AstrBot. The plugin does not require extra Python packages.

## Use from another plugin

```python
plugin = context.get_plugin("astrbot_plugin_epoch_prompt")
plugin.set_fragment("core_memory", "...", session_key="qq:123", reason="memory_updated")
plugin.set_fragment("history_summary", "...", session_key="qq:123", reason="history_compacted")
```

A normal update is aggregated for 60 seconds. Call `await plugin.rebuild(...)` after supplying the current input and cached token counts when a rebuild should be evaluated immediately.

## Wire format

```text
<prompt_appendix epoch="42" fragments="core_memory,history_summary">
[core_memory]
...
[history_summary]
...
</prompt_appendix>
user input
```

Old appendix blocks stay in history. A new fragment version gets a new epoch. History compaction can call `commit_compaction` to replace the old history and the latest fragments together.

## 调整价格倍率

默认 `price_ratio=50`，代表缓存未命中价格是命中价格的 50 倍，也就是 1:50。可在 AstrBot 插件配置中修改 `price_ratio`，也可以运行时调用：

```python
plugin.set_price_ratio(20)
```

还支持环境变量 `EPOCH_PROMPT_PRICE_RATIO`。`rebuild(..., price_ratio=20)` 可只对单次重构覆盖默认值。
