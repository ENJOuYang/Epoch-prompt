# Prompt Epoch implementation notes

This repository follows the appendix design in the workspace's `prompt_epoch_appendix_design.md`.

- Stable system rules stay outside the coordinator. Dynamic fragments are injected into the latest user message.
- Each session owns an atomic `current_epoch`; dirty fragments are rebuilt together after an aggregation window.
- A failed builder keeps its previous text and the epoch still commits a consistent snapshot.
- `RequestLease` pins an epoch for a request and its tool calls.
- `commit_compaction` is the history compression barrier: the summary and all fragment versions enter one epoch.
- `estimate_cost` uses `C = U + H/a`, `saving = S(1 - 1/a)`, and expected future turns to decide whether to rebuild.
- The dashboard exposes epoch, fragment version, appendix token count, dirty reasons, and skip or commit events.
