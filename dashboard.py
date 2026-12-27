"""Small, dependency-free dashboard for Prompt Epoch state."""
from __future__ import annotations

import base64
import json
from html import escape
from typing import Any

try:
    from .coordinator import PromptEpochCoordinator
except ImportError:
    from coordinator import PromptEpochCoordinator


class EpochDashboard:
    def __init__(self, coordinator: PromptEpochCoordinator) -> None:
        self.coordinator = coordinator

    def api_payload(self, session_key: str | None = None) -> dict[str, Any]:
        return self.coordinator.dashboard_payload(session_key)

    def api_json(self, session_key: str | None = None) -> str:
        return json.dumps(self.api_payload(session_key), ensure_ascii=False)

    def render(self, session_key: str | None = None) -> str:
        payload = base64.b64encode(self.api_json(session_key).encode("utf-8")).decode("ascii")
        return _HTML.replace("__INITIAL_STATE__", payload)

    async def register_with(self, host: Any) -> bool:
        """Best effort registration across AstrBot dashboard versions.

        AstrBot releases have used several names for plugin web routes.  The
        dashboard remains usable as a standalone HTML string when none is found.
        """
        candidates = (
            "register_webui", "register_web", "register_dashboard", "add_web_route",
            "register_web_endpoint", "register_route",
        )
        for name in candidates:
            method = getattr(host, name, None)
            if not callable(method):
                continue
            try:
                result = method("/epoch-prompt", self.render)
                if hasattr(result, "__await__"):
                    await result
                return True
            except TypeError:
                try:
                    result = method("/epoch-prompt", self.render(), methods=["GET"])
                    if hasattr(result, "__await__"):
                        await result
                    return True
                except Exception:
                    continue
            except Exception:
                continue
        return False


_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prompt Epoch</title>
<style>
:root{color-scheme:dark;--bg:#0e1117;--panel:#171b24;--muted:#8f9bad;--line:#293142;--accent:#72d6c9;--warn:#f1b66e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:#eef3f8;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px}h1{margin:0 0 4px;font-size:25px}h2{font-size:16px;margin:0 0 14px}.sub{color:var(--muted);margin-bottom:22px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-bottom:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.metric{font-size:26px;font-weight:700;color:var(--accent)}.label{color:var(--muted);font-size:12px}
section{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;margin-top:14px}.row{display:flex;justify-content:space-between;gap:12px;padding:10px 0;border-bottom:1px solid var(--line)}.row:last-child{border-bottom:0}.pill{border-radius:999px;padding:2px 8px;background:#203a39;color:var(--accent);font-size:12px}.pill.warn{background:#3a2b1d;color:var(--warn)}
pre{margin:0;overflow:auto;white-space:pre-wrap;color:#cbd5e1;font-size:12px}.event{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;padding:7px 0;border-bottom:1px solid var(--line)}
</style></head><body><main><h1>Prompt Epoch</h1><div class="sub">动态 Prompt 片段、缓存回本和原子提交状态</div><div id="app"></div></main>
<script>
const state=JSON.parse(atob('__INITIAL_STATE__'));
function esc(v){return String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
const sessions=state.sessions||[];const all=sessions.flatMap(s=>s.fragments||[]);const dirty=all.filter(x=>x.dirty).length;const tokens=sessions.reduce((n,s)=>n+(s.appendix_tokens||0),0);
document.getElementById('app').innerHTML=`<div class="grid"><div class="card"><div class="metric">${esc(state.registered_fragments?.length||0)}</div><div class="label">已注册片段 / ${esc(state.max_fragments||10)}</div></div><div class="card"><div class="metric">${esc(sessions.length)}</div><div class="label">活跃会话</div></div><div class="card"><div class="metric">${esc(tokens)}</div><div class="label">当前 Appendix Token</div></div><div class="card"><div class="metric">${esc(dirty)}</div><div class="label">待聚合更新</div></div></div>
<section><h2>会话</h2>${sessions.length?sessions.map(s=>`<div class="row"><div><b>${esc(s.session_key)}</b><div class="label">片段 ${esc(s.fragments?.length||0)} · Appendix ${esc(s.appendix_tokens||0)} tokens</div></div><div><span class="pill">epoch ${esc(s.current_epoch)}</span>${s.pending_epoch?` <span class="pill warn">pending ${esc(s.pending_epoch)}</span>`:''}</div></div>`).join(''):'<div class="label">尚未创建会话</div>'}</section>
<section><h2>片段</h2>${all.length?all.map(f=>`<div class="row"><div><b>${esc(f.fragment_id)}</b><div class="label">v${esc(f.version)} · ${esc(f.estimated_tokens)} tokens · ${esc(f.dirty_reason||'')}</div></div><span class="pill ${f.dirty?'warn':''}">${f.dirty?'dirty':'ready'}</span></div>`).join(''):'<div class="label">尚未注册片段</div>'}</section>
<section><h2>最近事件</h2><pre>${(state.events||[]).slice(-30).reverse().map(e=>esc(new Date((e.timestamp||0)*1000).toLocaleTimeString())+'  '+esc(e.event)+'  '+esc(e.session_key)+'  '+esc(JSON.stringify(e.detail))).join('\n')}</pre></section>`;
</script></body></html>"""
