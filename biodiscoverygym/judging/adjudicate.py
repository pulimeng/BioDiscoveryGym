"""Blind human adjudication queue: one self-contained HTML page.

Shows each queued item exactly as the judges saw it (job.render of the first presentation): no judge
verdicts, no model, arm, episode or control type. The rater picks a verdict (and may add a note); the
page downloads `<rater>.results.jsonl` in the judge results format, so human labels are read by the
same code as model labels (judging consensus --human, judging eval).

Deterministic: same queue, same page. Labels are kept in the browser's localStorage until downloaded,
so a rater can close the page and continue later.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

from biodiscoverygym.judging.items import read_itemset

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Adjudication: {title}</title>
<style>
:root{{--ink:#1f2328;--mute:#59636e;--line:#d0d7de;--bg:#fff;--panel:#f6f8fa;--acc:#0969da}}
@media (prefers-color-scheme: dark){{:root{{--ink:#e6edf3;--mute:#9198a1;--line:#3d444d;--bg:#0d1117;--panel:#151b23;--acc:#4493f8}}}}
body{{margin:0;padding:22px 26px 80px;font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;color:var(--ink);background:var(--bg)}}
main{{max-width:980px;margin:0 auto}} h1{{font-size:19px;margin:0 0 4px}} .sub{{color:var(--mute);margin:0 0 14px}}
.item{{border:1px solid var(--line);border-radius:6px;margin:14px 0;padding:10px 14px}}
.item.done{{border-left:4px solid var(--acc)}}
pre{{white-space:pre-wrap;word-break:break-word;font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:8px;max-height:460px;overflow:auto}}
.opts label{{display:inline-block;margin:4px 14px 4px 0;cursor:pointer}} textarea{{width:100%;min-height:36px;font:inherit;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:4px}}
.bar{{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);padding:8px 0;z-index:2;display:flex;gap:14px;align-items:center}}
button{{font:inherit;padding:4px 12px;border:1px solid var(--acc);background:var(--acc);color:#fff;border-radius:5px;cursor:pointer}}
.defs{{font-size:13px;color:var(--mute)}} .defs b{{color:var(--ink)}}
</style></head><body><main>
<h1>Adjudication: {title}</h1>
<p class="sub">{n} items. Judge each claim only from the evidence shown, exactly as the instructions below say.
Your labels stay in this browser until you download them.</p>
<details class="defs"><summary>Instructions (the same the model judges received)</summary><pre>{instructions}</pre></details>
<div class="bar"><span>Rater: <input id="rater" placeholder="initials" size="8"></span>
<span id="progress"></span><button onclick="dl()">Download labels</button></div>
{items}
<script>
const KEY = "adjudicate:{qid}";
const store = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const N = {n};
function save() {{ localStorage.setItem(KEY, JSON.stringify(store)); prog(); }}
function prog() {{ const k = Object.keys(store).filter(x => store[x].label).length;
  document.getElementById("progress").textContent = k + " / " + N + " labelled";
  document.querySelectorAll(".item").forEach(e => e.classList.toggle("done", !!(store[e.id] || {{}}).label)); }}
document.querySelectorAll("input[type=radio]").forEach(r => {{
  const s = store[r.name]; if (s && s.label === r.value) r.checked = true;
  r.addEventListener("change", () => {{ store[r.name] = Object.assign(store[r.name] || {{}}, {{label: r.value}}); save(); }}); }});
document.querySelectorAll("textarea").forEach(t => {{
  const s = store[t.dataset.id]; if (s && s.note) t.value = s.note;
  t.addEventListener("input", () => {{ store[t.dataset.id] = Object.assign(store[t.dataset.id] || {{}}, {{note: t.value}}); save(); }}); }});
function dl() {{
  const rater = (document.getElementById("rater").value || "rater").trim();
  const lines = Object.keys(store).filter(k => store[k].label).sort().map(k => JSON.stringify(
    {{item_id: k, status: "ok", label: store[k].label, rater: rater,
      answer: {{verdict: store[k].label, note: store[k].note || ""}}}}));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\\n") + "\\n"], {{type: "application/jsonl"}}));
  a.download = rater + ".results.jsonl"; a.click(); }}
prog();
</script></main></body></html>
"""


def build_page(items_path: str, item_ids: list[str], job, task, title: str) -> str:
    items, meta = read_itemset(items_path)
    by_id = {i.item_id: i for i in items}
    verdicts = getattr(__import__(job.__module__, fromlist=["VERDICTS"]), "VERDICTS")
    blocks = []
    for n, k in enumerate(item_ids, 1):
        it = by_id[k]
        shown = job.render(job.variants(it.payload)[0])
        opts = "".join(f'<label><input type="radio" name="{k}" value="{v}"> {v}</label>' for v in verdicts)
        blocks.append(f'<div class="item" id="{k}"><b>Item {n}</b> <span class="sub">({k})</span>'
                      f'<pre>{html.escape(shown)}</pre><div class="opts">{opts}</div>'
                      f'<textarea data-id="{k}" placeholder="note (optional)"></textarea></div>')
    qid = f"{meta.get('itemset_hash')}:{len(item_ids)}"
    return _PAGE.format(title=html.escape(title), n=len(item_ids), qid=qid,
                        instructions=html.escape(job.system(task)), items="\n".join(blocks))


def write_page(path: str, page: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(page)
    return p
