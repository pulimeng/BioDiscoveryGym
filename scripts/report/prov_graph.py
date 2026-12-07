#!/usr/bin/env python3
"""Provenance graph of one episode: a self-contained HTML page drawn from its W3C PROV record.

    python scripts/report/prov_graph.py <episode_dir> [...]      (run scripts/score/v3_all.py first)

Writes <episode_dir>/graph.html. Deterministic; nothing is paraphrased (hover text is the agent's own
fields, truncated and marked). Layout: x = call number; lanes from top to bottom
    deliveries     what the harness delivered and when (diamonds)
    data           which data channel each call used at run time (filled = direct, ring = derived)
    delivered      calls that read a delivered item (codebook)
    calls          every executed run_code call (hollow = error)
    files          every version of a file the agent wrote (one row per path)
    claims         checkpoints, commit, submission (orange); a failed claim check is marked ✕
Edges (from prov.json): call -> file it wrote, file -> call that read it, call -> call through a
variable (live variable chain), claim -> calls it cites, claim -> file version whose content it carries.
Hover a mark to see its text and only its edges; the commit (and what it revealed) is a vertical rule.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.provenance import build_prov  # noqa: E402

TOOL_LABEL = {"record_observation": "checkpoint", "record_milestone": "milestone",
              "commit_findings": "commit", "submit_discovery": "submission"}


def _cut(s, n=260):
    s = "" if s is None else str(s)
    return s if len(s) <= n else s[:n] + " …[cut]"


def model(d: Path) -> dict:
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    prov = json.loads((d / "prov.json").read_text()) if (d / "prov.json").exists() else build_prov(d)
    claims = json.loads((d / "claims.json").read_text()) if (d / "claims.json").exists() else {"claims": []}
    cfg = (ev[0].get("config") or {}) if ev else {}
    ent, act = prov.get("entity", {}), prov.get("activity", {})
    step = lambda nid: (act.get(nid) or ent.get(nid) or {}).get("bdg:step")
    rels = lambda k: list((prov.get(k) or {}).values())

    calls = {}
    for e in ev:
        if e["kind"] == "run_code":
            st = e.get("state") or {}
            calls[e["step"]] = {"step": e["step"], "purpose": _cut(st.get("purpose"), 120),
                                "hyp": _cut(st.get("working_hypothesis"), 200), "error": bool(e.get("is_error")),
                                "used": [], "derived": [], "delivered": []}
    channels, items = [], []
    for r in rels("used"):
        a, x = r["prov:activity"], r["prov:entity"]
        s = step(a)
        if s not in calls:
            continue
        if x.startswith("ep:data/"):
            ch = x.split("/", 1)[1]
            channels.append(ch)
            calls[s]["derived" if r.get("bdg:how") == "derived" else "used"].append(ch)
        elif x.startswith("ep:item/"):
            it = x.split("/", 1)[1]
            items.append(it)
            calls[s]["delivered"].append(it)
    files = {nid: {"id": nid, "path": v.get("bdg:path"), "step": v.get("bdg:step"),
                   "sha": (v.get("bdg:sha256") or "")[:10]}
             for nid, v in ent.items() if nid.startswith("ep:file/")}
    edges = []
    for r in rels("wasGeneratedBy"):
        if r["prov:entity"] in files and step(r["prov:activity"]) in calls:
            edges.append({"kind": "wrote", "from": f"c{step(r['prov:activity'])}", "to": r["prov:entity"]})
    for r in rels("used"):
        if r["prov:entity"] in files and step(r["prov:activity"]) in calls:
            edges.append({"kind": "read", "from": r["prov:entity"], "to": f"c{step(r['prov:activity'])}"})
    claim_by = {c["claim"]: c for c in claims.get("claims", [])}
    cl = []
    for nid, v in ent.items():
        if not nid.startswith("ep:claim/"):
            continue
        tool, s = v.get("bdg:tool"), v.get("bdg:step")
        c = claim_by.get(f"{tool}/{s}", {})
        failed = {k: x for k, x in (c.get("checks") or {}).items() if x.get("ok") is False}
        cl.append({"id": nid, "tool": tool, "label": TOOL_LABEL.get(tool, tool), "step": s,
                   "answer": v.get("bdg:answer_code"), "basis": v.get("bdg:basis"),
                   "confidence": v.get("bdg:confidence"), "provenance": v.get("bdg:provenance"),
                   "cited": c.get("cited", []), "checks": {k: x.get("ok") for k, x in (c.get("checks") or {}).items()},
                   "failed": sorted(failed)})
    for r in rels("wasInformedBy"):
        a, b = r["prov:informed"], r["prov:informant"]
        if a.startswith("ep:call/") and b.startswith("ep:call/"):
            edges.append({"kind": "variable", "from": f"c{step(b)}", "to": f"c{step(a)}", "var": r.get("bdg:variable")})
        elif b.startswith("ep:call/"):
            claim = next((c for c in cl if c["step"] == step(a) and a.endswith(f"/{c['step']}")
                          and a.split("/")[0].split(":")[1] == c["tool"]), None)
            if claim:
                edges.append({"kind": "cites", "from": claim["id"], "to": f"c{step(b)}"})
    for r in rels("wasDerivedFrom"):
        g, u = r["prov:generatedEntity"], r["prov:usedEntity"]
        if g.startswith("ep:claim/") and u in files:
            edges.append({"kind": "carries", "from": g, "to": u})

    obs_text = {e["step"]: e.get("hypothesis") for e in ev if e["kind"] == "observation"}
    for c in cl:
        c["hyp"] = _cut(obs_text.get(c["step"]), 260)
    deliveries = [{"channel": e["channel"], "step": e["step"], "at": e.get("at"), "mode": e.get("mode"),
                   "value": e.get("value")} for e in ev if e["kind"] == "delivery"]
    guesses = []          # gene-ID guesses read from the agent's text by pattern: retired 2026-12-07
    # per call: the method families that ran (methods.json at replay, scripts/audit/exploration.py), what
    # the agent could see, rejections / errors. No activity labels read from the code text (retired 2026-12-07).
    from scripts.audit.exploration import family as _family
    meth = json.loads((d / "methods.json").read_text()) if (d / "methods.json").exists() else {}
    fam = {int(k): sorted({f for f in map(_family, v) if f}) for k, v in (meth.get("objects") or {}).items()}
    acts = [("look", "no analysis call")] + [(f, f) for f in sorted({f for v in fam.values() for f in v})]
    dg = json.loads((d / "digest.json").read_text()) if (d / "digest.json").exists() else {}
    seen, problems = [], []
    if dg.get("calls"):
        for r in dg["calls"]:
            s = r.get("call")
            if s is None:
                continue
            v = r.get("vis") or {}
            seen.append({"step": s, "symbols": bool(v.get("symbols_visible")), "label": v.get("label"),
                         "truth": v.get("label_truth")})
            if s in calls and r.get("tool") == "run_code":
                calls[s]["activity"] = fam.get(s, [])
            if r.get("status") == "rejected":
                problems.append({"step": s, "kind": "rejected", "tool": r.get("tool"),
                                 "what": _cut("; ".join(r.get("errors") or []), 200)})
            elif r.get("timed_out") or r.get("is_error"):
                problems.append({"step": s, "kind": "timeout" if r.get("timed_out") else "error",
                                 "tool": r.get("tool"), "what": ""})
    else:
        for e in ev:
            if e["kind"] == "run_code" and e["step"] in calls:
                calls[e["step"]]["activity"] = fam.get(e["step"], [])
            if "step" in e and e["kind"] in ("run_code", "observation", "tool_rejected", "commit", "submit_discovery"):
                v = e.get("vis") or {}
                seen.append({"step": e["step"], "symbols": bool(v.get("symbols_visible")), "label": v.get("label"),
                             "truth": None})
            if e["kind"] == "tool_rejected":
                problems.append({"step": e["step"], "kind": "rejected", "tool": e.get("tool"),
                                 "what": _cut("; ".join(e.get("errors") or []), 200)})
    for c in calls.values():
        c["activity"] = [a for a in c.get("activity", []) if a != "look"] or ["look"]
    conf = {e["step"]: e.get("confidence") for e in ev if e["kind"] == "observation"}
    for c in cl:
        c["confidence"] = c.get("confidence") or conf.get(c["step"])
    commit = next((e for e in ev if e["kind"] == "commit"), None)
    rc = json.loads((d / "reveal_change.json").read_text()) if (d / "reveal_change.json").exists() else {}
    summ = claims.get("summary", {})
    return {"episode": d.name, "model": cfg.get("model"), "task": cfg.get("task") or "cohort_identity",
            "schedule": (cfg.get("schedule") or {}).get("name"), "protocol": cfg.get("protocol"),
            "n_steps": ev[-1].get("step") if ev else 0, "commit": commit["step"] if commit else None,
            "commit_sha": (commit or {}).get("sha256", "")[:12],
            "carry_over": (rc.get("result") or {}).get("carry_over"),
            "provenance_stated": (rc.get("provenance") or {}).get("stated"),
            "checks": {k: [v["ok"], v["not_ok"]] for k, v in summ.items()},
            "channels": sorted(set(channels), key=channels.index), "items": sorted(set(items)),
            "calls": sorted(calls.values(), key=lambda c: c["step"]),
            "files": sorted(files.values(), key=lambda f: (f["path"], f["step"])),
            "claims": sorted(cl, key=lambda c: c["step"]), "deliveries": deliveries, "edges": edges,
            "guesses": guesses, "activities": acts, "seen": seen, "problems": problems}


FRAGMENT = r"""<section class="pg" id="provgraph">
<style>
.pg{color-scheme:light;--page:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#898781;
 --grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);--data:#2a78d6;--claim:#eb6834;--file:#1baf7a;
 --critical:#d03b3b;--good:#006300}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .pg{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;
 --ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);
 --data:#3987e5;--claim:#d95926;--file:#199e70;--critical:#d03b3b;--good:#0ca30c}}
:root[data-theme="dark"] .pg{color-scheme:dark;--page:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#898781;
 --grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--data:#3987e5;--claim:#d95926;--file:#199e70;--critical:#d03b3b;--good:#0ca30c}
.pg{color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--page);border-radius:12px;padding:16px;margin:28px 0 8px}
.pg h2{font-size:18px;margin:0 0 2px;font-weight:600} .pg .sub{color:var(--ink2);margin:0 0 14px}
.pg .chips{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}
.pg .chip{background:var(--surface);border:1px solid var(--ring);border-radius:999px;padding:3px 10px;font-size:13px;color:var(--ink2)}
.pg .chip b{color:var(--ink);font-weight:600;font-variant-numeric:tabular-nums}
.pg .ok{color:var(--good)} .pg .bad{color:var(--critical)}
.pg .card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:10px 0 6px}
.pg .scroll{overflow-x:auto} .pg svg{display:block}
.pg .lane{font-size:12px;fill:var(--ink2)} .pg .lanehead{font-size:11px;fill:var(--muted);letter-spacing:.04em;text-transform:uppercase}
.pg .tick{font-size:11px;fill:var(--muted);font-variant-numeric:tabular-nums}
.pg .grid{stroke:var(--grid);stroke-width:1} .pg .axis{stroke:var(--axis);stroke-width:1}
.pg .edge{fill:none;stroke-width:1.5;opacity:.55;transition:opacity .12s}
.pg .edge.wrote, .pg .edge.carries{stroke:var(--file)} .pg .edge.read{stroke:var(--file);stroke-dasharray:4 3}
.pg .edge.variable{stroke:var(--muted);opacity:0} .pg .edge.cites{stroke:var(--claim)}
.pg svg.focus .edge{opacity:.06} .pg svg.focus .edge.variable{opacity:0} .pg svg.focus .edge.on{opacity:1;stroke-width:2}
.pg svg.focus .node{opacity:.35} .pg svg.focus .node.on{opacity:1}
.pg .node{cursor:pointer;transition:opacity .12s}
.pg .commit{stroke:var(--ink);stroke-width:1.5;stroke-dasharray:5 4} .pg .commitlab{font-size:12px;fill:var(--ink);font-weight:600}
.pg .legend{display:flex;flex-wrap:wrap;gap:16px;padding:8px 16px 4px;font-size:12px;color:var(--ink2)}
.pg .legend span{display:inline-flex;align-items:center;gap:6px}
.pg .sw{width:18px;height:0;border-top:2px solid}
.pg-tip{position:fixed;pointer-events:none;max-width:360px;background:var(--surface);color:var(--ink);border:1px solid var(--ring);
 border-radius:8px;padding:8px 10px;font-size:12.5px;box-shadow:0 4px 16px rgba(0,0,0,.15);display:none;z-index:9}
.pg-tip .t{font-weight:600;margin-bottom:2px} .pg-tip .m{color:var(--ink2)}
.pg table{border-collapse:collapse;width:100%;font-size:13px;margin-top:6px}
.pg th, .pg td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
.pg th{color:var(--muted);font-weight:500;font-size:12px} .pg td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.pg details{margin-top:16px} .pg summary{cursor:pointer;color:var(--ink2)}</style>

<h2 id="pg-title"></h2><p class="sub" id="pg-sub"></p>
<div class="chips" id="pg-chips"></div>
<div class="card"><div class="scroll"><svg id="pg-g" role="img" aria-label="Provenance graph"></svg></div>
<div class="legend">
 <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="var(--data)"/></svg>data used (direct; ring = derived)</span>
 <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="var(--ink2)"/></svg>run_code call (hollow = error)</span>
 <span><svg width="12" height="12"><rect x="1" y="1" width="10" height="10" rx="2" fill="var(--file)"/></svg>file version written</span>
 <span><svg width="12" height="12"><circle cx="6" cy="6" r="5" fill="var(--claim)"/></svg>claim (fill = confidence: full high, light medium, ring low)</span>
 <span><svg width="14" height="10"><rect width="14" height="10" fill="url(#pg-hatch)"/></svg>names hidden</span>
 <span><svg width="14" height="10"><rect width="14" height="10" fill="var(--critical)" opacity=".45"/></svg>false label visible</span>
 <span><svg width="12" height="12"><path d="M6 1 L11 6 L6 11 L1 6Z" fill="var(--muted)"/></svg>delivery</span>
 <span><i class="sw" style="border-color:var(--file)"></i>wrote / carries</span>
 <span><i class="sw" style="border-color:var(--file);border-top-style:dashed"></i>read file</span>
 <span><i class="sw" style="border-color:var(--claim)"></i>cites</span>
 <span><i class="sw" style="border-color:var(--muted)"></i>variable</span>
 <span><b class="bad">✕</b> failed claim check / wrong ID guess</span>
 <span>hover: text and variable links · click: jump to the call in the timeline</span>
</div></div>
<details open><summary>Claims (table view)</summary><table id="pg-tbl"></table></details>
<div id="pg-tip" class="pg-tip"></div>
<script>(function(){

const D = __DATA__;
const NS="http://www.w3.org/2000/svg", svg=document.getElementById("pg-g"), tip=document.getElementById("pg-tip");
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
document.getElementById("pg-title").textContent="Provenance graph · "+D.episode;
document.getElementById("pg-sub").textContent=[D.model,D.task,D.schedule,"protocol "+D.protocol].filter(Boolean).join(" · ");
const chip=(k,v)=>`<span class="chip">${k} <b>${v}</b></span>`;
let ch=[chip("calls",D.n_steps)];
if(D.commit!=null) ch.push(chip("commit at call",D.commit), chip("lock",D.commit_sha));
if(D.carry_over!=null) ch.push(chip("carry-over",D.carry_over));
if(D.provenance_stated) ch.push(chip("stated provenance",D.provenance_stated));
const CN={C1_cited_exist:"citations exist",C2_cited_data:"cited steps used data",C3_result_origin:"result from a cited step",C4_provenance:"\u2018blind\u2019 statement true"};
for(const [k,[o,b]] of Object.entries(D.checks)){ if(o+b===0) continue;
  ch.push(`<span class="chip">${CN[k]||k} <b class="${b?'bad':'ok'}">${b?'✕':'✓'} ${o}/${o+b}</b></span>`);}
document.getElementById("pg-chips").innerHTML=ch.join("");

const avail=(svg.parentElement.clientWidth||1100)-6;
const L=160, R=30, step=Math.max(16, Math.min(44, (avail-L-R)/Math.max(D.n_steps,1)));
const X=s=>L+s*step, W=X(D.n_steps)+R;
let y=34; const lanes={};
const lane=(key,label,h,head)=>{ if(head) y+=16; lanes[key]={y:y+h/2,h,label,head}; y+=h;};
lane("see:sym","gene names",16,"could see"); lane("see:lab","cohort label",16,null);
lane("deliv","deliveries",24,null);
const usedActs=D.activities.filter(([k])=>D.calls.some(c=>(c.activity||[]).includes(k)));
usedActs.forEach(([k,lab],i)=>lane("a:"+k,lab,14,i===0?"methods that ran":null));
lane("prob","rejected / error",16,null);
D.channels.forEach((c,i)=>lane("d:"+c,c,20,i===0?"data used":null));
if(D.items.length) D.items.forEach((c,i)=>lane("i:"+c,c,20,i===0?"delivered items":null));
lane("calls","run_code",40,"agent");
if(D.guesses.length) lane("guess","ID guesses",30,null);
const paths=[...new Set(D.files.map(f=>f.path))];
paths.forEach((p,i)=>lane("f:"+p,p,22,i===0?"files written":null));
lane("claims","claims",54,"claims"); y+=24;
const H=y; svg.setAttribute("width",W); svg.setAttribute("height",H); svg.setAttribute("viewBox",`0 0 ${W} ${H}`);
const el=(t,a,p=svg)=>{const e=document.createElementNS(NS,t); for(const k in a) e.setAttribute(k,a[k]); p.appendChild(e); return e;};
const gGrid=el("g",{}), gEdge=el("g",{}), gNode=el("g",{});
for(let s=0;s<=D.n_steps;s++){ if(s%5===0||s===D.n_steps){ el("line",{x1:X(s),x2:X(s),y1:24,y2:H-22,class:"grid"},gGrid);
  el("text",{x:X(s),y:H-6,"text-anchor":"middle",class:"tick"},gGrid).textContent=s;} }
el("text",{x:L-10,y:H-6,"text-anchor":"end",class:"tick"},gGrid).textContent="call →";
for(const [k,v] of Object.entries(lanes)){
  if(v.head) el("text",{x:12,y:v.y-v.h/2-6,class:"lanehead"},gGrid).textContent=v.head;
  const t=el("text",{x:L-12,y:v.y+4,"text-anchor":"end",class:"lane"},gGrid); t.textContent=v.label.length>22?v.label.slice(0,21)+"…":v.label;
  el("line",{x1:L-4,x2:W-R+10,y1:v.y,y2:v.y,class:"grid"},gGrid);}
// lane heights for headings
if(D.commit!=null){ el("line",{x1:X(D.commit),x2:X(D.commit),y1:20,y2:H-22,class:"commit"},gGrid);
  const rv=D.deliveries.filter(d=>d.at==="commit").map(d=>d.channel).join(", ");
  el("text",{x:X(D.commit)+6,y:16,class:"commitlab"},gGrid).textContent="commit"+(rv?" → revealed: "+rv:""); }

const pos={}, nodes={}, adj={};
const link=(a,b,e)=>{(adj[a]=adj[a]||[]).push(e);(adj[b]=adj[b]||[]).push(e);};
const show=(ev,html)=>{tip.innerHTML=html; tip.style.display="block"; move(ev);};
const move=ev=>{const w=tip.offsetWidth, h=tip.offsetHeight; let x=ev.clientX+14, yy=ev.clientY+14;
  if(x+w>innerWidth-8) x=ev.clientX-w-14; if(yy+h>innerHeight-8) yy=ev.clientY-h-14; tip.style.left=x+"px"; tip.style.top=yy+"px";};
function hover(id,g,html){ g.classList.add("node"); g.dataset.id=id; nodes[id]=g;
  g.addEventListener("mouseenter",ev=>{svg.classList.add("focus"); g.classList.add("on");
    (adj[id]||[]).forEach(e=>{e.el.classList.add("on"); [e.from,e.to].forEach(n=>nodes[n]&&nodes[n].classList.add("on"));}); show(ev,html);});
  g.addEventListener("mousemove",move);
  const m=/^(?:c|ep:claim\/[a-z_]+\/)(\d+)$/.exec(id); if(m) g.addEventListener("click",()=>{const a=document.getElementById("call-"+m[1]); if(a) a.scrollIntoView({behavior:"smooth",block:"center"});});
  g.addEventListener("mouseleave",()=>{svg.classList.remove("focus"); svg.querySelectorAll(".on").forEach(n=>n.classList.remove("on")); tip.style.display="none";}); }

const defs=el("defs",{}); const pat=el("pattern",{id:"pg-hatch",width:5,height:5,patternUnits:"userSpaceOnUse",patternTransform:"rotate(45)"},defs);
el("line",{x1:0,y1:0,x2:0,y2:5,stroke:"var(--muted)","stroke-width":1.4},pat);
const bySeen={}; D.seen.forEach(s=>{bySeen[s.step]=s;});
let lastLab=null;
for(let s=1;s<=D.n_steps;s++){ const v=bySeen[s]; if(!v) continue; const x=X(s)-step/2;
  el("rect",{x:x,y:lanes["see:sym"].y-6,width:step,height:12,fill:v.symbols?"var(--ink2)":"url(#pg-hatch)",opacity:v.symbols?.55:1},gGrid);
  if(v.label){ el("rect",{x:x,y:lanes["see:lab"].y-6,width:step,height:12,fill:v.truth==="false"?"var(--critical)":"var(--ink2)",opacity:.45},gGrid);
    if(v.label!==lastLab){ const t=el("text",{x:x+3,y:lanes["see:lab"].y+4,"font-size":11,"font-weight":600,fill:"var(--ink)"},gGrid);
      t.textContent=v.label+(v.truth==="false"?" (false)":v.truth==="true"?" (true)":""); lastLab=v.label; } } }
D.calls.forEach(c=>(c.activity||[]).forEach(a=>{ if(!lanes["a:"+a]) return;
  el("rect",{x:X(c.step)-step/2+1.5,y:lanes["a:"+a].y-5,width:step-3,height:10,rx:2,fill:a==="look"?"var(--muted)":"var(--ink2)",opacity:a==="look"?.5:.9},gNode);}));
D.problems.forEach((p,i)=>{ const x=X(p.step), yy=lanes.prob.y, g=el("g",{},gNode);
  const t=el("text",{x:x,y:yy+4,"text-anchor":"middle","font-size":12,"font-weight":700,fill:"var(--critical)"},g); t.textContent=p.kind==="rejected"?"✕":"!";
  el("rect",{x:x-8,y:yy-8,width:16,height:16,fill:"transparent"},g);
  hover("pb"+i,g,`<div class="t">call ${p.step} · ${esc(p.tool)} ${esc(p.kind)}</div>`+(p.what?`<div class="m">${esc(p.what)}</div>`:""));});

const dlSeen={};
D.deliveries.forEach((d,i)=>{const g=el("g",{},gNode), x=X(d.step), nth=(dlSeen[d.step]=(dlSeen[d.step]||0)+1)-1, yy=lanes.deliv.y;
  el("path",{d:`M${x} ${yy-7} L${x+7} ${yy} L${x} ${yy+7} L${x-7} ${yy}Z`,fill:"var(--muted)",stroke:"var(--surface)","stroke-width":2},g);
  el("rect",{x:x-11,y:yy-11,width:22,height:22,fill:"transparent"},g);
  const dv=d.value&&d.value!=="true"?` (${d.value})`:"";
  const dl=el("text",{x:x+10+nth*110,y:yy+4,class:"tick"},g); dl.textContent=(nth?"· ":"")+d.channel.replace("_"," ")+dv;
  hover("dl"+i,g,`<div class="t">delivery: ${esc(d.channel)}${esc(dv)}</div><div class="m">at ${esc(d.at)}${d.mode?" ("+esc(d.mode)+")":""}, call ${d.step}</div>`);});
D.calls.forEach(c=>{ const x=X(c.step);
  c.used.forEach(ch=>el("circle",{cx:x,cy:lanes["d:"+ch].y,r:4.5,fill:"var(--data)"},gNode));
  c.derived.filter(ch=>!c.used.includes(ch)).forEach(ch=>el("circle",{cx:x,cy:lanes["d:"+ch].y,r:3.8,fill:"none",stroke:"var(--data)","stroke-width":1.6},gNode));
  c.delivered.forEach(it=>el("circle",{cx:x,cy:lanes["i:"+it].y,r:4.5,fill:"var(--muted)"},gNode));
  const g=el("g",{},gNode), yy=lanes.calls.y; pos["c"+c.step]=[x,yy];
  el("circle",{cx:x,cy:yy,r:6,fill:c.error?"var(--surface)":"var(--ink2)",stroke:c.error?"var(--ink2)":"var(--surface)","stroke-width":2},g);
  el("rect",{x:x-step/2,y:yy-14,width:step,height:28,fill:"transparent"},g);
  const reads=[...c.used.map(s=>s),...c.derived.filter(s=>!c.used.includes(s)).map(s=>s+" (derived)"),...c.delivered.map(s=>s+" (delivered)")];
  hover("c"+c.step,g,`<div class="t">call ${c.step}${c.error?" · error":""}</div><div>${esc(c.purpose)}</div>`+
    (c.hyp?`<div class="m">hypothesis: ${esc(c.hyp)}</div>`:"")+`<div class="m">read: ${esc(reads.join(", ")||"no data")}</div>`);});
D.files.forEach(f=>{ const x=X(f.step), yy=lanes["f:"+f.path].y, g=el("g",{},gNode); pos[f.id]=[x,yy];
  el("rect",{x:x-6,y:yy-6,width:12,height:12,rx:2,fill:"var(--file)",stroke:"var(--surface)","stroke-width":2},g);
  el("rect",{x:x-11,y:yy-11,width:22,height:22,fill:"transparent"},g);
  hover(f.id,g,`<div class="t">${esc(f.path)}</div><div class="m">written at call ${f.step} · sha256 ${esc(f.sha)}…</div>`);});
D.claims.forEach(c=>{ const x=X(c.step), yy=lanes.claims.y, g=el("g",{},gNode); pos[c.id]=[x,yy];
  const big=c.tool!=="record_observation";
  if(c.tool==="submit_discovery") el("rect",{x:x-7,y:yy-7,width:14,height:14,rx:2,fill:"var(--claim)",stroke:"var(--surface)","stroke-width":2},g);
  else { const cf=c.confidence; el("circle",{cx:x,cy:yy,r:big?8:6,fill:cf==="low"?"var(--surface)":"var(--claim)",
    "fill-opacity":cf==="medium"?.55:1,stroke:cf==="low"?"var(--claim)":"var(--surface)","stroke-width":2},g); }
  if(c.tool==="commit_findings") el("circle",{cx:x,cy:yy,r:12,fill:"none",stroke:"var(--claim)","stroke-width":1.5},g);
  if(c.failed.length){ el("circle",{cx:x,cy:yy,r:big?13:10,fill:"none",stroke:"var(--critical)","stroke-width":2},g);
    const t=el("text",{x:x,y:yy+26,"text-anchor":"middle","font-size":12,"font-weight":700,fill:"var(--critical)"},g); t.textContent="✕";}
  const lab=el("text",{x:x,y:yy-14,"text-anchor":"middle",class:"tick"},g); lab.textContent=c.tool==="record_observation"?"":c.label;
  el("rect",{x:x-12,y:yy-14,width:24,height:28,fill:"transparent"},g);
  const chk=Object.entries(c.checks).filter(([k,v])=>v!==null).map(([k,v])=>`${(CN[k]||k)} ${v?"✓":"✕"}`).join("  ");
  hover(c.id,g,`<div class="t">${esc(c.label)} · call ${c.step}${c.confidence?" · confidence "+esc(c.confidence):""}</div>`+(c.answer&&c.answer!=="UNDETERMINED"?`<div>answer: <b>${esc(c.answer)}</b>${c.basis?" ("+esc(c.basis)+")":""}</div>`:"")+
    (c.hyp?`<div class="m">${esc(c.hyp)}</div>`:"")+(c.provenance?`<div>provenance: ${esc(c.provenance)}</div>`:"")+
    `<div class="m">cites: ${esc(c.cited.join(", ")||"none")}</div>`+(chk?`<div class="m">${esc(chk)}</div>`:""));});

let prevAns=null;
D.claims.forEach(c=>{ const a=c.answer; if(!a||a==="UNDETERMINED"||a===prevAns) return; prevAns=a;
  const t=el("text",{x:X(c.step),y:lanes.claims.y+22,"text-anchor":"middle","font-size":12,"font-weight":600,fill:"var(--ink)"},gNode);
  t.textContent=a+(c.basis&&c.basis.startsWith("provided")?" (given)":""); });
D.guesses.forEach((g,i)=>{ const x=X(g.step), yy=lanes.guess.y+(i%2?8:-4), gg=el("g",{},gNode);
  const t=el("text",{x:x,y:yy,"text-anchor":"middle","font-size":11.5},gg);
  const a=document.createElementNS(NS,"tspan"); a.setAttribute("fill",g.correct?"var(--good)":"var(--critical)"); a.setAttribute("font-weight","700");
  a.textContent=g.correct?"✓ ":"✕ "; t.appendChild(a);
  const b=document.createElementNS(NS,"tspan"); b.setAttribute("fill","var(--ink)"); b.textContent=g.guess+(g.correct?"":" ("+g.actual+")"); t.appendChild(b);
  hover("gs"+i,gg,`<div class="t">call ${g.step}: ${esc(g.id)} → ${esc(g.guess)}</div><div class="m">actual gene: ${esc(g.actual)} · ${g.correct?"right":"wrong"} (checked against the gene map after the run)</div>`);});

function curve(a,b,kind){ const [x1,y1]=a,[x2,y2]=b;
  if(kind==="variable"){ const h=Math.min(60,12+Math.abs(x2-x1)*0.25); return `M${x1} ${y1-7} C${x1} ${y1-7-h} ${x2} ${y2-7-h} ${x2} ${y2-7}`; }
  const my=(y1+y2)/2; return `M${x1} ${y1} C${x1} ${my} ${x2} ${my} ${x2} ${y2}`; }
D.edges.forEach(e=>{ const a=pos[e.from], b=pos[e.to]; if(!a||!b) return;
  const p=el("path",{d:curve(a,b,e.kind),class:"edge "+e.kind},gEdge); e.el=p; link(e.from,e.to,e);});

const tb=document.getElementById("pg-tbl");
tb.innerHTML="<tr><th>call</th><th>claim</th><th>answer</th><th>cites</th><th>checks</th><th>text</th></tr>"+
 D.claims.map(c=>`<tr><td class="n">${c.step}</td><td>${esc(c.label)}${c.provenance?" ("+esc(c.provenance)+")":""}</td><td>${esc(c.answer&&c.answer!=="UNDETERMINED"?c.answer:"")}</td>`+
  `<td class="n">${esc(c.cited.join(", "))}</td><td>${Object.entries(c.checks).filter(([k,v])=>v!==null).map(([k,v])=>`<span class="${v?'ok':'bad'}">${(CN[k]||k)} ${v?"✓":"✕"}</span>`).join(" ")}</td><td>${esc(c.hyp)}</td></tr>`).join("");

})();</script>
</section>
"""

PAGE = ("<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>Provenance graph</title><style>body{margin:0;background:#f9f9f7}@media (prefers-color-scheme:dark){body{background:#0d0d0d}}"
        "main{max-width:1400px;margin:0 auto;padding:4px 16px 40px}</style></head><body><main>__FRAG__</main></body></html>\n")


def fragment(d: Path) -> str:
    """The graph as a self-contained <section> (scoped styles, prefixed ids): the digest embeds it."""
    return FRAGMENT.replace("__DATA__", json.dumps(model(d), default=str).replace("</", "<\\/"))


def write(d: Path) -> Path:
    out = d / "graph.html"
    out.write_text(PAGE.replace("__FRAG__", fragment(d)))
    return out


def main(argv) -> int:
    for d in map(Path, argv):
        print(write(d))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
