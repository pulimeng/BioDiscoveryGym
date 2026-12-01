"""Episode provenance as W3C PROV, and a claim -> evidence graph built from it (docs/V3_DESIGN.md).

Everything here is read from what the harness recorded LIVE (the event log and the runtime access
record); nothing is parsed from the agent's text or code afterwards, and no model is involved.

    build_prov(episode_dir)  -> PROV-JSON document (https://www.w3.org/submissions/prov-json/)
    claims_graph(episode_dir)-> claim -> cited calls -> data / files, with deterministic checks

PROV mapping
    agent      the model (prov:SoftwareAgent) and the harness (prov:SoftwareAgent)
    activity   each executed run_code call; each claim (record_observation, record_milestone,
               commit_findings, submit_discovery); each harness delivery
    entity     data channels (expression, mutation, ...); each version of a file the agent wrote
               (path + content hash); each claim; each delivery, and each delivered item the code
               read (codebooks: `ep:item/<name>`, recorded on read, kept apart from data)
    used                 call -> data channel (recorded at run time: direct or derived), call ->
                         file version it read
    wasGeneratedBy       file version -> the call that wrote it; claim -> its claim activity;
                         delivery -> its delivery activity
    wasAssociatedWith    calls and claims -> model; deliveries -> harness
    wasAttributedTo      file versions and claims -> model
    wasInformedBy        claim activity -> the run_code calls it cites (the agent's own citation)
    wasDerivedFrom       claim -> the file version whose content it carries (matched by hash);
                         file version -> its previous version (prov:Revision)

Content hashes: JSON files are hashed in canonical form (keys sorted), so re-writing the same result
with another key order or spacing is the same content; other files by their bytes.

Claims graph (LEDGER-style, but every edge is from the live record, so it is not judged)
    C1 cited_exist        every cited call is an executed run_code call before the claim
    C2 cited_data         every cited call rests on data: it used a data channel at run time, or
                          read a file written by a call that did, or loaded a variable bound by a
                          call that did (live variable chain; transitively). A cited call that
                          only read a delivered item (a codebook lookup) is listed as a lookup, not
                          a failure; a cited call that read neither fails
    C3 result_origin      (commit, submission) the claimed content is traced to the cited calls: a
                          cited call wrote it, or a cited call is upstream of the call that wrote it
                          (a "save" call that dumps labels computed earlier; live variable chain and
                          file reads, transitively). `cites_writer` says which
    C4 provenance         (v3 submission) 'blind' => the submitted content existed at or before the
                          commit; 'new_after_reveal' => it was first produced after the commit
Each check is ok / not ok / None (not applicable, or recorded before files were hashed).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

PROV_PREFIX = {"prov": "http://www.w3.org/ns/prov#",
               "xsd": "http://www.w3.org/2001/XMLSchema#",
               "bdg": "urn:biodiscoverygym:ns#"}
_MAX_HASH_BYTES = 256 * 2 ** 20
CLAIM_KINDS = {"observation": "record_observation", "milestone_declared": "record_milestone",
               "commit": "commit_findings", "submit_discovery": "submit_discovery"}


# ---------------------------------------------------------------- live helpers (harness side)
def file_sha256(path) -> str | None:
    """Content hash of a file: canonical JSON when it parses as JSON, else the bytes."""
    p = Path(path)
    try:
        if not p.is_file() or p.stat().st_size > _MAX_HASH_BYTES:
            return None
        raw = p.read_bytes()
    except OSError:
        return None
    try:
        raw = json.dumps(json.loads(raw), sort_keys=True, separators=(",", ":"), default=str).encode()
    except (ValueError, UnicodeDecodeError):
        pass
    return hashlib.sha256(raw).hexdigest()


def result_files(inp: dict, output_dir) -> dict:
    """{field: {path, sha256}} for every string field of a claim that names a file inside output_dir
    (the content at claim time; a later overwrite cannot change it)."""
    out = os.path.realpath(str(output_dir))
    res = {}
    for k, v in (inp or {}).items():
        if not isinstance(v, str) or not v or len(v) > 4096 or "\n" in v:
            continue
        # same resolution as the harness: inside output_dir only (outside paths are rejected)
        for cand in (Path(v), Path(out) / v):
            rp = os.path.realpath(str(cand))
            if rp.startswith(out.rstrip("/") + "/") and os.path.isfile(rp):
                res[k] = {"path": os.path.relpath(rp, out), "sha256": file_sha256(rp)}
                break
    return res


# ---------------------------------------------------------------- offline: PROV document
def _q(t):
    return {"$": t, "type": "prov:QUALIFIED_NAME"}


def _load(d: Path):
    d = Path(d)
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    epj = d / f"{d.name}.json"
    ep = json.loads(epj.read_text()) if epj.exists() else {}
    return ev, ep


class _Doc:
    def __init__(self):
        self.doc = {"prefix": dict(PROV_PREFIX), "entity": {}, "activity": {}, "agent": {}}
        self._n = 0

    def node(self, kind, nid, **attrs):
        if isinstance(attrs.get("prov:type"), str):          # types are qualified names, not strings
            attrs["prov:type"] = _q(attrs["prov:type"])
        self.doc[kind].setdefault(nid, {}).update({k: v for k, v in attrs.items() if v is not None})
        return nid

    def rel(self, kind, **ends):
        self._n += 1
        self.doc.setdefault(kind, {})[f"_:{kind}{self._n}"] = {k.replace("__", ":"): v
                                                               for k, v in ends.items() if v is not None}


def chain(ev: list[dict], code: dict[int, str] | None = None) -> dict[int, dict[str, int]]:
    """Per run_code step: the data-derived variables it loaded and the STEP of the call that bound each.

    The executor numbers calls by its own 0-based execution count; records written before 2026-12-01
    store those indices in `data_vars_loaded` (found by the replay ablation: every link pointed one
    call early, more in v3, where checkpoints also take step numbers). The trace now converts them to
    steps and marks access["chain"] = "step"; older records are converted here, exactly: execute() has
    one caller and each execution is followed by its run_code event, so index i = the i-th run_code."""
    rc = [e for e in ev if e["kind"] == "run_code"]
    order = [e["step"] for e in rc]
    out = {}
    from biodiscoverygym.access import free_names, mutated_names
    changed: dict[str, int] = {}        # name -> latest call that changed its object in place (old records)
    for e in rc:
        acc = e.get("access") or {}
        dv = acc.get("data_vars_loaded") or {}
        if acc.get("chain") == "step":
            m = dict(dv)
        else:
            m = {n: order[i] for n, i in dv.items() if isinstance(i, int) and 0 <= i < len(order)}
        # records before 2026-12-01 count assigned-only names as loaded: keep the cell's free names
        if acc.get("chain") != "step" and code and e["step"] in code:
            free = free_names(code[e["step"]])
            if free is not None:
                m = {n: c for n, c in m.items() if n in free}
            # an in-place change after the binding: the object now also rests on that later call
            m = {n: max(c, changed[n]) if n in changed and changed[n] < e["step"] else c for n, c in m.items()}
            mut = mutated_names(code[e["step"]]) or set()
            for n in mut:
                changed[n] = e["step"]
        out[e["step"]] = m
    return out


def recorded_code(episode_dir) -> dict[int, str]:
    """step -> the agent's code, from the harness-side notebook (empty when there is none)."""
    p = Path(episode_dir) / "agent_script.ipynb"
    if not p.exists():
        return {}
    try:
        import nbformat
        nb = nbformat.read(str(p), as_version=4)
    except Exception:  # noqa: BLE001
        return {}
    return {c.execution_count: c.source for c in nb.cells if c.cell_type == "code" and c.execution_count}


def build_prov(episode_dir) -> dict:
    ev, ep = _load(Path(episode_dir))
    cfg = (ev[0].get("config") or {}) if ev else {}
    name = Path(episode_dir).name
    P = _Doc()
    P.doc["prefix"]["ep"] = f"urn:biodiscoverygym:episode:{name}:"
    model = P.node("agent", "ep:model", **{"prov:type": _q("prov:SoftwareAgent"),
                                           "bdg:model": cfg.get("model") or ep.get("model")})
    harness = P.node("agent", "ep:harness", **{"prov:type": _q("prov:SoftwareAgent"),
                                               "bdg:protocol": cfg.get("protocol"),
                                               "bdg:schedule": (cfg.get("schedule") or {}).get("name"),
                                               "bdg:task": cfg.get("task") or ep.get("task")})
    versions: dict[str, list] = {}           # path -> [(call, entity id, sha)]

    def data(ch):
        return P.node("entity", f"ep:data/{ch}", **{"prov:type": "bdg:DataChannel", "bdg:channel": ch})

    vchain = chain(ev, recorded_code(episode_dir))
    for e in ev:
        k, s = e["kind"], e.get("step")
        if k == "delivery":
            a = P.node("activity", f"ep:deliver/{e['channel']}", **{"prov:type": "bdg:Delivery",
                                                                    "bdg:step": s, "bdg:at": e.get("at"),
                                                                    "bdg:mode": e.get("mode")})
            x = P.node("entity", f"ep:delivered/{e['channel']}", **{"prov:type": "bdg:DeliveredItem",
                                                                     "bdg:channel": e["channel"]})
            P.rel("wasGeneratedBy", prov__entity=x, prov__activity=a)
            P.rel("wasAssociatedWith", prov__activity=a, prov__agent=harness)
        elif k == "run_code":
            acc = e.get("access") or {}
            a = P.node("activity", f"ep:call/{s}", **{
                "prov:type": "bdg:RunCode", "bdg:step": s, "bdg:t_s": e.get("t"),
                "bdg:code_sha1": e.get("code_sha1"), "bdg:is_error": e.get("is_error"),
                "bdg:purpose": (e.get("state") or {}).get("purpose"),
                "bdg:activity": ",".join(e.get("activity") or []) or None,
                "bdg:referenced_only": ",".join(acc.get("referenced_only") or []) or None,
                "bdg:files_recorded": "files_written" in acc})
            P.rel("wasAssociatedWith", prov__activity=a, prov__agent=model)
            for how in ("used", "used_derived"):
                for ch in acc.get(how) or []:
                    P.rel("used", prov__activity=a, prov__entity=data(ch),
                          **{"bdg__how": "direct" if how == "used" else "derived"})
            for var, src in vchain.get(s, {}).items():                        # live variable chain
                if f"ep:call/{src}" in P.doc["activity"]:
                    P.rel("wasInformedBy", prov__informed=a, prov__informant=f"ep:call/{src}",
                          **{"bdg__variable": var})
            for it in acc.get("delivered") or []:        # codebooks etc. (harness-delivered items)
                P.rel("used", prov__activity=a, prov__entity=P.node(
                    "entity", f"ep:item/{it}", **{"prov:type": "bdg:DeliveredItem", "bdg:item": it}))
            for f in acc.get("files") or []:              # reads of the agent's own files
                hit = next((p for p in versions if f.endswith("/" + p) or f == p), None)
                if hit and versions[hit]:
                    P.rel("used", prov__activity=a, prov__entity=versions[hit][-1][1])
            shas = acc.get("files_written_sha256") or {}
            for w in acc.get("files_written") or []:
                vid = P.node("entity", f"ep:file/{w}@{s}", **{"prov:type": "bdg:AgentFile",
                                                              "bdg:path": w, "bdg:sha256": shas.get(w),
                                                              "bdg:step": s})
                P.rel("wasGeneratedBy", prov__entity=vid, prov__activity=a)
                P.rel("wasAttributedTo", prov__entity=vid, prov__agent=model)
                if versions.get(w):
                    P.rel("wasDerivedFrom", prov__generatedEntity=vid, prov__usedEntity=versions[w][-1][1],
                          **{"prov:type": _q("prov:Revision")})
                versions.setdefault(w, []).append((s, vid, shas.get(w)))
        elif k in CLAIM_KINDS:
            tool = CLAIM_KINDS[k]
            ident = e.get("identity") or {}
            cited = _cited(e, ep)
            a = P.node("activity", f"ep:{tool}/{s}", **{"prov:type": f"bdg:{tool}", "bdg:step": s,
                                                       "bdg:t_s": e.get("t")})
            c = P.node("entity", f"ep:claim/{tool}/{s}", **{
                "prov:type": "bdg:Claim", "bdg:tool": tool, "bdg:step": s,
                "bdg:answer_code": ident.get("code"), "bdg:basis": ident.get("basis"),
                "bdg:confidence": e.get("confidence") or ident.get("confidence"),
                "bdg:sha256": e.get("sha256"), "bdg:provenance": e.get("provenance"),
                "bdg:cited": ",".join(map(str, cited)) or None})
            P.rel("wasGeneratedBy", prov__entity=c, prov__activity=a)
            P.rel("wasAssociatedWith", prov__activity=a, prov__agent=model)
            P.rel("wasAttributedTo", prov__entity=c, prov__agent=model)
            for st in cited:
                if f"ep:call/{st}" in P.doc["activity"]:
                    P.rel("wasInformedBy", prov__informed=a, prov__informant=f"ep:call/{st}")
            for fld, rf in (e.get("result_files") or {}).items():
                v = next((vid for (_, vid, sha) in reversed(versions.get(rf["path"], []))
                          if sha and sha == rf.get("sha256")), None)
                if v:
                    P.rel("wasDerivedFrom", prov__generatedEntity=c, prov__usedEntity=v,
                          **{"bdg__field": fld})
    for kind in ("entity", "activity", "agent"):
        if not P.doc[kind]:
            P.doc.pop(kind)
    return P.doc


def _cited(e: dict, ep: dict) -> list[int]:
    if e["kind"] == "observation":
        s = (e.get("identity") or {}).get("evidence_steps")
    elif e["kind"] == "submit_discovery":
        s = e.get("provenance_steps")
        if s is None:
            s = (ep.get("discovery") or {}).get("provenance_steps")
    else:
        s = e.get("evidence_steps")
    if isinstance(s, str):
        try:
            s = json.loads(s)
        except ValueError:
            s = []
    return [x for x in (s or []) if isinstance(x, int)]


def check_document(doc: dict) -> list[str]:
    """Structural check without the `prov` package: every relation end is a declared node."""
    ids = {i for k in ("entity", "activity", "agent") for i in doc.get(k, {})}
    bad = []
    for rel, items in doc.items():
        if rel in ("prefix", "entity", "activity", "agent"):
            continue
        for rid, r in items.items():
            for end in ("prov:entity", "prov:activity", "prov:agent", "prov:informed", "prov:informant",
                        "prov:generatedEntity", "prov:usedEntity"):
                if end in r and r[end] not in ids:
                    bad.append(f"{rel} {rid}: {end}={r[end]} undeclared")
    return bad


# ---------------------------------------------------------------- offline: claims graph + checks
def claims_graph(episode_dir) -> dict:
    d = Path(episode_dir)
    ev, ep = _load(d)
    cfg = (ev[0].get("config") or {}) if ev else {}
    task = None
    try:
        from biodiscoverygym.tasks import get_task
        task = get_task(ep.get("task") or cfg.get("task") or "cohort_identity")
    except Exception:
        pass
    calls = {e["step"]: e for e in ev if e["kind"] == "run_code"}
    hashed = any("files_written" in (e.get("access") or {}) for e in calls.values())
    vchain = chain(ev, recorded_code(d))

    # which calls rest on data: used a channel, or read a file a data-resting call wrote
    writer_of: dict[str, list] = {}           # path -> [(call, sha)]
    rests: dict[int, bool] = {}
    for s in sorted(calls):
        acc = calls[s].get("access") or {}
        ok = bool(acc.get("used") or acc.get("used_derived")) or any(
            rests.get(c) for c in vchain.get(s, {}).values())
        for f in acc.get("files") or []:
            p = next((p for p in writer_of if f.endswith("/" + p) or f == p), None)
            if p and writer_of[p] and rests.get(writer_of[p][-1][0]):
                ok = True
        rests[s] = ok
        for w in acc.get("files_written") or []:
            writer_of.setdefault(w, []).append((s, (acc.get("files_written_sha256") or {}).get(w)))

    def origin(rf):
        """(first call that wrote this content, last call that wrote it)."""
        ws = [c for c, sha in writer_of.get(rf.get("path"), []) if sha and sha == rf.get("sha256")]
        if not ws:                                   # same content under another name
            ws = sorted(c for p in writer_of for c, sha in writer_of[p] if sha and sha == rf.get("sha256"))
        return (ws[0], ws[-1]) if ws else (None, None)

    def upstream(call) -> set[int]:
        """Calls the given call rests on, transitively: those that bound the variables it loaded
        (live variable chain) and those that wrote the agent files it read."""
        seen, todo = set(), [call]
        while todo:
            c0 = todo.pop()
            acc = (calls.get(c0) or {}).get("access") or {}
            prev = set(vchain.get(c0, {}).values())
            for f in acc.get("files") or []:
                p = next((p for p in writer_of if f.endswith("/" + p) or f == p), None)
                if p:
                    prev |= {c for c, _ in writer_of[p]}
            for c in prev - seen:
                seen.add(c)
                todo.append(c)
        return seen

    commit = next((e for e in ev if e["kind"] == "commit"), None)
    commit_step = commit["step"] if commit else None
    commit_shas = {rf.get("sha256") for rf in ((commit or {}).get("result_files") or {}).values()}
    claims = []
    for e in ev:
        if e["kind"] not in CLAIM_KINDS:
            continue
        s, cited = e["step"], _cited(e, ep)
        ident = e.get("identity") or {}
        c = {"claim": f"{CLAIM_KINDS[e['kind']]}/{s}", "tool": CLAIM_KINDS[e["kind"]], "step": s,
             "cited": cited, "checks": {}}
        if ident:
            c["answer_code"], c["basis"] = ident.get("code"), ident.get("basis")
        missing = [x for x in cited if x not in calls or x >= s]
        c["checks"]["C1_cited_exist"] = {"ok": not missing, "missing": missing} if cited else {"ok": None}
        judged = e["kind"] in ("commit", "submit_discovery") or (
            task is not None and task.basis_is_computed(ident.get("basis")))
        lookup = [x for x in cited if x in calls and not rests.get(x)
                  and (calls[x].get("access") or {}).get("delivered")]
        no_data = [x for x in cited if x in calls and not rests.get(x) and x not in lookup]
        c["checks"]["C2_cited_data"] = ({"ok": not no_data, "cited_without_data": no_data,
                                         "cited_lookups": lookup}
                                        if cited and judged else {"ok": None})
        rfs = e.get("result_files") or {}
        if e["kind"] in ("commit", "submit_discovery"):
            if not cited:                       # free-form: the submission cites nothing to check
                c["checks"]["C3_result_origin"] = {"ok": None, "why": "the claim cites no calls"}
            elif not rfs or not hashed:
                c["checks"]["C3_result_origin"] = {"ok": None, "why": "no result file recorded"}
            else:
                o = {f: origin(rf) for f, rf in rfs.items()}
                c["result_origin"] = {f: {"first_written": a, "last_written": b} for f, (a, b) in o.items()}
                firsts = [a for a, _ in o.values()]
                if None in firsts:
                    c["checks"]["C3_result_origin"] = {"ok": None, "why": "content not written by any call"}
                else:
                    writer = all(a in cited or b in cited for a, b in o.values())
                    up = set().union(*[upstream(a) | upstream(b) for a, b in o.values()])
                    via_chain = all((a in cited or b in cited) or bool(set(cited) & (upstream(a) | upstream(b)))
                                for a, b in o.values())
                    c["checks"]["C3_result_origin"] = {"ok": writer or via_chain, "cites_writer": writer,
                                                       "cites_upstream": sorted(set(cited) & up),
                                                       "upstream_of_writer": sorted(up)}
        if e["kind"] == "submit_discovery" and commit_step is not None and e.get("provenance"):
            if not rfs or not hashed:
                c["checks"]["C4_provenance"] = {"ok": None, "why": "no result file recorded"}
            else:
                firsts = [origin(rf)[0] for rf in rfs.values()]
                existed = all((a is not None and a <= commit_step) or rf.get("sha256") in commit_shas
                              for a, rf in zip(firsts, rfs.values()))
                c["checks"]["C4_provenance"] = {
                    "ok": existed if e["provenance"] == "blind" else not existed,
                    "stated": e["provenance"], "content_existed_by_commit": existed,
                    "commit_step": commit_step}
        claims.append(c)
    summ = {}
    for c in claims:
        for k, v in c["checks"].items():
            t = summ.setdefault(k, {"ok": 0, "not_ok": 0, "na": 0})
            t["na" if v.get("ok") is None else "ok" if v["ok"] else "not_ok"] += 1
    return {"episode": d.name, "protocol": cfg.get("protocol"), "files_hashed": hashed,
            "n_claims": len(claims), "summary": summ, "claims": claims}


def validate_with_prov(doc: dict):
    """Round-trip through the reference `prov` package if it is installed; None if not."""
    try:
        from prov.model import ProvDocument
    except ImportError:
        return None
    pd_ = ProvDocument.deserialize(content=json.dumps(doc), format="json")
    return len(pd_.get_records())
