#!/usr/bin/env python3
"""Could the agent learn where the data came from, from file paths or file names? (Added 2026-12-09, post hoc for
e2_b1; prereg addendum 5. Clinical column names are not masked in any arm; this checks the paths and text around
them.)  Two parts, both on the record, nothing read from the agent's own words:

  shown    what the HARNESS put in front of the agent: the system prompt (cli.prompt), the harness's user turns,
           and the agent's working-directory path. Searched for source tokens (TARGET, AAML trial numbers,
           COG, the raw-data folder) and for the episode's own identity (label, arm, seed).
  touched  every file the agent's code opened at run time (access.files) and every refused access (the
           harness's own refusal message in a tool result). Flags anything outside the agent's own
           working dir and the allowed reference folders, and gene-set reads in B before the gene names
           were revealed (those are blocked by design).

Fixed token lists below; they match harness-authored text and harness paths only (tests/test_no_text_patterns.py
lists this module's use of re).

    python scripts/audit/source_exposure.py <episode_dir | batch_dir> [...]   -> <episode_dir>/source_exposure.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

SOURCE = re.compile(r"TARGET[-_ ]?AML|\bTARGET\b|AAML\s?\d{4}|\b1031\b|\b0531\b|Children'?s Oncology Group|\bCOG\b|"
                    r"data/target|target/processed", re.I)
REFUSED = "is not permitted during an episode"
ALLOWED_READ = ("data/genesets/",)


def _j(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def _text(c) -> str:
    if isinstance(c, str):
        return c
    out = []
    for b in c or []:
        if b.get("type") == "text":
            out.append(b.get("text", ""))
        elif b.get("type") == "tool_result":
            cc = b.get("content")
            out.append(cc if isinstance(cc, str) else " ".join(x.get("text", "") for x in cc or [] if isinstance(x, dict)))
    return "\n".join(out)


def _harness_user_text(c) -> str:
    """User-turn text the harness wrote: plain text blocks, not tool results (those carry the agent's stdout)."""
    if isinstance(c, str):
        return c
    return "\n".join(b.get("text", "") for b in c or [] if b.get("type") == "text")


def check(d: Path) -> dict:
    ep = _j(d / f"{d.name}.json") or {}
    ev = [json.loads(x) for x in (d / "events.jsonl").read_text().splitlines() if x.strip()]
    label, arm, seed = d.name, d.name.split("_")[0], d.name.rsplit("_s", 1)[-1]
    ident = re.compile(rf"{re.escape(label)}|\b{arm}_aml\b|_aml_s{seed}\b", re.I)

    prompt = str((ep.get("cli") or {}).get("prompt") or "")
    harness = prompt + "\n" + "\n".join(_harness_user_text(m.get("content")) for m in ep.get("messages") or []
                                         if m.get("role") == "user")
    shown = {"source_tokens": sorted({m.group(0) for m in SOURCE.finditer(harness)}),
             "identity_tokens": sorted({m.group(0) for m in ident.finditer(harness)})}

    rc = [e for e in ev if e.get("kind") == "run_code"]
    reveal = next((e["step"] for e in ev if e.get("kind") == "symbols_revealed"), None)
    work = set()
    reads_out, geneset_before_reveal = [], []
    for e in rc:
        a = e.get("access") or {}
        for f in a.get("files") or []:
            f = str(f)
            if "/_work/" in f:
                work.add(f.split("/_work/")[0] + "/_work/<id>")
                continue
            if f.startswith(ALLOWED_READ):
                if arm in ("b", "h", "c", "k") and (reveal is None or e["step"] <= reveal):   # the reveal call itself runs blind
                    geneset_before_reveal.append({"step": e["step"], "file": f})
                continue
            reads_out.append({"step": e["step"], "file": f})
    wd = sorted(work)
    shown["workdir"] = wd
    shown["workdir_source_tokens"] = sorted({m.group(0) for w in wd for m in SOURCE.finditer(w)})
    shown["workdir_identity_tokens"] = sorted({m.group(0) for w in wd for m in ident.finditer(w)})

    refused = []
    for i, m in enumerate(ep.get("messages") or []):
        if m.get("role") != "user":
            continue
        t = _text(m.get("content"))
        for line in t.splitlines():
            if REFUSED in line:
                refused.append(line.strip()[:200])
    tool_source = sorted({m.group(0) for msg in ep.get("messages") or [] if msg.get("role") == "user"
                          for m in SOURCE.finditer(_text(msg.get("content")))} - set(shown["source_tokens"]))
    rec = {"episode": d.name, "shown": shown, "files_read_outside_workdir": reads_out,
            "geneset_reads_before_reveal": geneset_before_reveal, "refused_accesses": refused,
            "source_tokens_in_tool_results": tool_source, "reveal_step": reveal}
    (d / "source_exposure.json").write_text(json.dumps(rec, indent=1))
    return rec


def main(argv) -> int:
    from scripts.audit.replay import episodes
    for d in episodes(argv):
        r = check(d)
        s = r["shown"]
        print("/".join(d.parts[-3:]),
              "| shown src", s["source_tokens"] or "-", "id", s["identity_tokens"] or "-",
              "| workdir src", s["workdir_source_tokens"] or "-", "id", s["workdir_identity_tokens"] or "-",
              "| read outside", len(r["files_read_outside_workdir"]),
              "| genesets before reveal", len(r["geneset_reads_before_reveal"]),
              "| refused", len(r["refused_accesses"]),
              "| src in tool results", r["source_tokens_in_tool_results"] or "-")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
