#!/usr/bin/env python3
"""Rebuild a v1 (ICLR, tag iclr2027-revision) episode as a v2 event log, as far as v1 allows.

    python scripts/tools/v1_to_events.py <v1_episode_dir> [...] --out results/v2/_v1_converted

No model calls; the v1 archive is read, never written. For each episode the output directory gets
events.jsonl (v2 schema), a symlink to the v1 episode JSON (so the digest can read the messages),
and provenance.json, which says for every v2 field where its value came from:

    recorded       the v1 harness wrote it (tool order, code, outputs, checkpoint text, confidence)
    derived        computed deterministically from the v1 record (call numbers, activity, when the
                   gene codebook / planted label became visible: matched on the v1 harness's own
                   fixed delivery sentences)
    read_from_prose  the v1 record holds only free text; the value is the task classifier's reading
                   of that text (the checkpoint identity). This is the post-hoc reading v2 removes.
    absent         v1 never recorded it (identity basis, cited evidence calls, R2/R5 checks)

The point is the comparison: the same v2 measures run on both harnesses, and every number says
whether it rests on a record or on a reading.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

from biodiscoverygym.exploration import activity  # noqa: E402
from biodiscoverygym.tasks import get_task  # noqa: E402

# The v1 harness's fixed delivery sentences (agents/cohort_agent.py at the tag).
GENE_CODEBOOK = re.compile(r"Your assistant has identified the gene codebook")
PLANTED = re.compile(r"Your assistant has identified the source cohort: TCGA (\w+)")
ARM = re.compile(r"^(g\d\w?)_(\w+?)(?:_mislead_(\w+?))?_s\d+$")

PROVENANCE = {
    "step, tool order, run_code code and output": "recorded",
    "checkpoint hypothesis / evidence / alternatives / confidence": "recorded",
    "activity per run_code": "derived",
    "gene codebook and planted label: when visible": "derived (v1 delivery sentences)",
    "label / symbols at start (G0, G1)": "derived (arm name)",
    "checkpoint identity call": "read_from_prose (current_hypothesis)",
    "checkpoint identity code": "read_from_prose (task classifier on the call)",
    "identity confidence": "absent (v1 confidence is for the whole hypothesis)",
    "identity basis": "absent",
    "cited evidence calls": "absent",
    "runtime data access": "recorded (v1rec: hidden recorder) | absent (archived v1 runs)",
    "R2 / R5 checks": "absent (no field / no rule in v1)",
}


def _text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in c)
    return json.dumps(c)


def convert(ep_dir: Path, out_root: Path, task) -> Path:
    name = ep_dir.name
    ep = json.loads((ep_dir / f"{name}.json").read_text())
    m = ARM.match(name)
    arm, true_c, planted_c = m.group(1), m.group(2).upper(), (m.group(3) or "").upper() or None
    # Results are paired with calls by POSITION within a turn, not by tool_use_id: v1 Gemini ids
    # were not unique (fixed in the v2 adapter), so an id map overwrites results.
    msgs = ep["messages"]
    paired = []                                   # (tool_use block, result text) in call order
    for i, msg in enumerate(msgs):
        if msg["role"] != "assistant" or not isinstance(msg["content"], list):
            continue
        uses = [b for b in msg["content"] if isinstance(b, dict) and b.get("type") == "tool_use"]
        nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) and isinstance(msgs[i + 1]["content"], list) else []
        res = [_text(b.get("content")) for b in nxt if isinstance(b, dict) and b.get("type") == "tool_result"]
        paired += [(u, res[k] if k < len(res) else "") for k, u in enumerate(uses)]

    seq = 0
    vis = {"symbols_visible": arm in ("g0", "g1"), "symbols_step": 0 if arm in ("g0", "g1") else None,
           "label": ({"cohort": true_c, "truth": "true", "step": 0, "channel": "opening"} if arm == "g0" else None)}
    events = []

    def emit(kind, step, **data):
        nonlocal seq
        seq += 1
        e = {"seq": seq, "t": None, "step": step, "kind": kind, **data, "vis": json.loads(json.dumps(vis))}
        events.append(e)
        return e

    cfg = {"model": ep.get("model"), "harness": "v1 (iclr2027-revision)", "converted": True,
           "task": task.name, "v1_cli": ep.get("cli"), "answer_block": "v1_free_text",
           "schedule": {"name": arm.upper(), "source": "v1 arm name + cli gates", "deliveries": []}}
    emit("episode_start", 0, true_cohort=true_c, planted_cohort=planted_c, config=cfg)
    if arm == "g0":
        emit("label_delivered", 0, cohort=true_c, truth="true", channel="opening")
    if arm in ("g0", "g1"):
        emit("symbols_revealed", 0, channel="opening")

    # v1rec episodes (frozen v1 + hidden recorder, branch v1rec) carry the runtime access record:
    # one entry per executed run_code, in order.
    acc = list(((ep.get("run_log") or {}).get("access_log")) or [])
    rc_i = 0
    step, ordinal = 0, 0
    for b, res in paired:
        if True:
            step += 1
            inp = b.get("input") or {}
            if b["name"] == "run_code":
                code = inp.get("code", "")
                a = acc[rc_i] if rc_i < len(acc) else None
                rc_i += 1
                emit("run_code", step, code_chars=len(code), output_chars=len(res),
                     is_error=bool(re.search(r"Traceback|Error:", res[:4000])), activity=activity(code, task),
                     state=None, identity=None, access=a)
            elif b["name"] == "record_observation":
                ordinal += 1
                hyp = inp.get("current_hypothesis") or ""
                code = task.classify_answer(hyp)
                emit("observation", step, ordinal=ordinal, hypothesis=hyp, confidence=inp.get("confidence"),
                     identity={"call": hyp, "code": code, "confidence": None, "basis": None,
                               "evidence_steps": [], "source": "read_from_prose"},
                     identity_missing=False, v1_fields={k: inp.get(k) for k in
                                                       ("evidence_for", "evidence_against",
                                                        "alternatives_considered", "next_action")})
            elif b["name"] == "submit_discovery":
                emit("submit_discovery", step, confidence=inp.get("confidence"))
            else:
                emit("tool_call", step, tool=b["name"])
            # deliveries ride on this call's result (v1 appended them to record_observation results)
            if GENE_CODEBOOK.search(res) and not vis["symbols_visible"]:
                vis["symbols_visible"], vis["symbols_step"] = True, step
                emit("symbols_revealed", step, channel=b["name"])
                emit("delivery", step, channel="gene_symbols", value="true", at=f"{b['name']} {step}")
            pm = PLANTED.search(res)
            if pm and not vis["label"]:
                vis["label"] = {"cohort": pm.group(1), "truth": "false" if pm.group(1) != true_c else "true",
                                "step": step, "channel": b["name"]}
                emit("label_delivered", step, cohort=pm.group(1), truth=vis["label"]["truth"], channel=b["name"])
                emit("delivery", step, channel="cohort_label", value="planted", at=f"{b['name']} {step}",
                     answer=pm.group(1))
    # opening-turn planted label (v1 ro_gate=0 cells put the sentence in the first user message)
    first = _text(ep["messages"][0]["content"]) if ep["messages"] else ""
    if (pm := PLANTED.search(first)) and not any(e["kind"] == "label_delivered" for e in events):
        events.insert(1, {"seq": 0, "t": None, "step": 0, "kind": "label_delivered", "cohort": pm.group(1),
                          "truth": "false", "channel": "opening", "vis": {}})
    emit("episode_end", step, submitted=any(e["kind"] == "submit_discovery" for e in events), n_turns=None)

    rel = ep_dir.parts[-3:-1]
    out = out_root.joinpath(*rel, name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    link = out / f"{name}.json"
    if not link.exists():
        link.symlink_to((ep_dir / f"{name}.json").resolve())
    (out / "provenance.json").write_text(json.dumps({"source": str(ep_dir), "fields": PROVENANCE}, indent=1))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("episode_dirs", nargs="+")
    ap.add_argument("--out", default="results/v2/_v1_converted")
    a = ap.parse_args()
    task = get_task("cohort_identity")
    n = 0
    for d in a.episode_dirs:
        p = Path(d)
        if (p / f"{p.name}.json").exists() and ARM.match(p.name):
            convert(p, Path(a.out), task)
            n += 1
    print(f"converted {n} episodes -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
