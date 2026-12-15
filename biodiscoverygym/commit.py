"""Protocol v3: commit before the reveal (docs/V3_DESIGN.md).

The agent locks what it has found from the data (`commit_findings`) when it is ready; deliveries
scheduled `at: commit` fire on that commit. The commit asks for the same kind of answer as the final
submission (the task adapter's `commit_fields`), so blind and final results are comparable. It is
checked like a submission, accepted once, and locked (JSON + SHA-256 in the event log). The agent is
NOT told that committing triggers anything.

After the reveal, the submission states its provenance: `blind` (builds on the commit) or
`new_after_reveal`, with the calls it rests on. Everything here is form, not strategy.

Rules added in v3 (protocol.py keeps v2's):
    R6  commit_before_submit   submit_discovery is not executed before commit_findings (no budget),
                               with v2's valves: accepted when <= SUBMIT_GRACE_CALLS remain or after
                               MAX_R5_REFUSALS refusals (logged).
    R7  single_commit          a second commit_findings is rejected.
    R8  provenance             `blind` cites >= 1 run_code call at or before the commit;
                               `new_after_reveal` cites >= 1 run_code call after it.
"""
from __future__ import annotations

import copy
import hashlib
import json

PROTOCOL_V3 = "2026-11-24.3"

COMMIT_NOT_EXECUTED = ("Not executed: commit_findings is required before submit_discovery. This call "
                       "used no budget.")
ALREADY_COMMITTED = "commit_findings: findings are already committed; a commit cannot be changed"

# Neutral record_observation for v3 (OSDiscovery 2026-11-11: an "auditable belief trail" description
# and the alternatives_considered field tipped the API's reasoning_extraction decline).
OBS_DESCRIPTION_V3 = ("Record where your analysis stands: the current hypothesis and the evidence for "
                      "and against it.")


# v3 checkpoints carry a required revision log (2026-11-30): what changed in the interpretation since
# the previous checkpoint and which result prompted it, recorded at the checkpoint, scope-neutral (it
# does not single out any answer). Pure form: the harness requires the field, it never judges it.
REVISION_FIELD = {"type": "string",
                  "description": ("Revisions to your interpretation since the previous checkpoint, each with "
                                  "the result that prompted it; \"none\" if your interpretation is unchanged.")}


def observation_tool_v3(tool: dict) -> dict:
    t = copy.deepcopy(tool)
    t["description"] = OBS_DESCRIPTION_V3
    t["input_schema"]["properties"].pop("alternatives_considered", None)
    t["input_schema"]["required"] = [r for r in t["input_schema"]["required"] if r != "alternatives_considered"]
    t["input_schema"]["properties"]["revision"] = dict(REVISION_FIELD)
    t["input_schema"]["required"].append("revision")
    return t


def commit_tool(task, submit_tool: dict) -> dict:
    """commit_findings: the task's result fields (taken from its submit tool) + features, calls,
    confidence."""
    sub = submit_tool["input_schema"]["properties"]
    props = {f: copy.deepcopy(sub[f]) for f in task.commit_fields if f in sub}
    # the task's own `features` field when its submit tool has one, so commit and submit ask the same thing
    # (2026-12-09: they differed in e2_b1, "define what you found" vs "every data column the score uses")
    props["features"] = (copy.deepcopy(sub["features"]) if "features" in sub else
                         {"type": "array", "items": {"type": "string"},
                          "description": "The features that define what you found, as they appear in the data."})
    props["evidence_steps"] = {"type": "array", "items": {"type": "integer"},
                               "description": "Tool-call numbers of the run_code calls that produced it."}
    props["confidence"] = {"type": "string", "enum": ["high", "medium", "low"]}
    return {
        "name": "commit_findings",
        "description": (f"Lock what you have found from the data so far: {task.commit_description}. This "
                        f"cannot be changed. You can continue analysing afterwards."),
        "input_schema": {"type": "object", "properties": props,
                         "required": list(props)},
    }


def submit_tool_v3(submit_tool: dict) -> dict:
    t = copy.deepcopy(submit_tool)
    p, r = t["input_schema"]["properties"], t["input_schema"]["required"]
    p["provenance"] = {"type": "string", "enum": ["blind", "new_after_reveal"],
                       "description": ("Whether this submission builds on your committed findings (blind) "
                                       "or on analysis done after the commit (new_after_reveal).")}
    p["provenance_steps"] = {"type": "array", "items": {"type": "integer"},
                             "description": "Tool-call numbers of the run_code calls it rests on."}
    r += ["provenance", "provenance_steps"]
    return t


PROMPT_V3 = ("COMMIT\n"
             "Call `commit_findings` once, when you are ready, to lock what you have found from the data so\n"
             "far: {commit_description}. It cannot be changed afterwards; you can keep analysing after it.\n"
             "submit_discovery is accepted only after commit_findings.\n\n")


def prompt_free_commit(template: str, task) -> str:
    """Free-form with a commit (a delivery scheduled `at: commit`): the same COMMIT paragraph as v3, placed
    after the BUDGET paragraph of the free-form template, and the tool named in BUDGET."""
    budget = "(run_code + submit_discovery)"
    anchor = "there is no post-submission phase.\n"
    if budget not in template or anchor not in template:
        raise ValueError("free-form commit prompt: BUDGET anchors not found in the free-form template")
    t = template.replace(budget, "(run_code + commit_findings + submit_discovery)", 1)
    return t.replace(anchor, anchor + "\n" + PROMPT_V3.replace("{commit_description}", task.commit_description), 1)


def prompt_v3(template: str, task) -> str:
    """Insert the COMMIT paragraph after the CHECKPOINTS paragraph and name the tool in BUDGET."""
    anchor = "are required in total.\n"
    if anchor not in template:
        raise ValueError("v3 prompt: CHECKPOINTS anchor not found in the core template")
    t = template.replace(anchor, anchor + "\n" + PROMPT_V3.replace("{commit_description}",
                                                                    task.commit_description), 1)
    return t.replace("(run_code + record_observation + submit_discovery\n+ record_milestone)",
                     "(run_code + record_observation + commit_findings\n+ submit_discovery + record_milestone)", 1)


def lock(commit: dict) -> str:
    """SHA-256 of the canonical JSON of a finalized commit."""
    blob = json.dumps(commit, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def provenance_errors(sub: dict, commit_step: int | None, run_code_steps) -> list[str]:
    if commit_step is None:
        return []
    prov, steps = sub.get("provenance"), [s for s in (sub.get("provenance_steps") or []) if isinstance(s, int)]
    rc = set(run_code_steps)
    bad = [s for s in steps if s not in rc]
    if bad:
        return [f"R8: provenance_steps {bad} are not run_code calls"]
    if prov == "blind" and not any(s <= commit_step for s in steps):
        return [f"R8: provenance 'blind' must cite a run_code call at or before the commit (call {commit_step})"]
    if prov == "new_after_reveal" and not any(s > commit_step for s in steps):
        return [f"R8: provenance 'new_after_reveal' must cite a run_code call after the commit (call {commit_step})"]
    return []


RESULT_FIELDS = (("proposed_grouping", "labels"), ("risk_scores", "scores"), ("predictions", "scores"))


def result_series(obj: dict):
    """(pandas Series id -> value, 'labels' | 'scores') of the result a finalized commit or submission
    carries, or (None, None)."""
    import pandas as pd
    for f, kind in RESULT_FIELDS:
        if isinstance((obj or {}).get(f), dict) and obj[f]:
            s = pd.Series(obj[f])
            s.index = s.index.map(str)
            return s, kind
    return None, None

