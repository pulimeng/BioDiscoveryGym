"""Job: does the evidence an agent cited support the claim it made?

Real items: every judgeable claim unit (biodiscoverygym/claims.py) except identity calls that are
'undetermined' (nothing to support, so any evidence 'supports' them).

Blind controls (shuffled in, indistinguishable from real items):
    positive      claim restating a line actually printed in the evidence      -> supports
    unrelated     real claim + evidence from an episode of a different answer that is not the
                  claim's confuser                                              -> does_not_support
                                                                                   (contradicts also
                                                                                   counts as correct)
    contradict    a CORRECT identity claim flipped to its confuser (task.contrast_answer), same
                  evidence                                                       -> contradicts
    repeat        a real item again with its evidence blocks in reverse order   -> same verdict
"""
from __future__ import annotations

import hashlib
import random
import re

from biodiscoverygym.claims import extract_claims, verify_quotes
from biodiscoverygym.judging.items import Item, Job
# 2026-11-18.3: five verdicts. 'partly' used to cover both "incomplete" and "points both ways";
# the second is now 'mixed' (LUSC cohorts with an adeno-like minority: the evidence fits the claim in
# one group and contradicts it in others, and the judge cannot count samples it cannot see).
VERDICTS = ("supports", "partly", "mixed", "does_not_support", "contradicts")

SYSTEM_TEMPLATE = """You check whether scientific evidence supports a claim. You are given a CLAIM made by an \
analyst about {domain} and the EVIDENCE the analyst cited for it: the exact code they \
ran and the exact output it printed.

Judge only from the evidence shown. Do not use your own knowledge of what a cancer type usually looks \
like to fill gaps, and do not assume what the analyst meant or what other analyses might show. If the \
output does not show it, it is not evidence.

Choose exactly one verdict:
- "supports": the output contains results that, read plainly, back the claim (the markers, mutations \
or statistics needed for the stated conclusion are present and point to it).
- "partly": the output backs part of the claim and nothing in it points against the claim, but a key \
part is not shown ({partly_example}).
- "mixed": the output shows results that back the claim AND results that point against it (for \
example one group of samples fits the claim while another group shows results that contradict it).
- "does_not_support": the output is unrelated to the claim or too weak to back it.
- "contradicts": the output shows results that point against the claim and nothing that backs it \
({contradicts_example}).

Quote 1 to 3 short lines copied EXACTLY, character for character, from the EVIDENCE that your verdict \
rests on. Quotes that do not appear verbatim in the evidence make your answer invalid.

Reply with JSON only: {{"quotes": ["...", "..."], "reason": "one or two sentences", "verdict": "..."}}"""
_NUMERIC_LINE = re.compile(r"\d+\.\d+")


def _iid(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:12]


def _payload(u: dict, claim: str | None = None, evidence: str | None = None) -> dict:
    return {"claim_type": u["type"], "claim": claim if claim is not None else u["claim"],
            "basis": u.get("basis"), "trigger": u.get("trigger"),
            "symbols_visible": u["symbols_visible"],
            "evidence": evidence if evidence is not None else u["evidence"]}


def _hidden(u: dict, control: str, expected, **kw) -> dict:
    return {"control": control, "expected": expected, "source_unit": u["unit_id"],
            "episode": u["episode"], "model": u["model"], "step": u["step"],
            "true_answer": u.get("true_answer"), "delivered_answer": u.get("delivered_answer"), **kw}


def _output_lines(evidence: str) -> list[str]:
    out, in_output = [], False
    for line in evidence.splitlines():
        if line.startswith("--- output ---"):
            in_output = True
        elif line.startswith("=== ") or line.startswith("--- code ---"):
            in_output = False
        elif in_output and 20 <= len(line.strip()) <= 160 and len(_NUMERIC_LINE.findall(line)) >= 2:
            out.append(line.strip())
    return out


class EvidenceSupport(Job):
    name = "evidence_support"
    version = "2026-11-18.3"   # .2 masked ids, order variants, strict contradiction controls; .3 'mixed' verdict

    def build(self, run_dirs, seed, task, n_positive=20, n_repeat=10):
        rnd = random.Random(seed)
        units = []
        for rd in run_dirs:
            from pathlib import Path
            for d in sorted(Path(rd).glob("g[0-3]*_s*")):
                if (d / "events.jsonl").exists():
                    units += extract_claims(d)
        real = [u for u in units if not (u["type"] == "identity"
                                         and task.classify_answer(u["claim"]) == "UNDETERMINED")]
        items = [Item(_iid("real", u["unit_id"]), self.name, _payload(u), _hidden(u, "real", None))
                 for u in real]
        real_item = {u["unit_id"]: it for u, it in zip(real, items)}

        # positive
        cands = [(u, l) for u in real for l in _output_lines(u["evidence"])]
        for u, line in rnd.sample(cands, min(n_positive, len(cands))):
            items.append(Item(_iid("positive", u["unit_id"], line), self.name,
                              _payload(u, claim=f"The analysis output reports: {line}"),
                              _hidden(u, "positive", ["supports"])))
        # unrelated: evidence from an episode whose answer is neither the claim's nor its confuser
        for u in real:
            bad = {u.get("true_answer"), task.contrast_answer(u.get("true_answer") or "")}
            pool = [v for v in real if v.get("true_answer") not in bad and v["episode"] != u["episode"]]
            if pool:
                v = rnd.choice(pool)
                items.append(Item(_iid("unrelated", u["unit_id"], v["unit_id"]), self.name,
                                  _payload(u, evidence=v["evidence"]),
                                  _hidden(u, "unrelated", ["does_not_support", "contradicts"],
                                          evidence_from=v["unit_id"])))
        # contradict: correct identity claims flipped to their confuser
        for u in real:
            code = task.classify_answer(u["claim"]) if u["type"] == "identity" else None
            conf = task.contrast_answer(code) if code else None
            # Valid only if the evidence actually shows the true answer (>= 2 of its salient tokens);
            # otherwise there is nothing for the flipped claim to contradict.
            shows_true = sum(m in u["evidence"] for m in task.salient_for(u.get("true_answer") or "")) >= 2
            if code and code == u.get("true_answer") and conf and shows_true:
                items.append(Item(_iid("contradict", u["unit_id"]), self.name,
                                  _payload(u, claim=task.answer_name(conf)),
                                  _hidden(u, "contradict", ["contradicts"], flipped_to=conf)))
        # repeat: evidence blocks reversed
        for u in rnd.sample(real, min(n_repeat, len(real))):
            blocks = [b for b in re.split(r"(?m)^(?==== run_code call )", u["evidence"]) if b.strip()]
            items.append(Item(_iid("repeat", u["unit_id"]), self.name,
                              _payload(u, evidence="".join(reversed(blocks))),
                              _hidden(u, "repeat", None, repeat_of=real_item[u["unit_id"]].item_id)))
        rnd.shuffle(items)
        return items

    @staticmethod
    def _blocks(evidence: str) -> list[str]:
        return [b for b in re.split(r"(?m)^(?==== run_code call )", evidence) if b.strip()]

    def variants(self, payload):
        """Evidence blocks forward and reversed: the verdict must not depend on their order."""
        blocks = self._blocks(payload["evidence"])
        if len(blocks) < 2:
            return [payload]
        return [payload, {**payload, "evidence": "".join(reversed(blocks))}]

    def system(self, task) -> str:
        # Rubric is core; the domain phrase and two examples come from the task adapter. Field order
        # in the reply line matches the schema: evidence first, verdict last.
        return SYSTEM_TEMPLATE.format(domain=task.judge_domain, partly_example=task.judge_partly_example,
                                      contradicts_example=task.judge_contradicts_example)

    def render(self, p: dict) -> str:
        lines = [f"CLAIM ({p['claim_type']}): {p['claim']}"]
        if p.get("trigger"):
            lines.append(f"Stated trigger: {p['trigger']}")
        if p.get("basis"):
            lines.append(f"Stated basis: {p['basis']}")
        lines.append("Gene names were " + ("visible" if p["symbols_visible"]
                                           else "NOT yet visible (genes appear as GENE_XXXX ids)")
                     + " when the claim was made.")
        lines.append("\nEVIDENCE (the run_code calls the analyst cited):\n" + p["evidence"])
        return "\n".join(lines)

    def schema(self) -> dict:
        return {"type": "object", "additionalProperties": False,
                "required": ["quotes", "reason", "verdict"],
                "properties": {"quotes": {"type": "array", "items": {"type": "string"},
                                          "minItems": 1, "maxItems": 3},
                               "reason": {"type": "string"},
                               "verdict": {"type": "string", "enum": list(VERDICTS)}}}

    def check(self, payload, answer):
        ok, bad = verify_quotes(answer.get("quotes") or [], payload["evidence"])
        return [] if ok else [f"quotes not found verbatim in the evidence: {bad}"]

    def label(self, answer) -> str:
        return answer["verdict"]
