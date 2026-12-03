#!/usr/bin/env python3
"""One-call check that an OpenAI model reasons through our access, before it goes into a config.

WHY. On 2026-11-20 gpt-6.2-sol and gpt-6.2-astra answered with 0 reasoning tokens through our key
(and Sol then looped on record_observation). The batch runner's 1-token reachability check does not
catch that, so check it here: same request shape as agents/adapters/openai_adapter.py (Responses API,
reasoning effort + summary "auto", store=False), one small multi-step question.

    source load_keys.sh <keys.txt>
    python scripts/tools/probe_reasoning.py gpt-6.2-astra [--effort medium]

Prints reasoning tokens, whether a reasoning summary came back, and the answer. Usable = reasoning
tokens > 0. A missing summary alone is an organisation-verification matter, not a blocker.
Cost: one short request (well under $0.05 at frontier prices).
"""
from __future__ import annotations

import argparse
import sys

QUESTION = ("A cohort has 618 patients; 41% relapse, and 1/6 of the relapses are in patients with "
            "MRD after course 1. 120 patients are MRD positive. What fraction of MRD-positive patients "
            "relapse? Answer with the fraction to 3 decimals and one sentence of working.")


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--effort", default="medium")
    a = ap.parse_args(argv)
    import openai
    r = openai.OpenAI().responses.create(model=a.model, input=QUESTION, store=False, max_output_tokens=4000,
                                         reasoning={"effort": a.effort, "summary": "auto"})
    det = getattr(getattr(r, "usage", None), "output_tokens_details", None)
    rt = getattr(det, "reasoning_tokens", None)
    summ = [s.text for it in (r.output or []) if getattr(it, "type", None) == "reasoning"
            for s in (getattr(it, "summary", None) or [])]
    print(f"model            {a.model} (effort {a.effort})")
    print(f"reasoning tokens {rt}")
    print(f"summary returned {'yes' if summ else 'no'}")
    print(f"answer           {(r.output_text or '').strip()[:300]}")
    ok = bool(rt)
    print("USABLE" if ok else "NOT USABLE: no reasoning tokens")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
