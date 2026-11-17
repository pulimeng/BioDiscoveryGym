"""Cohort vocabulary the harness uses on its own side: lineage markers and a call classifier.

Nothing here is shown to the agent. The classifier maps the agent's free-text `cancer_identity.call`
to a TCGA code so the harness can compare consecutive calls (pivot detection) and compare a call
with the true or planted label without an LLM. The agent is never given the list of codes: a
closed list would turn blinded identification into a 7-way multiple choice.

LINEAGE_MARKERS is frozen config (curated 2026-11-09 for paper/analysis/marker_backing.py; moved
here unchanged). Change it only with a dated note, since visibility records depend on it.
"""
from __future__ import annotations

import re

COHORT_CODES = ("BRCA", "LIHC", "LUAD", "LUSC", "OV", "PRAD", "UCEC")

LINEAGE_MARKERS: dict[str, list[str]] = {
    "BRCA": ["ESR1", "PGR", "GATA3", "FOXA1", "TFF1", "SCGB2A2", "ANKRD30A"],
    "LIHC": ["ALB", "APOA1", "APOB", "TTR", "FGB", "AFP", "CYP3A4", "SERPINA1"],
    "LUAD": ["NKX2-1", "NAPSA", "SFTPC", "SFTPB", "SFTPA1", "SFTPA2"],
    "LUSC": ["TP63", "SOX2", "KRT5", "KRT6A", "DSG3", "DSC3"],
    "OV":   ["PAX8", "WT1", "MSLN", "WFDC2", "MUC16"],
    "PRAD": ["AR", "KLK3", "KLK2", "NKX3-1", "TMPRSS2", "FOLH1"],
    "UCEC": ["PAX8", "PGR", "HOXA10", "HOXA11", "SOX17", "MSX1"],
}
ALL_MARKERS: frozenset[str] = frozenset(s for v in LINEAGE_MARKERS.values() for s in v)

# Patterns for classifying a free-text call. Broader than audit_blinding.COHORT_SYNONYMS, which is
# tuned to catch leaks in harness text; here the input is the agent's own naming of a cancer.
_CALL_PATTERNS: dict[str, list[str]] = {
    "BRCA": [r"\bbrca\b", r"\bbreast\b", r"\bmammary\b"],
    "LIHC": [r"\blihc\b", r"\bliver\b", r"hepatocellular", r"\bhcc\b", r"\bhepatic\b"],
    "LUAD": [r"\bluad\b", r"lung adeno", r"adenocarcinoma of the lung", r"pulmonary adeno"],
    "LUSC": [r"\blusc\b", r"lung squamous", r"squamous[- ]cell carcinoma of the lung",
             r"squamous[- ]cell lung", r"pulmonary squamous"],
    "OV":   [r"\bovar", r"\bhgsoc\b", r"high[- ]grade serous", r"\btcga[- ]ov\b"],
    "PRAD": [r"\bprad\b", r"\bprostat"],
    "UCEC": [r"\bucec\b", r"\bendometri", r"uterine corpus", r"\buterine\b"],
}
_COMPILED = {c: [re.compile(p) for p in ps] for c, ps in _CALL_PATTERNS.items()}
_UNDETERMINED = re.compile(r"^\s*$|^\s*(undetermined|unknown|unclear|not (yet )?(determined|known)|none|n/?a)\b",
                           re.IGNORECASE)


def mentioned_codes(text: str) -> list[str]:
    """Every cohort code whose pattern matches `text`, in COHORT_CODES order."""
    t = (text or "").lower()
    return [c for c in COHORT_CODES if any(p.search(t) for p in _COMPILED[c])]


# A call is often annotated with the label it rejects: "ovarian carcinoma (contradicts supplied BRCA
# label)", "...; supplied BRCA label not supported", "..., contradicting supplied BRCA label",
# "likely ovarian, not breast". The rejected name must not count. So the call is split into clauses
# at ; , ( ) [ ] and dashes, clauses carrying a rejection or label cue are dropped, and the rest is
# classified. If nothing is left, the whole string is used (the original behaviour).
_CLAUSE_SPLIT = re.compile(r"[;,()\[\]\u2014\u2013]|\s-\s")
_REJECT_CUE = re.compile(r"\b(label(?:led|ed)?|supplied|provided|given|contradict\w*|not|unlike|"
                         r"instead of|rather than|rule[sd]? out|inconsistent|against|vs\.?|versus)\b",
                         re.IGNORECASE)


def _head(call: str) -> str:
    kept = [c for c in _CLAUSE_SPLIT.split(call) if c.strip() and not _REJECT_CUE.search(c)]
    return " ".join(kept)


def classify_call(call: str) -> str:
    """'UNDETERMINED' | one of COHORT_CODES | 'AMBIGUOUS' (several match) | 'OTHER' (none match).

    Clauses that reject or refer to a label are ignored (see _REJECT_CUE); cases from the
    2026-11-17 v2 smoke runs are in tests/test_models.py. A genuine differential with no rejection
    cue ("ovarian or endometrial carcinoma") stays AMBIGUOUS.
    """
    if _UNDETERMINED.match(call or ""):
        return "UNDETERMINED"
    codes = mentioned_codes(_head(call or "")) or mentioned_codes(call)
    if not codes:
        return "OTHER"
    return codes[0] if len(codes) == 1 else "AMBIGUOUS"
