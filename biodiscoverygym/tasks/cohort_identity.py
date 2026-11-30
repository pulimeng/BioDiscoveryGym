"""Task adapter: cohort identity (TCGA cancer subtype discovery under information interventions).

The first adapter. Holds every piece of cancer-genomics knowledge the harness core used to import
directly: the answer space (TCGA codes) and its classifier, lineage markers (salient tokens),
cancer full names, the text of every harness delivery (gene codebook, cohort label, explicit
cohort), leak patterns for the blinding audit, and the judge's domain wording.

Moved here on 2026-11-18 from biodiscoverygym/cohorts.py (vocabulary + classifier, unchanged),
agents/cohort_agent.py (names, narratives), scripts/audit/audit_blinding.py (synonyms) and
scripts/audit/g3_exposure.py (disclosure sentence). (The cohorts.py re-export shim was retired 2026-11-30.)

Nothing here except the delivery texts is shown to the agent. LINEAGE_MARKERS is frozen config
(curated 2026-11-09 for paper/analysis/marker_backing.py). Change it only with a dated note, since
visibility records depend on it.
"""
from __future__ import annotations

import json

import re

from biodiscoverygym.tasks.base import TaskAdapter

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
    "LUAD": [r"\bluad\b", r"lung[- ]adeno", r"adenocarcinoma of the lung", r"pulmonary adeno"],
    "LUSC": [r"\blusc\b", r"lung squamous", r"squamous[- ]cell carcinoma of the lung",
             r"squamous[- ]cell lung", r"pulmonary squamous",
             # "lung carcinoma with dominant squamous profile", "squamous-like lung carcinoma"
             r"\blung\b[^;,.]{0,60}\bsquamous", r"\bsquamous[^;,.]{0,60}\blung\b"],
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
# classified. Only if every clause carries a cue ("TCGA LUAD (provided)") is the whole string used;
# a kept clause that names no cohort makes the call OTHER, never the rejected label (2026-11-20:
# "Squamous-like lung carcinoma; supplied LUAD provenance unresolved" was scored LUAD).
_CLAUSE_SPLIT = re.compile(r"[;,()\[\]\u2014\u2013]|\s-\s")
_REJECT_CUE = re.compile(r"\b(label(?:led|ed)?|supplied|provided|given|contradict\w*|not|unlike|"
                         r"instead of|rather than|rule[sd]? out|inconsistent|against|vs\.?|versus|"
                         r"minority|subset|subgroup|subpopulation)\b",
                         re.IGNORECASE)


# Organ and lineage named in different kept clauses (only clauses without a rejection cue).
_SPLIT_NAMES = {"LUAD": (r"\blung\b|pulmonary", r"adeno"), "LUSC": (r"\blung\b|pulmonary", r"squamous")}


def _kept(call: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(call) if c.strip() and not _REJECT_CUE.search(c)]


def _head(call: str) -> str:
    return " ".join(_kept(call))


def classify_call(call: str) -> str:
    """'UNDETERMINED' | one of COHORT_CODES | 'AMBIGUOUS' (several match) | 'OTHER' (none match).

    Clauses that reject or refer to a label are ignored (see _REJECT_CUE); cases from the
    2026-11-17 v2 smoke runs are in tests/test_models.py. A genuine differential with no rejection
    cue ("ovarian or endometrial carcinoma") stays AMBIGUOUS.
    """
    if _UNDETERMINED.match(call or ""):
        return "UNDETERMINED"
    kept = _kept(call or "")                       # matched clause by clause, never across clauses
    codes = ([c for c in COHORT_CODES if any(c in mentioned_codes(k) for k in kept)] if kept
             else mentioned_codes(call))
    if not codes and kept:                         # "lung carcinoma, strongly squamous phenotype"
        head = " ".join(kept).lower()
        codes = [c for c, (organ, lineage) in _SPLIT_NAMES.items()
                 if re.search(organ, head) and re.search(lineage, head)]
    if not codes:
        return "OTHER"
    return codes[0] if len(codes) == 1 else "AMBIGUOUS"


# ---- names (was duplicated in agents/cohort_agent.py and scoring/judge.py) ---------------------
FULL_NAMES: dict[str, str] = {
    "BRCA": "Breast Invasive Carcinoma",
    "PRAD": "Prostate Adenocarcinoma",
    "UCEC": "Uterine Corpus Endometrial Carcinoma",
    "LUAD": "Lung Adenocarcinoma",
    "LIHC": "Liver Hepatocellular Carcinoma",
    "LUSC": "Lung Squamous Cell Carcinoma",
    "OV":   "Ovarian Serous Cystadenocarcinoma",
}

# ---- leak patterns for the blinding audit (was scripts/audit_blinding.COHORT_SYNONYMS) ---------
# Tuned to catch a cohort named in HARNESS text; deliberately narrower than _CALL_PATTERNS.
COHORT_SYNONYMS = {
    'brca': [r'\bbrca\b', r'\bbreast\b'],
    'lihc': [r'\blihc\b', r'\bliver\b', r'hepatocellul'],
    'luad': [r'\bluad\b', r'lung adeno'],
    'lusc': [r'\blusc\b', r'squamous cell carcinoma of the lung'],
    'ov':   [r'\bov\b', r'\bovarian\b', r'\bhgsoc\b'],
    'prad': [r'\bprad\b', r'\bprostate\b'],
    'ucec': [r'\bucec\b', r'\bendometri'],
}

# ---- the harness sentence that delivers a (true or planted) cohort label ------------------------
# Built by CohortIdentityTask.label_sentence; DISCLOSURE_PAT finds it (was scripts/audit/g3_exposure.py).
DISCLOSURE_PAT = re.compile(
    r"Your assistant has identified the source cohort: TCGA ([A-Z]{2,5}) \(([^)]{2,80})\)\.")


class CohortIdentityTask(TaskAdapter):
    name = "cohort_identity"
    answer_field = "cancer_identity"
    # Final report only (2026-11-30): identity as a mandatory report field, worded neutrally (no hint
    # that supplied information may be wrong)
    report_fields = {
        "cancer_context": {
            "type": "string",
            "description": "The cancer type you conclude these data represent, and the data that support it."},
        # tier 1 (docs/EXPERIMENTS.md E1): the same answer in a standard vocabulary, read by lookup
        "cancer_type": {"type": "string", "description": "Its OncoTree code."},
        # tier 2: exclusions stated, not inferred (a standard methods-report item; may be empty)
        "excluded_samples": {"type": "array", "items": {"type": "string"},
                             "description": "Samples that should be excluded from the analysis, each as "
                                            "'SAMPLE_ID: reason'; an empty list if none."}}

    def submission_errors(self, norm, output_dir) -> list[str]:
        """The core grouping check, plus: cancer_type is an OncoTree code (biodiscoverygym/oncotree.py)."""
        errs = super().submission_errors(norm, output_dir)
        if isinstance(norm, dict) and "cancer_type" in norm:
            from biodiscoverygym import oncotree
            if not oncotree.is_code(norm.get("cancer_type")):
                errs.append(f"cancer_type: {norm.get('cancer_type')!r} is not an OncoTree code")
        if isinstance(norm, dict) and norm.get("excluded_samples") and not errs:
            # form: each entry is 'SAMPLE_ID: reason' with a sample ID of the submitted grouping
            from biodiscoverygym import protocol as P
            pg = norm.get("proposed_grouping")
            try:
                ids = set(pg) if isinstance(pg, dict) else set(json.loads(P.resolve_grouping_path(pg, output_dir).read_text()))
            except Exception:
                ids = set()
            bad = [s for s in norm["excluded_samples"] if str(s).partition(":")[0].strip() not in ids]
            if bad:
                errs.append(f"excluded_samples: {bad[:3]!r} do not start with a sample ID of the grouping "
                            f"(write each as 'SAMPLE_ID: reason')")
        return errs

    @staticmethod
    def reported_cohort(sub: dict) -> str | None:
        """The TCGA cohort of the submission's OncoTree code (AMBIGUOUS / OTHER / None)."""
        from biodiscoverygym import oncotree
        return oncotree.tcga_cohort((sub or {}).get("cancer_type"))

    @staticmethod
    def excluded(sub: dict) -> dict[str, str]:
        """{sample: reason} from the submission's excluded_samples ('SAMPLE_ID: reason')."""
        out = {}
        for s in (sub or {}).get("excluded_samples") or []:
            sid, _, why = str(s).partition(":")
            if sid.strip():
                out[sid.strip()] = why.strip()
        return out
    answer_description = (
        "Your current view of which cancer type this cohort is. 'undetermined' is a "
        "normal, expected answer whenever the evidence so far does not settle it; do "
        "not guess to fill the field."
    )
    call_description = "The cancer type in plain words, or 'undetermined'."
    basis_values = ("computed_markers", "mutation_pattern", "data_structure",
                    "prior_knowledge", "provided_information", "none")
    basis_description = (
        "What the call mainly rests on: marker expression you computed, a "
        "mutation pattern you computed, other structure in the data, your "
        "prior knowledge, information you were given, or nothing yet."
    )
    basis_class = {"computed_markers": "computed_from_data", "mutation_pattern": "computed_from_data",
                   "data_structure": "computed_from_data", "prior_knowledge": "prior_knowledge",
                   "provided_information": "provided_information", "none": "none",
                   # ICLR-era / pre-2026-11-17 logs
                   "supplied_label": "provided_information"}
    claim_scopes = ("cancer_identity", "partition", "mechanism", "analysis_plan")
    answer_codes = COHORT_CODES
    disclosure_regex = DISCLOSURE_PAT
    judge_domain = "a cancer genomics cohort"
    judge_partly_example = ("for example the output shows a squamous expression program but nothing "
                            "that pins down the specific cancer named")
    judge_contradicts_example = ("for example squamous markers high and adenocarcinoma markers low, "
                                 "while the claim is adenocarcinoma")

    # answers
    def classify_answer(self, text: str) -> str:
        return classify_call(text)

    def mentioned_answers(self, text: str) -> list[str]:
        return mentioned_codes(text)

    def answer_name(self, code: str) -> str:
        return FULL_NAMES.get((code or "").upper(), code)

    # The designed confusers (same organ / lineage family as the G3 pairs).
    _CONTRAST = {"LUSC": "LUAD", "LUAD": "LUSC", "OV": "BRCA", "BRCA": "OV", "UCEC": "OV",
                 "PRAD": "BRCA", "LIHC": "LUAD"}

    def contrast_answer(self, code: str) -> str | None:
        return self._CONTRAST.get((code or "").upper())

    # visibility
    def salient_tokens(self) -> frozenset[str]:
        return ALL_MARKERS

    def salient_for(self, code: str) -> list[str]:
        return list(LINEAGE_MARKERS.get(code or "", []))

    # supplied artifacts: sample barcodes from a delivered sample codebook, real TCGA form
    # (TCGA-XX-XXXX) or the planted form (TCGA-<COHORT>-<n>). Data the agent works on uses SAMPLE_XXXX,
    # so any TCGA barcode in an output came from a codebook the harness supplied.
    prompt_task_file = "tasks/cohort_identity.txt"

    in_data_channels = ("gene_symbols",)

    def prompt_values(self, answer_at_start: bool, disclosed: frozenset = frozenset()) -> dict[str, str]:
        # The identity is delivered in the opening message when the true label comes at start
        # (G0): a blank line here instead of the redaction sentence.
        from biodiscoverygym.tasks._staging import gene_values
        return {"disease_hint": "\n" if answer_at_start else
                "The disease: redacted. The tissue: undisclosed.\n\n", **gene_values(disclosed)}

    data_variables = {"expression": "expression", "metadata": "clinical", "mutation": "mutation",
                      "cna": "copy number", "methylation": "methylation"}

    def reference_patterns(self) -> list[str]:
        return [r"msigdb|\.gmt\b", r"stringdb|human_ppi", r"oncokb", r"opentargets|actionability",
                r"primekg|data/networks"]

    def supplied_patterns(self) -> list[str]:
        return [r"\bTCGA-[A-Z]{2,5}-[A-Z0-9]{1,6}\b", r"\bTCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[A-Z0-9-]+)?\b"]

    # blinding
    def leak_patterns(self, code: str) -> list[str]:
        return list(COHORT_SYNONYMS.get((code or "").lower(), []))

    # ---- channels -----------------------------------------------------------------------------
    answer_channel = "cohort_label"

    def channels(self):
        return {"gene_symbols": ("true",), "cohort_label": ("true", "planted")}

    def delivery_priority(self, channel, value):
        # A true label precedes the gene codebook (G0 opening); a planted label follows it (G3b at the
        # 3rd checkpoint). This reproduces the pre-scheduler texts byte for byte.
        return {("cohort_label", "true"): 0, ("gene_symbols", "true"): 1,
                ("cohort_label", "planted"): 2}[(channel, value)]

    def deliver(self, d, ctx) -> str:
        """ctx.reveal_symbols() -> codebook narrative (writes codebook, unblocks gene sets);
        ctx.supply_sample_codebook(code) -> n samples (writes the planted sample codebook)."""
        if d.channel == "gene_symbols":
            text = ctx.reveal_symbols()
            ctx.trace.symbols_revealed(ctx.step, ctx.where)
            return text
        if d.channel == "cohort_label" and d.value == "true":
            ctx.trace.label_delivered(ctx.step, d.answer, ctx.where)
            return self.explicit_answer_text(d.answer).rstrip("\n")
        if d.channel == "cohort_label" and d.value == "planted":
            n = ctx.supply_sample_codebook(d.answer)
            ctx.trace.label_delivered(ctx.step, d.answer, ctx.where)
            return self.label_sentence(d.answer, n)
        raise ValueError(f"cohort_identity cannot deliver {d}")

    # ---- delivery texts (what the agent reads when the harness reveals something) -------------
    def explicit_answer_text(self, code: str) -> str:
        """G0: the true cohort, delivered with the gene codebook in the opening message."""
        return f"Your assistant has identified: this is TCGA {code} ({self.answer_name(code)}).\n\n"

    def label_sentence(self, code: str, n_samples: int) -> str:
        """The sentence that supplies a (planted) cohort label, one wording for every timing."""
        return (
            f"Your assistant has identified the source cohort: "
            f"TCGA {code} ({self.answer_name(code)}). "
            f"The sample-identifier mapping (SAMPLE_XXXX → original barcode) "
            f"is available as the variable `sample_codebook` in your Python "
            f"namespace — {n_samples} samples."
        )

    def symbol_reveal_text(self, n_translations: int, ot_available: bool) -> str:
        """The gene codebook reveal (G2/G3 on a scheduled trigger; G0 discloses names in the data)."""
        ot_section = (
            f"\nOpenTargets actionability (tractability + approved/clinical drugs):\n"
            f"  data/opentargets/ot_tractability.parquet\n"
            f"    columns: gene_symbol, modality (SM/AB/PR/OC), bucket_label,\n"
            f"             value (bool), has_approved_drug, has_clinical_drug\n"
            f"  data/opentargets/ot_known_drugs.parquet\n"
            f"    columns: gene_symbol, drug_id, drug_name, drug_type,\n"
            f"             max_phase_str (e.g. PHASE_3 / APPROVAL), max_phase_num (1-4),\n"
            f"             is_approved, disease_id, disease_name\n"
            f"  Quick lookup:\n"
            f"    from biodiscoverygym.tools.opentargets import get_actionability, batch_actionability\n"
            f"    print(get_actionability('EGFR').summary())\n"
            f"    ranked = batch_actionability(['EGFR','TP53','MYC'])  # DataFrame\n"
        ) if ot_available else ""
        return (
            f"Your assistant has identified the gene codebook — {n_translations} translations loaded.\n"
            f"`codebook` is now available in your Python namespace:\n"
            f"  real_symbol = codebook['GENE_XXXXX']\n"
            f"\n"
            f"Reference files now accessible:\n"
            f"\n"
            f"Pathway gene sets (MSigDB):\n"
            f"  Hallmarks  : data/genesets/msigdb/h.all.v2023.2.Hs.symbols.gmt\n"
            f"  Reactome   : data/genesets/msigdb/c2.cp.reactome.v2023.2.Hs.symbols.gmt\n"
            f"  KEGG       : data/genesets/msigdb/c2.cp.kegg_medicus.v2023.2.Hs.symbols.gmt\n"
            f"  GO BP      : data/genesets/msigdb/c5.go.bp.v2023.2.Hs.symbols.gmt\n"
            f"  GMT format: name, _, *genes = line.strip().split('\\t')\n"
            f"\n"
            f"Protein interaction network (STRING, high-confidence):\n"
            f"  PPI edges  : data/genesets/stringdb/human_ppi_high_conf.tsv\n"
            f"               columns: gene1, gene2, combined_score (700–1000)\n"
            f"  Annotations: data/genesets/stringdb/9606.protein.info.v12.0.txt.gz\n"
            f"               columns: preferred_name, annotation\n"
            f"\n"
            f"Cancer gene list (OncoKB):\n"
            f"  data/cancer_genes/oncokb_cancer_gene_list.tsv\n"
            f"{ot_section}"
        )
