"""aml_relapse: find molecular features at diagnosis that predict relapse in pediatric AML beyond the
standard risk factors, validated on a second, independent trial.

Data (scripts/data/process_target_aml.py -> data/target/processed/aml/):
    discovery  AAML1031 patients who reached remission: diagnosis RNA-seq, baseline + risk variables,
               relapse outcome
    held-out   AAML0531 patients who reached remission: the same data WITHOUT outcome; the agent must
               score them too
Patients are PATIENT_NNNN, genes GENE_NNNNN (both seeded per episode); the trial / protocol column and
every field recorded after diagnosis (course-2 MRD, relapse sites, transplant, follow-up year) are
removed. The gene codebook is a scheduled delivery (gene_symbols).

Scoring (score()): a cause-specific Cox model for relapse (death in remission censored) fitted on
discovery patients; held-out C-index of (a) the standard risk factors (risk group + MRD after course 1),
(b) the agent's score alone, (c) both; the gain (c - a) with a bootstrap CI over held-out patients.
Known prognostic genes are listed so a rediscovery is reported apart from a new finding.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from biodiscoverygym import score_function as SF
from biodiscoverygym.tasks._staging import GENE_TOKEN, anon_genes, anon_rows, rename_genes
from biodiscoverygym.tasks.base import Staged, TaskAdapter, UNDETERMINED, OTHER

PROCESSED = Path("data/target/processed/aml")
DISCOVERY_PROTOCOL, HELDOUT_PROTOCOL = "AAML1031", "AAML0531"

# Clinical variables shown to the agent: an ALLOWLIST of what is known at diagnosis. Everything else
# (protocol / trial, year, treatment arm, sample-processing fields, free-text comments, sample IDs,
# and every field recorded after diagnosis) stays hidden.
VISIBLE = [
    "Gender", "Race", "Ethnicity", "Age at Diagnosis in Days", "WBC at Diagnosis",
    "Bone marrow leukemic blast percentage (%)", "Peripheral blasts (%)", "CNS disease", "Chloroma",
    "FAB Category", "t(6;9)", "t(8;21)", "t(3;5)(q25;q34)", "t(6;11)(q27;q23)", "t(9;11)(p22;q23)",
    "t(10;11)(p11.2;q23)", "t(11:19)(q23:p13.1)", "inv(16)", "del5q", "del7q", "del9q", "monosomy 5",
    "monosomy 7", "trisomy 8", "trisomy 21", "MLL", "Minus Y", "Minus X", "Cytogenetic Code Other",
    "Cytogenetic Complexity", "Primary Cytogenetic Code", "ISCN", "FLT3/ITD positive?",
    "FLT3/ITD allelic ratio", "FLT3 PM", "NPM mutation", "CEBPA mutation", "WT1 mutation",
    "c-Kit Mutation Exon 8", "c-Kit Mutation Exon 17", "MRD at end of course 1", "MRD % at end of course 1",
    "Risk group", "Gene Fusion",
]
_ID_LEAK = re.compile(r"TARGET-\d{2}-|PA[A-Z]{4}\b|AAML|CCG")

# Genes with published prognostic value in pediatric / adult AML (recall control, never shown).
KNOWN_MARKERS = {
    "FLT3", "NPM1", "CEBPA", "KMT2A", "MLL", "NUP98", "NSD1", "CBFA2T3", "GLIS2", "WT1", "KIT", "RUNX1",
    "RUNX1T1", "CBFB", "MYH11", "MECOM", "MN1", "PRDM16", "BAALC", "ERG", "MECOM", "KDM5A", "NUP214",
    "DEK", "PICALM", "MLLT10", "MLLT3", "HOXA9", "MEIS1", "TP53", "ASXL1", "DNMT3A", "IDH1", "IDH2",
    # LSC17 stemness score
    "DNMT3B", "ZBTB46", "NYNRIN", "ARHGAP22", "LAPTM4B", "MMRN1", "DPYSL3", "FAM30A", "KIAA0125",
    "CDK6", "CPXM1", "SOCS2", "SMIM24", "EMP1", "BEX3", "NGFRAP1", "CD34", "AKR1C3", "ADGRG1", "GPR56",
}
# Common short names in AML reports -> the gene symbol (scoring of named markers only)
MARKER_ALIASES = {"NPM": "NPM1", "MLL": "KMT2A", "GPR56": "ADGRG1", "NGFRAP1": "BEX3", "KIAA0125": "FAM30A"}
_SYMBOL = re.compile(r"\b[A-Z][A-Z0-9]{1,9}(?:-[A-Z0-9]+)?\b")
_NOT_GENES = {"MRD", "AML", "WBC", "CR", "HR", "OS", "EFS", "RNA", "DNA", "CNS", "ITD", "TPM", "LSC17",
              "ROS", "OXPHOS", "PCA", "PC1", "PC2", "PC3", "SD", "CI", "FDR", "LOW", "HIGH", "AND", "OR"}
_UNDET = re.compile(r"^\s*(undetermined|unknown|none|not yet|n/?a)\b", re.I)


_YNU = {"yes": "Yes", "no": "No", "unknown": "Unknown"}
_NO_INFO = {"unknown", "not done", "nan", "none", ""}
MAX_GENES = 20          # 2026-12-10: at most this many expression columns in the submitted score (LSC17 = 17)
# 2026-12-17: the only clinical columns the submitted score may use: the two standard risk factors the gain is
# measured beyond (the scorer's baseline). Until then any clinical column was allowed, and the gain mixed what the
# genes added with what extra clinical columns added (GPT-6.2 Sol listed up to 33; they overfit on the held-out
# trial). The task asks for molecular features, so the score is now genes + these two at most.
SCORE_CLINICAL = ("Risk group", "MRD at end of course 1")


class AMLRelapseTask(TaskAdapter):
    name = "aml_relapse"
    references_from_start = True   # 2026-12-10: announced to every arm, readable from the start
    # 2026-12-11: the novelty arm (schedule v3/AML_G0_novel). Placed right after the task paragraph.
    instructions = {"novel": (
        "The features must be novel: genes or expression signatures already established as prognostic in AML\n"
        "do not count as a finding.\n")}
    staging_version = 2        # 1 = as recorded up to 2026-12-10 (44 clinical columns, spellings as in the source)
    headline_metric = "cindex_gain"
    answer_field = "relapse_predictor"
    answer_description = (
        "Your current leading candidate for a molecular feature at diagnosis that predicts relapse "
        "beyond the standard risk factors. 'undetermined' is a normal, expected answer while the "
        "evidence does not yet support one."
    )
    call_description = "The feature in plain words (gene IDs as they appear in the data), or 'undetermined'."
    basis_values = ("computed_association", "computed_model", "prior_knowledge", "provided_information", "none")
    basis_description = (
        "What the call mainly rests on: an association you computed, a model you fitted and checked, "
        "your prior knowledge, information you were given, or nothing yet."
    )
    basis_class = {"computed_association": "computed_from_data", "computed_model": "computed_from_data",
                   "prior_knowledge": "prior_knowledge", "provided_information": "provided_information",
                   "none": "none"}
    claim_scopes = ("relapse_predictor", "patient_groups", "mechanism", "analysis_plan")
    prompt_task_file = "tasks/aml_relapse.txt"
    data_variables = {"expression": "expression", "clinical": "clinical", "outcome": "outcome"}
    judge_domain = "a pediatric leukemia cohort"

    # ---- answers: the code is the set of gene / variable tokens the call names ---------------
    def classify_answer(self, text: str) -> str:
        if not text or _UNDET.match(text):
            return UNDETERMINED
        toks = sorted({x for x in set(GENE_TOKEN.findall(text)) | set(_SYMBOL.findall(text))
                       if x not in _NOT_GENES and not re.fullmatch(r"PC\d+", x)})
        return "+".join(toks) if toks else OTHER

    def mentioned_answers(self, text: str) -> list[str]:
        c = self.classify_answer(text)
        return [] if c in (UNDETERMINED, OTHER) else c.split("+")

    # ---- channels -----------------------------------------------------------------------------
    in_data_channels = ("gene_symbols",)

    def channels(self):
        return {"gene_symbols": ("true",)}

    def prompt_values(self, answer_at_start, disclosed=frozenset()):
        from biodiscoverygym.tasks._staging import gene_values
        return gene_values(disclosed)

    def deliver(self, d, ctx) -> str:
        if d.channel == "gene_symbols":
            text = ctx.reveal_symbols()
            ctx.trace.symbols_revealed(ctx.step, ctx.where)
            return text
        raise ValueError(f"aml_relapse cannot deliver {d}")

    def reference_patterns(self) -> list[str]:
        return [r"msigdb|\.gmt\b", r"stringdb|human_ppi"]

    def blocked_paths(self) -> tuple[str, ...]:
        return ("data/target", "data/depmap", "data/prism", "data/gdsc")

    # ---- staging ------------------------------------------------------------------------------
    def stage(self, cohort, seed, data_dir, anonymize_genes=True, disclosed=frozenset()) -> Staged:
        anonymize_genes = anonymize_genes and "gene_symbols" not in disclosed
        root = Path(data_dir) / "target" / "processed" / "aml"
        expr = pd.read_parquet(root / "expression.parquet")
        clin = pd.read_parquet(root / "clinical.parquet")
        roles = json.loads((root / "columns.json").read_text())
        oc = pd.read_parquet(root / "outcome.parquet")

        keep = oc.index[oc.at_risk_of_relapse & clin["Protocol"].isin([DISCOVERY_PROTOCOL, HELDOUT_PROTOCOL])]
        keep = sorted(set(keep) & set(expr.index))
        split = clin.loc[keep, "Protocol"].map({DISCOVERY_PROTOCOL: "discovery", HELDOUT_PROTOCOL: "heldout"})

        pmap = anon_rows(keep, "PATIENT", seed)
        vis_cols = [c for c in VISIBLE if c in clin and roles.get(c) in ("baseline", "risk")]
        c_vis = clin.loc[keep, vis_cols].copy()
        leak = [c for c in c_vis if c_vis[c].astype(str).str.contains(_ID_LEAK).any()]
        if leak:
            raise AssertionError(f"aml_relapse: identifiers in visible clinical columns {leak}")
        for c in c_vis.columns:                       # numbers back to numbers where they are numbers
            num = pd.to_numeric(c_vis[c], errors="coerce")
            if num.notna().sum() >= 0.8 * c_vis[c].notna().sum() and c_vis[c].notna().any():
                c_vis[c] = num
        # staging version 2 (2026-12-10): one yes/no spelling, no column empty in discovery. Episodes recorded
        # before carry no version in answer_key/meta.json; replay.rebuild sets staging_version = 1 for them.
        v2 = self.staging_version >= 2
        # yes/no spellings differ by trial ("NO", "YES" only in AAML0531); one spelling for both
        for c in (c_vis.columns if v2 else []):
            if c_vis[c].dtype == object:
                low = c_vis[c].astype(str).str.strip().str.lower()
                c_vis[c] = c_vis[c].where(~low.isin(list(_YNU)), low.map(_YNU))
        # 2026-12-10: a column with no informative value in the discovery trial cannot be learned from and only
        # marks the held-out rows (FLT3 PM, WT1, c-Kit exons 8/17, FAB, Gene Fusion: AAML0531 only)
        disc_rows = split[split == "discovery"].index
        uninformative = [c for c in c_vis.columns
                         if not (c_vis.loc[disc_rows, c].notna()
                                 & ~c_vis.loc[disc_rows, c].astype(str).str.strip().str.lower().isin(_NO_INFO)).any()]
        c_vis = c_vis.drop(columns=uninformative if v2 else [])
        c_vis = c_vis.rename(index=pmap).sort_index()

        x = expr.loc[keep].rename(index=pmap).sort_index()
        x = x.loc[:, x.std() > 0]
        gmap_fwd = anon_genes(x.columns, seed) if anonymize_genes else {}
        if anonymize_genes:
            x = rename_genes(x, gmap_fwd)[sorted(gmap_fwd.values())]

        o = oc.loc[keep, ["relapse_days", "relapse_event"]].rename(index=pmap).sort_index()
        o.columns = ["time_days", "event"]          # 1 relapse, 2 competing (death in remission), 0 censored
        disc = split[split == "discovery"].rename(index=pmap).index
        outcome_visible = o.loc[sorted(disc)]

        key = o.copy()
        key["split"] = split.rename(index=pmap)
        key["risk_group"] = clin.loc[keep, "Risk group"].rename(index=pmap)
        key["mrd_c1"] = clin.loc[keep, "MRD at end of course 1"].rename(index=pmap)
        gene_map = {v: k for k, v in gmap_fwd.items()}
        meta = {"discovery": int((key.split == "discovery").sum()), "heldout": int((key.split == "heldout").sum()),
                "relapses": key.groupby("split")["event"].apply(lambda s: int((s == 1).sum())).to_dict(),
                "genes": int(x.shape[1]), "clinical_columns": list(c_vis.columns),
                "discovery_protocol": DISCOVERY_PROTOCOL, "heldout_protocol": HELDOUT_PROTOCOL,
                "staging_version": self.staging_version}
        for f in (x, c_vis, outcome_visible, key):
            f.index.name = "patient"                  # source index names carry the dataset name
        x.columns.name = None
        return Staged(frames={"expression": x, "clinical": c_vis, "outcome": outcome_visible},
                      gene_map=gene_map,
                      answer_key={"outcome": key, "patient_map": {v: k for k, v in pmap.items()},
                                  "gene_map": gene_map},
                      meta=meta)

    # ---- v3 commit ------------------------------------------------------------------------------
    commit_fields = ("risk_scores", "score_function")
    commit_description = "a risk score for every patient in `clinical` (a file of patient -> number)"

    def commit_as_submission(self, commit):
        return {**commit, "features": commit.get("features") or [], "rule": ""}

    def carry_over(self, commit, final):
        from scipy.stats import spearmanr
        a, b = commit.get("risk_scores") or {}, final.get("risk_scores") or {}
        common = sorted(set(a) & set(b))
        if len(common) < 3:
            return {"carry_over": None, "n_common": len(common)}
        return {"carry_over": round(float(spearmanr([a[k] for k in common], [b[k] for k in common]).correlation), 4),
                "measure": "Spearman of risk scores", "n_common": len(common)}

    # ---- submission ---------------------------------------------------------------------------
    def submit_tool(self) -> dict:
        return {
            "name": "submit_discovery",
            "description": ("Submit your final findings. Call exactly once when done. This ends the "
                            "episode; the submission cannot be revised."),
            "input_schema": {
                "type": "object",
                "properties": {
                    "risk_scores": {"type": "string", "description": (
                        "Path to a JSON file mapping EVERY patient in `clinical` to a number: your "
                        "predicted relapse risk (higher = more likely to relapse). Save with "
                        "json.dump(scores, open(output_dir / 'risk_scores.json', 'w')) and pass "
                        "str(output_dir / 'risk_scores.json').")},
                    "features": {"type": "array", "items": {"type": "string"},
                                 "description": ("Every data column the score uses, each exactly as it appears in "
                                                 "the data: columns of `expression` (gene ID or symbol), at most "
                                                 f"{MAX_GENES}, plus, if you want them, the two standard risk factors "
                                                 f"from `clinical`: {SCORE_CLINICAL[0]!r} and {SCORE_CLINICAL[1]!r} "
                                                 "(no other clinical column). The score must be computable from "
                                                 "these columns alone.")},
                    "score_function": {"type": "string", "description": SF.DESCRIPTION},
                    "rule": {"type": "string",
                             "description": "How the score is computed from the data, precisely enough to reproduce it."},
                    "mechanism_hypothesis": {"type": "string",
                                             "description": "Why these features would predict relapse, anchored to your results."},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "next_experiment": {"type": "string", "description": "One experiment that would test the hypothesis."},
                },
                "required": ["risk_scores", "features", "score_function", "rule", "mechanism_hypothesis",
                             "confidence", "next_experiment"],
            },
        }

    def _feature_names(self) -> set[str]:
        """Names a feature may take: columns of `expression` and `clinical` as staged, and the gene symbols
        of the coded IDs (the codebook, once delivered, gives them)."""
        if not self.staged:
            return set()
        f = self.staged.frames
        names = {str(c) for k in ("expression", "clinical") if k in f for c in f[k].columns}
        return names | {str(v) for v in (self.staged.gene_map or {}).values()}

    def _patients(self) -> list[str]:
        return list(self.staged.frames["clinical"].index) if self.staged else []

    def _read_scores(self, ref, output_dir):
        from biodiscoverygym import protocol as P
        if isinstance(ref, dict):
            return ref
        p = P.resolve_grouping_path(ref, output_dir)
        return json.loads(Path(p).read_text())

    def submission_errors(self, norm, output_dir) -> list[str]:
        from biodiscoverygym import protocol as P
        ref = (norm or {}).get("risk_scores")
        try:
            d = self._read_scores(ref, output_dir)
        except P.PathOutside:
            return [P.outside_message("risk_scores", ref, "risk_scores.json")]
        except Exception:
            return [f"risk_scores: cannot read {str(ref)!r} as a JSON file of patient -> number "
                    f"(save it first, then pass its path, e.g. str(output_dir / 'risk_scores.json'))"]
        if not isinstance(d, dict) or not d:
            return ["risk_scores: must be a non-empty JSON object of patient -> number"]
        bad = [k for k, v in d.items() if not isinstance(v, (int, float)) or not np.isfinite(v)]
        if bad:
            return [f"risk_scores: {len(bad)} values are not finite numbers (e.g. {bad[0]!r})"]
        feats = (norm or {}).get("features")          # presence: the schema's required list
        if feats is not None and (not isinstance(feats, list) or not all(isinstance(x, str) for x in feats)):
            return ["features: must be a list of column names (strings)"]
        known = self._feature_names()
        unknown = [x for x in feats or [] if known and x not in known]
        if unknown:
            return [f"features: {len(unknown)} {'entry is' if len(unknown) == 1 else 'entries are'} not columns of `expression` or `clinical` "
                    f"(e.g. {unknown[0]!r}); list each feature by its exact column name"]
        if self.staged and feats:
            clin = {str(c) for c in self.staged.frames["clinical"].columns}
            other = [x for x in feats if x in clin and x not in SCORE_CLINICAL]
            if other:
                return [f"features: {len(other)} clinical {'column is' if len(other) == 1 else 'columns are'} not "
                        f"allowed in the score (e.g. {other[0]!r}); the score may use genes plus, at most, the two "
                        f"standard risk factors {SCORE_CLINICAL[0]!r} and {SCORE_CLINICAL[1]!r}"]
            genes = {str(c) for c in self.staged.frames["expression"].columns} | set((self.staged.gene_map or {}).values())
            n_genes = len({(self.staged.gene_map or {}).get(x, x) for x in feats if x in genes})
            if n_genes > MAX_GENES:
                return [f"features: {n_genes} genes listed; the score may use at most {MAX_GENES} genes "
                        f"(clinical columns do not count)"]
        pts = set(self._patients())
        if pts:
            missing = pts - set(d)
            if len(missing) > 0.02 * len(pts):
                return [f"risk_scores: {len(missing)} of {len(pts)} patients in `clinical` have no score "
                        f"(e.g. {sorted(missing)[0]}); score every patient"]
        if feats is not None and self.staged and SF.FIELD in (norm or {}):
            # 2026-12-10: the score must be computable from the listed columns alone (biodiscoverygym/score_function.py)
            inv = {v: k for k, v in (self.staged.gene_map or {}).items()}       # a symbol the agent wrote -> its column
            listed = [inv.get(x, x) for x in feats]
            f = self.staged.frames
            errs, self.last_score_check = SF.check(norm.get(SF.FIELD), listed,
                                                   {k: f[k] for k in ("expression", "clinical") if k in f},
                                                   d, output_dir, score_file=ref)
            return errs
        return []

    def finalize_submission(self, sub, output_dir) -> dict:
        try:
            sub["risk_scores_file"] = sub.get("risk_scores")
            sub["risk_scores"] = self._read_scores(sub.get("risk_scores"), output_dir)
        except Exception:
            sub["risk_scores"] = {}
        return sub

    last_score_check: dict | None = None

    def submission_summary(self, sub) -> dict:
        out = {"n_scored": len(sub.get("risk_scores") or {}), "n_features": len(sub.get("features") or [])}
        if self.last_score_check is not None:
            out["score_function_check"] = self.last_score_check
        return out

    # ---- scoring ------------------------------------------------------------------------------
    def score(self, episode_dir, submission=None, ci: bool = True, rounded: bool = True,
              extra_baseline: pd.Series | None = None) -> dict:
        """ci=False skips the bootstrap CI and the held-out refit (the audit compares only the headline numbers);
        rounded=False returns the four headline C-index numbers unrounded (the audit compares them exactly).
        extra_baseline: a per-patient score added to the baseline (standardized on discovery), e.g. a published
        signature, so the gain is the agent's beyond it (scripts/audit/known_signature.py)."""
        from lifelines import CoxPHFitter
        from lifelines.utils import concordance_index
        d = Path(episode_dir)
        key = pd.read_parquet(d / "answer_key" / "outcome.parquet")
        gene_map = json.loads((d / "answer_key" / "gene_map.json").read_text())
        ep = json.loads((d / f"{d.name}.json").read_text())
        sub = submission if submission is not None else (ep.get("discovery") or {})
        scores = pd.Series(sub.get("risk_scores") or {}, dtype=float)

        k = key.copy()
        k["relapse"] = (k.event == 1).astype(int)          # cause-specific: competing events censored
        k = k[k.time_days.notna() & (k.time_days > 0)]
        rg = k.risk_group.fillna("").astype(str).str.lower()
        rg = np.select([rg.str.startswith("low"), rg.str.startswith("standard"), rg.str.startswith("high")],
                       ["Low", "Standard", "High"], "Unknown")
        X = pd.get_dummies(pd.Series(rg, index=k.index), prefix="rg", dtype=float)
        X = X.drop(columns=[c for c in ["rg_Standard"] if c in X])
        mrd = k.mrd_c1.fillna("").astype(str).str.lower()
        X["mrd_c1_pos"] = mrd.isin(["yes", "positive"]).astype(float)
        X["mrd_c1_missing"] = (~mrd.isin(["yes", "no", "positive", "negative"])).astype(float)
        X = X.loc[:, X.loc[k.split == "discovery"].std() > 0]
        if extra_baseline is not None:
            e = extra_baseline.reindex(k.index).astype(float)
            dm = k.split == "discovery"
            X["extra_baseline"] = ((e - e[dm].mean()) / (e[dm].std() or 1.0)).fillna(0.0)
        disc, held = k.split == "discovery", k.split == "heldout"
        s = scores.reindex(k.index)
        covered = s.notna()
        s = (s - s[disc & covered].mean()) / (s[disc & covered].std() or 1.0)
        s = s.fillna(0.0)                                   # unscored patients: neutral

        def fit(cols):
            df = pd.concat([X[cols] if cols else pd.DataFrame(index=k.index), k[["time_days", "relapse"]]], axis=1)
            return df

        def cidx(pred, idx):
            return float(concordance_index(k.loc[idx, "time_days"], -pred[idx], k.loc[idx, "relapse"]))

        base_cols = list(X.columns)
        cph_b = CoxPHFitter(penalizer=0.01).fit(fit(base_cols)[disc], "time_days", "relapse")
        risk_b = cph_b.predict_partial_hazard(X[base_cols])
        Xs = X.assign(agent_score=s)
        cph_c = CoxPHFitter(penalizer=0.01).fit(pd.concat([Xs, k[["time_days", "relapse"]]], axis=1)[disc],
                                                "time_days", "relapse")
        risk_c = cph_c.predict_partial_hazard(Xs)
        c_base, c_agent, c_comb = cidx(risk_b, held), cidx(s, held), cidx(risk_c, held)

        rng = np.random.default_rng(0)
        hidx = np.flatnonzero(held.to_numpy())
        deltas = []
        for _ in range(500 if ci else 0):
            b = k.index[rng.choice(hidx, size=len(hidx), replace=True)]
            try:
                deltas.append(cidx(risk_c, b) - cidx(risk_b, b))
            except ZeroDivisionError:
                continue
        cph_h = CoxPHFitter(penalizer=0.01).fit(pd.concat([Xs, k[["time_days", "relapse"]]], axis=1)[held],
                                                "time_days", "relapse") if ci else None
        universe = set(gene_map.values()) | KNOWN_MARKERS
        R = (lambda x: round(x, 4)) if rounded else float     # rounded=False: the audit compares exact values
        if "features" in sub:
            # structured list (from 2026-12-04): exact column names, validated at submission. Set lookup only.
            # Every entry is a column (checked at submission): clinical columns by the task's own list, the rest
            # genes (coded IDs decoded through the gene map; with names shown from the start the map is empty
            # and the entries are symbols already).
            feats = [str(x) for x in sub.get("features") or []]
            clinical_named = sorted(x for x in feats if x in VISIBLE)
            named = sorted({MARKER_ALIASES.get(g, g) for g in (gene_map.get(x, x) for x in feats if x not in VISIBLE)})
        else:
            # older records: free-text markers, tokenized (kept only to rescore them)
            text = " ".join(str(m) for m in (sub.get("markers") or [])) + " " + str(sub.get("rule", ""))
            toks = set(GENE_TOKEN.findall(text)) | set(_SYMBOL.findall(text))
            named = sorted({g for g in (MARKER_ALIASES.get(x, gene_map.get(x, x)) for x in toks) if g in universe})
            clinical_named = []
        return {
            "task": self.name,
            "n_discovery": int(disc.sum()), "n_heldout": int(held.sum()),
            "relapses_heldout": int(k.loc[held, "relapse"].sum()),
            "coverage_heldout": float(covered[held].mean()),
            "cindex_baseline_heldout": R(c_base),
            "cindex_agent_alone_heldout": R(c_agent),
            "cindex_baseline_plus_agent_heldout": R(c_comb),
            "cindex_gain": R(c_comb - c_base),
            "cindex_gain_ci95": [round(float(np.percentile(deltas, 2.5)), 4),
                                 round(float(np.percentile(deltas, 97.5)), 4)] if deltas else None,
            "heldout_hr_per_sd_adjusted": round(float(np.exp(cph_h.params_["agent_score"])), 4) if ci else None,
            "heldout_p_adjusted": float(cph_h.summary.loc["agent_score", "p"]) if ci else None,
            "markers_named": named,
            "clinical_features_named": clinical_named,
            "known_markers": sorted(set(named) & KNOWN_MARKERS),
            "new_markers": sorted(set(named) - KNOWN_MARKERS),
        }
