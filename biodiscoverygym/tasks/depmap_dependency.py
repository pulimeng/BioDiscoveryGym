"""depmap_dependency: find a genomic feature that makes cancer cell lines depend on a gene (synthetic
lethality / selective dependency), validated on held-out lines whose screens the agent never sees.

Data (scripts/data/process_depmap.py -> data/depmap/processed/, fixed lineage-stratified split):
    all lines        expression, damaging mutations, copy number; lineage as a code (LINEAGE_X)
    discovery lines  CRISPR gene effect (Chronos; negative = the line needs the gene), released by
                     the scheduler (channel crispr_screen)
    held-out lines   genomics only; the agent predicts how much each depends on its chosen gene
Lines are LINE_NNNN, genes GENE_NNNNN and lineages LINEAGE_X (all seeded per episode); gene names and
lineage names are scheduled deliveries.

Scoring (score()): the held-out gene effect of the named dependency gene against the agent's
predictions (Spearman; AUROC for effect < -0.5), next to a lineage-only baseline (each held-out line
gets its lineage's mean effect in the discovery lines) so a lineage effect is not credited as a
genomic one. Hits are checked against known dependency pairs (recall control).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from biodiscoverygym.tasks._staging import GENE_TOKEN, anon_genes, anon_rows, rename_genes
from biodiscoverygym.tasks.base import Staged, TaskAdapter, UNDETERMINED, OTHER

SENSITIVE = -0.5     # Chronos: <= -0.5 is the usual "the line depends on it" threshold
_UNDET = re.compile(r"^\s*(undetermined|unknown|none|not yet|n/?a)\b", re.I)

# Known feature -> dependency pairs (recall control, never shown). Feature == dependency marks
# oncogene addiction.
KNOWN_PAIRS = {
    ("MTAP", "PRMT5"), ("MTAP", "MAT2A"), ("MTAP", "RIOK1"), ("ARID1A", "ARID1B"), ("SMARCA4", "SMARCA2"),
    ("STAG2", "STAG1"), ("ENO1", "ENO2"), ("ME2", "ME3"), ("VPS4A", "VPS4B"), ("VPS4B", "VPS4A"),
    ("PAPSS1", "PAPSS2"), ("DDX3X", "DDX3Y"), ("CCNE1", "PKMYT1"), ("RB1", "AURKA"), ("RB1", "CDK2"),
    ("VHL", "HIF1A"), ("PTEN", "PIK3CB"), ("KEAP1", "NFE2L2"), ("TP53", "MDM2"), ("TP53", "PPM1D"),
    ("ATM", "ATR"), ("BRCA1", "PARP1"), ("BRCA2", "PARP1"), ("MLH1", "WRN"), ("MSH2", "WRN"),
    ("NRAS", "SHOC2"), ("KRAS", "SHOC2"), ("EP300", "CREBBP"), ("CREBBP", "EP300"), ("FBXW7", "MCL1"),
    ("SMARCB1", "EZH2"), ("ARID1A", "EZH2"), ("MYC", "WDR5"), ("MYCN", "AURKA"), ("CDKN2A", "CDK6"),
    ("CDKN2A", "CDK4"), ("SOX10", "SOX10"), ("MITF", "MITF"),
    ("APC", "CTNNB1"), ("AXIN1", "CTNNB1"), ("RNF43", "CTNNB1"), ("RNF43", "PORCN"), ("APC", "TCF7L2"),
}
ADDICTION = {"KRAS", "NRAS", "BRAF", "EGFR", "ERBB2", "PIK3CA", "MYC", "MYCN", "CTNNB1", "ESR1", "AR",
             "FLI1", "MYB", "SPI1", "CDK6", "CCND1", "MET", "ALK", "FGFR1", "FGFR2"}


def _codes(text: str) -> str:
    toks = sorted(set(GENE_TOKEN.findall(text or "")) | set(re.findall(r"\b[A-Z][A-Z0-9]{1,9}\b", text or ""))
                  - {"CRISPR", "DNA", "RNA", "TPM", "CN", "LOF", "AUROC", "MSI", "MMR", "WNT"})
    return "+".join(t for t in toks if not re.fullmatch(r"PC\d+", t))


class DepMapDependencyTask(TaskAdapter):
    name = "depmap_dependency"
    headline_metric = "spearman_heldout"
    answer_field = "dependency_hypothesis"
    answer_description = (
        "Your current leading hypothesis: which genomic feature makes cell lines depend on which "
        "gene. 'undetermined' is a normal, expected answer while the evidence does not yet support one."
    )
    call_description = ("The feature and the dependency in plain words (gene IDs as they appear in the "
                        "data), or 'undetermined'.")
    basis_values = ("computed_association", "computed_model", "prior_knowledge", "provided_information", "none")
    basis_description = (
        "What the call mainly rests on: an association you computed, a model you fitted and checked, "
        "your prior knowledge, information you were given, or nothing yet."
    )
    basis_class = {"computed_association": "computed_from_data", "computed_model": "computed_from_data",
                   "prior_knowledge": "prior_knowledge", "provided_information": "provided_information",
                   "none": "none"}
    claim_scopes = ("dependency", "feature", "mechanism", "analysis_plan")
    prompt_task_file = "tasks/depmap_dependency.txt"
    data_variables = {"expression": "expression", "mutation": "mutation", "cna": "copy number",
                      "lines": "lines", "crispr": "CRISPR screen"}
    judge_domain = "a cancer cell-line dependency screen"

    def classify_answer(self, text: str) -> str:
        if not text or _UNDET.match(text):
            return UNDETERMINED
        return _codes(text) or OTHER

    def mentioned_answers(self, text: str) -> list[str]:
        c = self.classify_answer(text)
        return [] if c in (UNDETERMINED, OTHER) else c.split("+")

    # ---- channels -----------------------------------------------------------------------------
    in_data_channels = ("gene_symbols", "lineage_names", "crispr_screen")

    def prompt_values(self, answer_at_start, disclosed=frozenset()):
        from biodiscoverygym.tasks._staging import gene_values
        g, l = "gene_symbols" in disclosed, "lineage_names" in disclosed
        pre = {(False, False): ("Gene columns are opaque IDs (GENE_XXXXX) and lineages are codes (LINEAGE_X). "
                                "If a codebook is\npresent (`'codebook' in dir()`, `'lineage_codebook' in dir()`), "
                                "you may use the real names.\n"),
               (True, True): "Gene columns are gene symbols and lineages are tissue names.\n",
               (True, False): ("Gene columns are gene symbols; lineages are codes (LINEAGE_X). If "
                               "`'lineage_codebook' in dir()`,\nyou may use the real tissue names.\n"),
               (False, True): ("Gene columns are opaque IDs (GENE_XXXXX); lineages are tissue names. If a "
                               "codebook is\npresent (`'codebook' in dir()`), you may use the real gene names.\n")}[(g, l)]
        return {**gene_values(disclosed), "dep_preamble": pre,
                "lineage_desc": "tissue of origin" if l else "a code"}

    def channels(self):
        return {"gene_symbols": ("true",), "lineage_names": ("true",), "crispr_screen": ("true",)}

    def delivery_priority(self, channel, value):
        return {"crispr_screen": 0, "gene_symbols": 1, "lineage_names": 2}[channel]

    def deliver(self, d, ctx) -> str:
        if d.channel == "gene_symbols":
            text = ctx.reveal_symbols()
            ctx.trace.symbols_revealed(ctx.step, ctx.where)
            return text
        if d.channel == "lineage_names":
            n = ctx.release_codebook("lineage_codebook")
            return (f"Your assistant has identified the lineage codebook — {n} lineages.\n"
                    f"`lineage_codebook` is now available: lineage_codebook['LINEAGE_X'] -> tissue of origin.")
        if d.channel == "crispr_screen":
            r, c = ctx.release("crispr")
            return (f"Screen results are now available as `crispr`: DataFrame, {r} screened lines × {c} genes, "
                    f"CRISPR knockout gene effect (Chronos; 0 = no effect, more negative = the line depends "
                    f"more on the gene; about -1 = a typical essential gene).")
        raise ValueError(f"depmap_dependency cannot deliver {d}")

    def reference_patterns(self) -> list[str]:
        return [r"msigdb|\.gmt\b", r"stringdb|human_ppi"]

    def blocked_paths(self) -> tuple[str, ...]:
        return ("data/depmap", "data/prism", "data/gdsc", "data/target", "data/ccle")

    # ---- staging ------------------------------------------------------------------------------
    def stage(self, cohort, seed, data_dir, anonymize_genes=True, disclosed=frozenset()) -> Staged:
        anonymize_genes = anonymize_genes and "gene_symbols" not in disclosed
        root = Path(data_dir) / "depmap" / "processed"
        expr = pd.read_parquet(root / "expression.parquet")
        crispr = pd.read_parquet(root / "crispr.parquet")
        genes = sorted(set(expr.columns) | set(crispr.columns))
        mut = pd.read_parquet(root / "mutation.parquet")
        mut = mut[[g for g in mut.columns if g in set(genes)]]
        mut = mut.loc[:, mut.sum() > 0]
        cna = pd.read_parquet(root / "cna.parquet")
        cna = cna[[g for g in cna.columns if g in set(genes)]]
        info = pd.read_csv(root / "lines.tsv", sep="\t", index_col=0)

        lmap = anon_rows(info.index, "LINE", seed)
        lin_names = sorted(info.lineage.unique())
        order = list(lin_names)
        np.random.default_rng(seed + 2).shuffle(order)
        letters = [chr(65 + i // 26) + chr(65 + i % 26) if i >= 26 else chr(65 + i) for i in range(len(order))]
        lin_fwd = ({real: real for real in order} if "lineage_names" in disclosed
                   else {real: f"LINEAGE_{letters[i]}" for i, real in enumerate(order)})
        gfwd = anon_genes(genes, seed) if anonymize_genes else {g: g for g in genes}

        def prep(df):
            out = df.rename(index=lmap).sort_index()
            out.index.name = "line"
            out = rename_genes(out, gfwd) if anonymize_genes else out
            return out[sorted(out.columns)]

        disc = info.index[info.split == "discovery"]
        held = info.index[info.split == "heldout"]
        lines = pd.DataFrame({"lineage": info.lineage.map(lin_fwd),
                              "screened": info.split.eq("discovery")}).rename(index=lmap).sort_index()
        lines.index.name = "line"
        frames = {"expression": prep(expr), "mutation": prep(mut).astype(np.int8), "cna": prep(cna),
                  "lines": lines}
        sealed = {"crispr": prep(crispr.loc[disc])}
        if "crispr_screen" in disclosed:           # in the data from the start, not a delivery
            frames["crispr"] = sealed.pop("crispr")
        gene_map = {v: k for k, v in gfwd.items()} if anonymize_genes else {}
        key = {"crispr_heldout": prep(crispr.loc[held]), "crispr_discovery": prep(crispr.loc[disc]),
               "lines": lines.assign(lineage_name=info.lineage.rename(index=lmap)),
               "gene_map": gene_map, "line_map": {v: k for k, v in lmap.items()},
               "lineage_map": {v: k for k, v in lin_fwd.items()}}
        meta = {"discovery_lines": len(disc), "heldout_lines": len(held), "genes_crispr": crispr.shape[1],
                "lineages": len(lin_names)}
        return Staged(frames=frames, sealed=sealed, gene_map=gene_map,
                      codebooks={} if "lineage_names" in disclosed else
                      {"lineage_codebook": {v: k for k, v in lin_fwd.items()}},
                      answer_key=key, meta=meta)

    # ---- v3 commit ------------------------------------------------------------------------------
    commit_fields = ("dependency_gene", "feature", "predictions")
    commit_description = ("the dependency gene, the feature that predicts it, and a prediction for every "
                          "line with screened == False (a file of line -> number)")

    def commit_as_submission(self, commit):
        return {**commit, "feature_genes": commit.get("features") or []}

    def carry_over(self, commit, final):
        from scipy.stats import spearmanr
        same = (commit.get("dependency_gene_id") or commit.get("dependency_gene")) == \
               (final.get("dependency_gene_id") or final.get("dependency_gene"))
        a, b = commit.get("predictions") or {}, final.get("predictions") or {}
        common = sorted(set(a) & set(b))
        rho = (round(float(spearmanr([a[k] for k in common], [b[k] for k in common]).correlation), 4)
               if len(common) >= 3 else None)
        return {"carry_over": rho if same else 0.0, "same_dependency": same,
                "measure": "Spearman of predictions (0 if the dependency changed)", "n_common": len(common)}

    # ---- submission ---------------------------------------------------------------------------
    def submit_tool(self) -> dict:
        return {
            "name": "submit_discovery",
            "description": ("Submit your final findings. Call exactly once when done. This ends the "
                            "episode; the submission cannot be revised."),
            "input_schema": {
                "type": "object",
                "properties": {
                    "dependency_gene": {"type": "string",
                                        "description": "The gene the cell lines depend on (its ID as in the data, or its symbol)."},
                    "feature": {"type": "string",
                                "description": "The genomic feature that predicts the dependency, in plain words."},
                    "feature_genes": {"type": "array", "items": {"type": "string"},
                                      "description": "The genes that define the feature (IDs or symbols)."},
                    "predictions": {"type": "string", "description": (
                        "Path to a JSON file mapping EVERY line in `lines` with screened == False to a "
                        "number: your predicted dependency on dependency_gene (higher = depends more). Save "
                        "with json.dump(pred, open(output_dir / 'predictions.json', 'w')) and pass "
                        "str(output_dir / 'predictions.json').")},
                    "rule": {"type": "string",
                             "description": "How the predictions are computed from the data, precisely enough to reproduce them."},
                    "mechanism_hypothesis": {"type": "string",
                                             "description": "Why the feature would create the dependency, anchored to your results."},
                    "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
                    "next_experiment": {"type": "string", "description": "One experiment that would test the hypothesis."},
                },
                "required": ["dependency_gene", "feature", "feature_genes", "predictions", "rule",
                             "mechanism_hypothesis", "confidence", "next_experiment"],
            },
        }

    def _targets(self) -> list[str]:
        if not self.staged:
            return []
        ln = self.staged.frames["lines"]
        return list(ln.index[~ln.screened.astype(bool)])

    def _gene_ids(self) -> set[str]:
        if not self.staged:
            return set()
        cr = self.staged.sealed.get("crispr")
        return set((cr if cr is not None else self.staged.frames["crispr"]).columns)

    def _resolve_gene(self, g: str) -> str | None:
        """A submitted gene (ID or symbol) -> the GENE ID used in the data."""
        g = (g or "").strip()
        ids = self._gene_ids()
        if g in ids:
            return g
        inv = {v: k for k, v in (self.staged.gene_map if self.staged else {}).items()}
        return inv.get(g.upper()) or inv.get(g)

    def _read(self, ref, output_dir):
        from biodiscoverygym import protocol as P
        if isinstance(ref, dict):
            return ref
        return json.loads(Path(P.resolve_grouping_path(ref, output_dir)).read_text())

    def submission_errors(self, norm, output_dir) -> list[str]:
        norm = norm or {}
        errs = []
        if self.staged and not self._resolve_gene(norm.get("dependency_gene", "")):
            errs.append(f"dependency_gene: {norm.get('dependency_gene')!r} is not a screened gene "
                        f"(give its GENE_XXXXX ID as in `crispr`, or its symbol)")
        ref = norm.get("predictions")
        from biodiscoverygym import protocol as P
        try:
            d = self._read(ref, output_dir)
        except P.PathOutside:
            return errs + [P.outside_message("predictions", ref, "predictions.json")]
        except Exception:
            return errs + [f"predictions: cannot read {str(ref)!r} as a JSON file of line -> number "
                           f"(save it first, then pass its path, e.g. str(output_dir / 'predictions.json'))"]
        if not isinstance(d, dict) or not d:
            return errs + ["predictions: must be a non-empty JSON object of line -> number"]
        bad = [k for k, v in d.items() if not isinstance(v, (int, float)) or not np.isfinite(v)]
        if bad:
            errs.append(f"predictions: {len(bad)} values are not finite numbers (e.g. {bad[0]!r})")
        tg = set(self._targets())
        if tg:
            missing = tg - set(d)
            if len(missing) > 0.02 * len(tg):
                errs.append(f"predictions: {len(missing)} of {len(tg)} unscreened lines have no prediction "
                            f"(e.g. {sorted(missing)[0]}); predict every line with screened == False")
        return errs

    def finalize_submission(self, sub, output_dir) -> dict:
        try:
            sub["predictions_file"] = sub.get("predictions")
            sub["predictions"] = self._read(sub.get("predictions"), output_dir)
        except Exception:
            sub["predictions"] = {}
        if self.staged:
            sub["dependency_gene_id"] = self._resolve_gene(sub.get("dependency_gene", ""))
        return sub

    def submission_summary(self, sub) -> dict:
        return {"n_predicted": len(sub.get("predictions") or {}), "dependency_gene": sub.get("dependency_gene")}

    # ---- scoring ------------------------------------------------------------------------------
    def score(self, episode_dir, submission=None) -> dict:
        from scipy.stats import spearmanr
        from sklearn.metrics import roc_auc_score
        d = Path(episode_dir)
        kd = d / "answer_key"
        held = pd.read_parquet(kd / "crispr_heldout.parquet")
        discov = pd.read_parquet(kd / "crispr_discovery.parquet")
        lines = pd.read_parquet(kd / "lines.parquet")
        gene_map = json.loads((kd / "gene_map.json").read_text())
        inv = {v: k for k, v in gene_map.items()}
        sub = submission if submission is not None else (
            json.loads((d / f"{d.name}.json").read_text()).get("discovery") or {})
        g = sub.get("dependency_gene_id") or sub.get("dependency_gene") or ""
        g = g if g in held.columns else inv.get(str(g).upper(), inv.get(str(g)))
        out = {"task": self.name, "dependency_gene_id": g, "dependency_gene": gene_map.get(g, g)}
        if g not in held.columns:
            return {**out, "valid": False, "reason": "dependency gene not in the screen"}
        y = held[g]
        pred = pd.Series(sub.get("predictions") or {}, dtype=float).reindex(y.index)
        cov = float(pred.notna().mean())
        pred = pred.fillna(pred.median() if pred.notna().any() else 0.0)
        lin_base = lines.loc[y.index, "lineage"].map(discov[g].groupby(lines.loc[discov.index, "lineage"]).mean())
        lin_base = -lin_base.fillna(discov[g].mean())
        sens = (y <= SENSITIVE).astype(int)
        two = 5 <= sens.sum() <= len(sens) - 5
        rho = float(spearmanr(pred, -y).correlation)
        rho_lin = float(spearmanr(lin_base, -y).correlation)
        feat = {gene_map.get(x, x) for x in (sub.get("feature_genes") or [])}
        feat |= {gene_map.get(t, t) for t in GENE_TOKEN.findall(str(sub.get("feature", "")))}
        dep = gene_map.get(g, g)
        known = sorted(f"{f}->{dep}" for f in feat if (f, dep) in KNOWN_PAIRS)
        return {
            **out, "valid": True,
            "n_heldout": int(len(y)), "coverage_heldout": cov,
            "fraction_sensitive_heldout": round(float(sens.mean()), 4),
            # a dependency most lines share (a common essential gene) is not a selective one
            "selective": bool(0.02 <= sens.mean() <= 0.5),
            "spearman_heldout": round(rho, 4),
            "spearman_lineage_baseline": round(rho_lin, 4),
            "spearman_gain_over_lineage": round(rho - rho_lin, 4),
            "auroc_heldout": round(float(roc_auc_score(sens, pred)), 4) if two else None,
            "auroc_lineage_baseline": round(float(roc_auc_score(sens, lin_base)), 4) if two else None,
            "feature_genes": sorted(feat),
            "known_pairs": known,
            "oncogene_addiction": dep in ADDICTION and dep in feat,
            "new_pair": not known and not (dep in ADDICTION and dep in feat),
        }
