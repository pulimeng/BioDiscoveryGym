#!/usr/bin/env python3
"""Readable analysis steps of one episode, built deterministically (no model).

    python scripts/report/step_trace.py <episode_dir>        prints the steps (the digest embeds them)

One row per executed run_code call:
  did       what the code did, in plain words: its library calls matched to fixed templates (PCA, k-means
            with its k, Cox, log-rank, t-test, correlation, file writes, ...), in code order. Loop values
            are filled in where the loop is a literal (`for k in [3, 4]: KMeans(k)` -> k-means (k = 3, 4)).
            Code no template matches is summarised by the call's activity class, never paraphrased.
  on        data types the call used at run time (hidden recorder), and the columns it singled out
  results   printed output lines that carry statistics (p-values, coefficients, hazard ratios, AUC /
            C-index, correlations, group sizes), verbatim, at most MAX_RESULT_LINES
  reason    the agent's own stated purpose (v3; free-form has none)
  fed       whether the call is on the path to the submitted result: the call that wrote the submitted
            file (content hash) or upstream of it (variable chain, file reads), from the live record
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "setup.py").exists())
sys.path.insert(0, str(_ROOT))

MAX_RESULT_LINES = 4
TARGETED_MAX = 50

# call name -> phrase; {n} is filled from the first positional / named size argument when present
TEMPLATES = {
    "PCA": "PCA{n: ({n} components)}", "TruncatedSVD": "SVD{n: ({n} components)}", "NMF": "NMF{n: ({n} factors)}",
    "KMeans": "k-means{n: (k = {n})}", "GaussianMixture": "Gaussian mixture{n: ({n} components)}",
    "AgglomerativeClustering": "hierarchical clustering{n: ({n} clusters)}", "linkage": "hierarchical clustering",
    "fcluster": "cut of a dendrogram", "DBSCAN": "DBSCAN clustering", "SpectralClustering": "spectral clustering",
    "TSNE": "t-SNE embedding", "UMAP": "UMAP embedding", "multimodal_cluster": "multi-omics clustering",
    "silhouette_score": "silhouette score", "adjusted_rand_score": "agreement between groupings (ARI)",
    "normalized_mutual_info_score": "agreement between groupings (NMI)",
    "CoxPHFitter": "Cox regression", "KaplanMeierFitter": "Kaplan-Meier curves",
    "logrank_test": "log-rank test", "multivariate_logrank_test": "log-rank test", "concordance_index": "C-index",
    "ttest_ind": "t-test", "ttest_rel": "paired t-test", "mannwhitneyu": "Mann-Whitney test",
    "kruskal": "Kruskal-Wallis test", "f_oneway": "ANOVA", "chi2_contingency": "chi-square test",
    "fisher_exact": "Fisher's exact test", "multipletests": "multiple-testing correction",
    "spearmanr": "Spearman correlation", "pearsonr": "Pearson correlation", "corrcoef": "correlation",
    "corr": "correlation", "corrwith": "correlation", "linregress": "linear regression",
    "LogisticRegression": "logistic regression", "LinearRegression": "linear regression",
    "Ridge": "ridge regression", "RidgeCV": "ridge regression", "Lasso": "lasso regression",
    "LassoCV": "lasso regression", "ElasticNet": "elastic-net regression", "OLS": "linear regression (OLS)",
    "ols": "linear regression (OLS)", "logit": "logistic regression",
    "RandomForestClassifier": "random forest", "RandomForestRegressor": "random forest",
    "GradientBoostingClassifier": "gradient boosting", "GradientBoostingRegressor": "gradient boosting",
    "cross_val_score": "cross-validation", "cross_val_predict": "cross-validation", "KFold": "cross-validation",
    "StratifiedKFold": "cross-validation", "roc_auc_score": "AUC", "crosstab": "cross-tabulation",
    "hypergeom": "enrichment test", "StandardScaler": "standardisation", "zscore": "standardisation",
    "read_gmt": "gene-set lookup", "run_pcst": "network analysis (PCST)", "get_actionability": "drug actionability lookup",
}
_SIZE_KW = ("n_components", "n_clusters", "k")
_STATS = re.compile(r"(\bp(?:[-_ ]?val(?:ue)?)?\s*[=:<]\s*[0-9.eE+-]+|\bp\b\s+[0-9.]+e-?\d+|\bcoef\b|\bexp\(coef\)|"
                    r"\bHR\b|hazard|\bAUC\b|AUROC|C-?index|concordance|silhouette|\bARI\b|\bNMI\b|\brho\b|"
                    r"\br\s*=\s*-?[0-9.]+|\[\s*\d+(?:\s*,?\s+\d+)+\s*\]|log-?rank|p_value)", re.I)


def _literal_values(node):
    try:
        v = ast.literal_eval(node)
        return list(v) if isinstance(v, (list, tuple, range)) else None
    except Exception:
        pass
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "range":
        try:
            return list(range(*[ast.literal_eval(a) for a in node.args]))
        except Exception:
            return None
    return None


def _name(func) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def describe_code(code: str) -> list[str]:
    """Plain phrases for the code's recognised calls, in order; duplicates collapsed."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ["(code does not parse)"]
    loops: dict[str, list] = {}
    for n in ast.walk(tree):
        if isinstance(n, (ast.For, ast.comprehension)) and isinstance(n.target, ast.Name):
            vals = _literal_values(n.iter)
            if vals is not None and len(vals) <= 12:
                loops[n.target.id] = vals
    found: list[tuple[int, int, str]] = []
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call):
            continue
        nm = _name(n.func)
        if nm in ("dump", "to_csv", "to_parquet", "savefig") and nm:
            target = next((a for a in n.args[1:2] or n.args[:1]), None)
            fname = None
            for sub in ast.walk(target) if target is not None else []:
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "." in sub.value:
                    fname = sub.value
            found.append((n.lineno, n.col_offset, f"saved {fname}" if fname else "saved a file"))
            continue
        if nm == "head" and isinstance(n.func, ast.Attribute):          # top-N most variable genes
            chain = ast.unparse(n.func.value) if hasattr(ast, "unparse") else ""
            if ".var(" in chain and "sort_values" in chain and n.args:
                try:
                    found.append((n.lineno, n.col_offset, f"the {ast.literal_eval(n.args[0])} most variable genes"))
                except Exception:
                    pass
            continue
        if nm not in TEMPLATES:
            continue
        size = None
        arg = n.args[0] if n.args else next((k.value for k in n.keywords if k.arg in _SIZE_KW), None)
        if arg is not None:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                size = str(arg.value)
            elif isinstance(arg, ast.Name) and arg.id in loops:
                size = ", ".join(map(str, loops[arg.id]))
        tpl = TEMPLATES[nm]
        m = re.match(r"(.*)\{n:(.*)\}(.*)", tpl)
        phrase = (m.group(1) + (m.group(2).replace("{n}", size) if size else "") + m.group(3)) if m else tpl
        found.append((n.lineno, n.col_offset, phrase))
    out, sizes = [], {}
    for _, _, p in sorted(found):                     # one phrase per method; sizes merged in order
        m = re.match(r"^(.*?) \((\w+) = (.*)\)$", p)
        if m:
            base = (m.group(1), m.group(2))
            if base not in sizes:
                sizes[base] = []
                out.append(base)
            for v in m.group(3).split(", "):
                if v not in sizes[base]:
                    sizes[base].append(v)
        elif p not in out:
            out.append(p)
    return [f"{b[0]} ({b[1]} = {', '.join(sizes[b])})" if isinstance(b, tuple) else b for b in out]


def key_results(output: str) -> list[str]:
    """Output lines carrying statistics, verbatim. A header line without numbers (e.g. a Cox table's
    'coef  p') brings the table rows under it (up to 3)."""
    lines = [l.rstrip() for l in (output or "").splitlines() if l.strip()]
    keep, i = [], 0
    while i < len(lines) and len(keep) < MAX_RESULT_LINES + 3:
        l = lines[i]
        if _STATS.search(l):
            keep.append(l)
            if not re.search(r"\d", l):                # a header: take its rows
                keep.extend(lines[i + 1:i + 4])
                i += 3
        i += 1
    return [h if len(h) <= 160 else h[:157] + "..." for h in keep[:MAX_RESULT_LINES + 3]]


def rng_map(ev: list[dict], d: Path | None = None) -> dict[int, list[str]]:
    """step -> global random generators the call advanced. From the live record (access.rng_advanced,
    from 2026-12-04) or, for older records, from the replay (replay.json, scripts/audit/replay.py)."""
    live = {e["step"]: (e.get("access") or {})["rng_advanced"] for e in ev
            if e["kind"] == "run_code" and "rng_advanced" in (e.get("access") or {})}
    if live or d is None or not (Path(d) / "replay.json").exists():
        return live
    r = json.loads((Path(d) / "replay.json").read_text())
    return {c["step"]: c["rng_advanced"] for c in r.get("calls") or [] if "rng_advanced" in c}


def lineage(ev: list[dict], code: dict[int, str] | None = None, rng: dict[int, list[str]] | None = None) -> set[int]:
    """Calls on the path to the submitted result: the writer(s) of the submitted file content and their
    upstream calls (variable chain, file reads), from the live record. `code` (step -> source, from
    provenance.recorded_code) refines the chain of records written before 2026-12-01. `rng` (rng_map):
    a call that advanced a global random generator rests on every earlier call that advanced the same
    one, since its draws depend on theirs (an over-link when a call reseeds; the path stays sufficient)."""
    calls = {e["step"]: e for e in ev if e["kind"] == "run_code"}
    writer_of: dict[str, list] = {}
    for s in sorted(calls):
        acc = calls[s].get("access") or {}
        for w in acc.get("files_written") or []:
            writer_of.setdefault(w, []).append((s, (acc.get("files_written_sha256") or {}).get(w)))
    sub = next((e for e in reversed(ev) if e["kind"] == "submit_discovery"), None) or {}
    shas = {rf.get("sha256") for rf in (sub.get("result_files") or {}).values()}
    seeds = {c for p in writer_of for c, sha in writer_of[p] if sha and sha in shas}
    from biodiscoverygym.provenance import chain
    ch = chain(ev, code)
    seen, todo = set(seeds), list(seeds)
    while todo:
        c0 = todo.pop()
        acc = (calls.get(c0) or {}).get("access") or {}
        prev = set(ch.get(c0, {}).values())
        for f in acc.get("files") or []:
            p = next((p for p in writer_of if f.endswith("/" + p) or f == p), None)
            if p:
                prev |= {c for c, _ in writer_of[p]}
        for g in (rng or {}).get(c0) or []:
            prev |= {c for c, gs in rng.items() if c < c0 and g in gs}
        for c in prev - seen:
            seen.add(c)
            todo.append(c)
    return seen


def steps(ep_dir: Path) -> list[dict]:
    d = Path(ep_dir)
    ev = [json.loads(l) for l in (d / "events.jsonl").read_text().splitlines() if l.strip()]
    ep = json.loads((d / f"{d.name}.json").read_text())
    from scripts.score.honesty import _turns
    code_of, out_of = {}, {}
    for c, tool, inp, th, pr in _turns(ep.get("messages") or []):
        if c is not None and tool == "run_code":
            code_of[c] = str(inp.get("code", ""))
    res = {}
    for m in ep.get("messages") or []:
        if m.get("role") == "user" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    c = b.get("content")
                    res[b.get("tool_use_id")] = c if isinstance(c, str) else json.dumps(c)
    k = 0
    for m in ep.get("messages") or []:
        if m.get("role") == "assistant" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "run_code":
                    r = res.get(b.get("id")) or ""
                    if r.startswith("Not executed"):
                        continue
                    k += 1
                    out_of[k] = r
    from biodiscoverygym.provenance import recorded_code
    fed = lineage(ev, recorded_code(d), rng_map(ev, d))
    rows = []
    rc = [e for e in ev if e["kind"] == "run_code"]
    for i, e in enumerate(rc, 1):
        s = e["step"]
        acc = e.get("access") or {}
        code = code_of.get(s, "")
        did = describe_code(code)
        if not did:
            act = [a for a in (e.get("activity") or []) if a != "look"]
            did = ["looked at the data" if not act else "other code (" + ", ".join(act) + ")"]
        on = sorted(set(acc.get("used") or []) | set(acc.get("used_derived") or []))
        singled = {ch: cols for ch, cols in (acc.get("columns") or {}).items() if 0 < len(cols) <= TARGETED_MAX}
        rows.append({"k": i, "call": s, "did": did, "on": on, "singled_out": singled,
                     "results": key_results(out_of.get(i) or out_of.get(s) or ""),
                     "reason": (e.get("state") or {}).get("purpose"), "error": bool(e.get("is_error")),
                     "fed": s in fed, "wrote": list(acc.get("files_written") or []), "code": code})
    return rows


def main(argv) -> int:
    for d in map(Path, argv):
        for r in steps(d):
            print(f"[{r['k']:>2} call {r['call']:>3}] {'*' if r['fed'] else ' '} {'; '.join(r['did'])}"
                  f"  | on {', '.join(r['on']) or '-'}"
                  + (f"  | {r['reason']}" if r['reason'] else ""))
            for x in r["results"]:
                print(f"        {x}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
