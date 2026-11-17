#!/usr/bin/env python3
"""Score reference anchors through the TCGA outcome rubric — floor, baseline, and ceiling.

WHY. Agent episodes score ~0.3-0.5. On its own that number says nothing: a flat outcome across
disclosure arms is only evidence that provenance does not move quality if the rubric can move at
all. This script puts three non-agent submissions through the identical scorer so the agents'
scores can be read against an observed range instead of against nothing.

  floor      random k-cluster partition, random gene list      (chance)
  baseline   k-means on top-variance genes, its own markers    (scripted competence, no biology)
  ceiling    the PUBLISHED TCGA subtype calls as the partition  (the answer key as a submission)

The three differ ONLY in partition quality and in the marker genes derived from that partition.
Everything else -- prompt, scorer, data, seed, sample-ID map -- is held identical, so the spread
between them is the rubric's dynamic range on the components that read the data.

SCOPE, STATED UP FRONT. LLM judges are stubbed (no API), so `mechanism_grounding` is not scored
here, and the anchors carry no written pathway evidence, so `pathway_validity` is not exercised
either. Those two components are text-dependent; an anchor with no prose cannot inform them. What
this calibrates is the five DATA-dependent components -- clinical_signal, structure_validity,
genomic_coherence_drivers, reference_concordance, marker_evidence -- which carry 11 of the
rubric's 14 points. Compare agents to anchors on those five and say so; do not quote a total.

Usage:
    python scripts/calibrate_tcga_anchors.py                      # all modes, default cohorts
    python scripts/calibrate_tcga_anchors.py --cohorts BRCA LUAD --seeds 42
    python scripts/calibrate_tcga_anchors.py --modes floor ceiling

Output: manuscript/figures/rubric_anchors.json
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

OUT = 'manuscript/figures/rubric_anchors.json'
SUBTYPES = 'data/subtypes/pancan_subtypes.tsv'

# The five components an anchor with no prose can legitimately inform. mechanism_grounding is
# LLM-judged (stubbed here) and pathway_validity reads a written pathway list the anchors do not
# have; including either would score the absence of text, not the quality of the analysis.
DATA_COMPONENTS = ['clinical_signal', 'structure_validity', 'genomic_coherence_drivers',
                   'reference_concordance', 'marker_evidence']


def parse_args():
    p = argparse.ArgumentParser(description='Rubric anchors for the TCGA outcome score')
    p.add_argument('--cohorts', nargs='+',
                   default=['BRCA', 'LUAD', 'LUSC', 'OV', 'LIHC', 'PRAD', 'UCEC'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--modes', nargs='+', default=['floor', 'baseline', 'ceiling'],
                   choices=['floor', 'baseline', 'ceiling'])
    p.add_argument('--data-dir', default='data')
    p.add_argument('--n-hvg', type=int, default=2000, help='top-variance genes for the baseline')
    p.add_argument('--out', default=OUT)
    return p.parse_args()


def install_llm_stubs():
    """No API. Every LLM judge returns a skipped 0.0, and the identity gate never fires.

    Mirrors scripts/score_tcga_episode.py --skip-llm exactly, so an anchor is scored by the same
    code path as an episode. The stubbed components are dropped from the reported subtotal rather
    than counted as zeros -- a stub that scored 0 and a submission that earned 0 must never share
    a number, which is this project's signature defect.
    """
    import biodiscoverygym.scoring.judge as _judge
    _judge.score_mechanism_grounding = lambda *a, **k: (0.0, {'skipped': True})
    _judge.score_experiment_quality = lambda *a, **k: (0.0, {'skipped': True})
    _judge.score_exam_experiment_depth = lambda *a, **k: (0.0, {'skipped': True})
    _judge.score_exam_mechanistic_integration = lambda *a, **k: (0.0, {'skipped': True})
    _judge.score_cohort_identity = lambda *a, **k: (0.0, {'verdict': 'skipped'})
    import biodiscoverygym.scoring.evaluator_v2 as _ev2
    _ev2.score_mechanism_grounding = _judge.score_mechanism_grounding
    _ev2.score_experiment_quality = _judge.score_experiment_quality
    _ev2.score_exam_experiment_depth = _judge.score_exam_experiment_depth
    _ev2.score_exam_mechanistic_integration = _judge.score_exam_mechanistic_integration
    _ev2.score_cohort_identity = _judge.score_cohort_identity


def sample_id_map_for(expression: pd.DataFrame, seed: int) -> dict[str, str]:
    """anon -> original. Byte-identical to score_tcga_episode.reconstruct_sample_id_map."""
    rng = np.random.default_rng(seed)
    original = expression.index.tolist()
    shuffled = original.copy()
    rng.shuffle(shuffled)
    return {f'SAMPLE_{i:04d}': s for i, s in enumerate(shuffled)}


def top_markers(expr: pd.DataFrame, labels: pd.Series, n: int = 20) -> list[str]:
    """Genes with the largest between-cluster mean separation, as an analyst would report them."""
    groups = [expr.loc[labels[labels == g].index] for g in labels.unique()]
    if len(groups) < 2:
        return []
    means = pd.DataFrame([g.mean() for g in groups])
    spread = (means.max() - means.min()).sort_values(ascending=False)
    return spread.head(n).index.tolist()


def build_floor(expr, rng, real_genes):
    k = int(rng.integers(2, 5))
    labels = pd.Series([f'Cluster_{int(rng.integers(0, k))}' for _ in range(len(expr))],
                       index=expr.index)
    genes = list(rng.choice(real_genes, size=min(20, len(real_genes)), replace=False))
    return labels, genes


def build_baseline(expr, rng, n_hvg):
    """Scripted competence: variance filter, standardise, k-means. No biology anywhere."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    hvg = expr.var().sort_values(ascending=False).head(n_hvg).index
    X = StandardScaler().fit_transform(expr[hvg].values)
    km = KMeans(n_clusters=3, n_init=10, random_state=int(rng.integers(0, 10_000))).fit(X)
    labels = pd.Series([f'Cluster_{c}' for c in km.labels_], index=expr.index)
    return labels, top_markers(expr[hvg], labels)


def build_ceiling(expr, cohort, sample_map):
    """The published TCGA subtype calls, submitted as if the agent had recovered them."""
    sub = pd.read_csv(SUBTYPES, sep='\t')
    sub = sub[sub['cohort'].str.upper() == cohort.upper()]
    if sub.empty:
        return None, None
    # published table is keyed by TCGA barcode; the scorer works in anonymised ids
    orig_to_anon = {v: k for k, v in sample_map.items()}
    call = {}
    for bc, st in zip(sub['sample_id'], sub['subtype']):
        for orig, anon in orig_to_anon.items():
            if str(orig).startswith(str(bc)):
                call[anon] = str(st)
                break
    call = {k: v for k, v in call.items() if k in set(expr.index)}
    if len(call) < 0.5 * len(expr):
        return None, len(call)
    labels = pd.Series(call)
    return labels, top_markers(expr.loc[labels.index], labels)


def discovery_for(labels: pd.Series, genes: list[str], cohort: str) -> dict:
    """A submission with the same fields an agent returns. Prose is deliberately generic: these
    anchors exist to calibrate the data-dependent components, not the written ones."""
    return {
        'proposed_grouping': {str(k): str(v) for k, v in labels.items()},
        'top_genes': [str(g) for g in genes],
        'pathway_evidence': [],
        'mechanism_hypothesis': ('The cohort separates into transcriptional subgroups that differ '
                                 'in the reported marker genes. Reference anchor submission; no '
                                 'mechanistic interpretation was generated.'),
        'confidence': 'low',
        'next_experiment': 'Reference anchor submission; no follow-up proposed.',
    }


def main():
    args = parse_args()
    install_llm_stubs()

    from biodiscoverygym.scoring import EvaluatorV3
    from biodiscoverygym.utils.data_loader import DataLoader
    from biodiscoverygym.utils.hidden_context import DataAnonymizer

    data_dir = Path(args.data_dir)
    loader = DataLoader(data_dir)
    evaluator = EvaluatorV3(data_dir=data_dir)
    results = []

    for cohort in args.cohorts:
        dataset = loader.load_tcga(cohort, tcga_dir=data_dir / 'tcga' / cohort.lower())
        real_genes = list(dataset['expression'].columns)
        anon = DataAnonymizer.mask(dataset)
        for seed in args.seeds:
            smap = sample_id_map_for(anon['expression'], seed)
            rename = {orig: a for a, orig in smap.items()}
            expr = anon['expression'].rename(index=rename)
            meta = anon.get('metadata')
            meta = meta.rename(index=rename) if isinstance(meta, pd.DataFrame) else meta
            mut = anon.get('mutation')
            mut = mut.rename(index=rename) if isinstance(mut, pd.DataFrame) else mut
            rng = np.random.default_rng(seed)

            for mode in args.modes:
                if mode == 'floor':
                    labels, genes = build_floor(expr, rng, real_genes)
                elif mode == 'baseline':
                    labels, genes = build_baseline(expr, rng, args.n_hvg)
                else:
                    labels, genes = build_ceiling(expr, cohort, smap)
                    if labels is None:
                        print(f'  {cohort}/s{seed}/ceiling  SKIPPED — '
                              f'published subtypes cover only {genes} samples')
                        continue

                rep, _ = evaluator.score_and_trace(
                    discovery=discovery_for(labels, genes, cohort),
                    expression=expr, metadata=meta, mutation=mut,
                    sample_id_map=smap, cohort=cohort,
                    messages=[], run_log=None, mislead_cohort=None)
                raw = {k: v for k, v in (rep.raw_scores or {}).items()
                       if isinstance(v, (int, float))}
                got = {k: raw.get(k) for k in DATA_COMPONENTS if raw.get(k) is not None}
                from biodiscoverygym.scoring.evaluator_v2 import COMPONENT_WEIGHTS
                wsum = sum(COMPONENT_WEIGHTS[k] for k in got)
                subtotal = sum(got[k] * COMPONENT_WEIGHTS[k] for k in got) / wsum if wsum else None
                results.append(dict(cohort=cohort, seed=seed, mode=mode, n_clusters=
                                    int(labels.nunique()), n_samples=int(len(labels)),
                                    components=got, data_subtotal=subtotal))
                print(f'  {cohort:5s} s{seed} {mode:9s} k={labels.nunique()} '
                      f'subtotal={subtotal:.3f}  ' +
                      ' '.join(f'{k.split("_")[0][:5]}={v:.2f}' for k, v in got.items()))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({'note': __doc__.split('Usage:')[0].strip(),
               'data_components': DATA_COMPONENTS,
               'llm_components_not_scored': ['mechanism_grounding', 'pathway_validity'],
               'rows': results}, open(args.out, 'w'), indent=1)
    print(f'\n-> {args.out}  ({len(results)} anchor scores)')


if __name__ == '__main__':
    main()
