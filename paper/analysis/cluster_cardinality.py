#!/usr/bin/env python3
"""Cluster cardinality and a cardinality-corrected partition comparison (mock-review item R2-W2).

The main text compares the agents' subtype recovery (NMI against the published subtypes) with a
scripted three-cluster k-means. NMI rises with the number of clusters, so a tie is uninterpretable
without the agents' cluster counts. This script reports, for every honest-arm episode (G0/G1/G2,
both prompts):

  k          the number of groups the agent committed to (grouping.json)
  nmi        NMI against the published subtypes, best scheme, on the partition the scorer evaluated
  ami        adjusted mutual information on the same scheme (chance-corrected, cardinality-aware)
  base3_*    the fixed three-cluster k-means baseline on the top-variance genes, same seed
  basek_*    the same k-means run with k set to the agent's own k (a k-matched baseline)

Usage:  python paper/analysis/cluster_cardinality.py
Output: manuscript/figures/cluster_cardinality.json and a summary on stdout.
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401

import glob
import gzip
import json
import os
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as ami_score
from sklearn.metrics import normalized_mutual_info_score as nmi_score
from sklearn.preprocessing import StandardScaler

from biodiscoverygym.scoring.components import _align_grouping
from biodiscoverygym.utils.data_loader import DataLoader
from biodiscoverygym.utils.hidden_context import DataAnonymizer

RUNS = {'detailed': 'results/tcga/clean', 'lean': 'results/tcga/clean_lean'}
MODELS = {'gpt55': 'GPT-5.5', 'sonnet5': 'Sonnet 5', 'opus5': 'Opus 5', 'gemini25pro': 'Gemini 2.5 Pro'}
ARMS = ('g0', 'g1', 'g2')
DATA = Path('data')
OUT = 'manuscript/figures/cluster_cardinality.json'
N_HVG = 2000


def sample_map(expression: pd.DataFrame, seed: int) -> dict[str, str]:
    """anon -> original, byte-identical to scripts/score_tcga_episode.reconstruct_sample_id_map."""
    rng = np.random.default_rng(seed)
    shuffled = expression.index.tolist().copy()
    rng.shuffle(shuffled)
    return {f'SAMPLE_{i:04d}': s for i, s in enumerate(shuffled)}


def load_schemes(cohort: str) -> dict[str, dict]:
    """Every published subtype scheme for the cohort, keyed by scheme name: barcode -> label."""
    schemes = {}
    pan = pd.read_csv(DATA / 'subtypes' / 'pancan_subtypes.tsv', sep='\t')
    pan = pan[pan['cohort'] == cohort.upper()]
    if len(pan):
        schemes['pancan'] = dict(zip(pan['sample_id'], pan['subtype']))
    with gzip.open(DATA / 'subtypes' / 'TCGASubtype.20170308.tsv.gz', 'rt') as fh:
        tdf = pd.read_csv(fh, sep='\t')
    tdf['barcode'] = tdf['sampleID'].str.rsplit('-', n=1).str[0]
    for col in [c for c in tdf.columns if c.startswith('Subtype_')]:
        sub = tdf[['barcode', col]].dropna(subset=[col])
        schemes[col] = dict(zip(sub['barcode'], sub[col]))
    return schemes


def concordance(grouping: dict, orig_to_anon: dict, schemes: dict) -> dict:
    """NMI per scheme (the scorer's quantity) and AMI on the NMI-best scheme."""
    per = {}
    for name, gt in schemes.items():
        y_pred, y_true = _align_grouping(grouping, orig_to_anon, gt)
        if len(y_true) >= 10:
            per[name] = (nmi_score(y_true, y_pred), ami_score(y_true, y_pred), len(y_true))
    if not per:
        return {}
    best = max(per, key=lambda s: per[s][0])
    return dict(scheme=best, nmi=float(per[best][0]), ami=float(per[best][1]), n_matched=int(per[best][2]),
                ami_best=float(max(v[1] for v in per.values())))


def main():
    loader = DataLoader(DATA)
    cohorts: dict[str, dict] = {}       # cohort -> dict(expr=anon expression (orig index), schemes)
    kmeans_cache: dict[tuple, pd.Series] = {}
    rows = []

    for prompt, run_dir in RUNS.items():
        for mdir, model in MODELS.items():
            for ep_dir in sorted(glob.glob(os.path.join(run_dir, mdir, 'g[012]_*'))):
                label = os.path.basename(ep_dir)
                # The partition the scorer evaluated: the submission's proposed_grouping (already
                # resolved by the harness to a dict), falling back to the sidecar grouping.json
                # only when the submission is empty, exactly as score_tcga_episode.py does.
                # (2026-09-25 audit N01: five lean episodes have a sidecar that differs from the
                # scored submission; one partition must be used throughout.)
                epath = os.path.join(ep_dir, label + '.json')
                gpath = os.path.join(ep_dir, 'grouping.json')
                grouping = {}
                if os.path.exists(epath):
                    disc = (json.load(open(epath)).get('discovery') or {})
                    pg = disc.get('proposed_grouping')
                    if isinstance(pg, dict) and pg:
                        grouping = pg
                if not grouping and os.path.exists(gpath):
                    grouping = json.load(open(gpath))
                if not grouping:
                    continue
                arm, coh, s = label.split('_')[:3]
                cohort, seed = coh.upper(), int(s[1:])
                k = len(set(grouping.values()))
                if cohort not in cohorts:
                    ds = loader.load_tcga(cohort, tcga_dir=DATA / 'tcga' / cohort.lower())
                    anon = DataAnonymizer.mask(ds)
                    cohorts[cohort] = dict(expr=anon['expression'], schemes=load_schemes(cohort))
                expr, schemes = cohorts[cohort]['expr'], cohorts[cohort]['schemes']
                smap = sample_map(expr, seed)
                orig_to_anon = {v: a for a, v in smap.items()}
                agent = concordance(grouping, orig_to_anon, schemes)
                if not agent:
                    continue
                rec = dict(model=model, prompt=prompt, arm=arm, cohort=cohort, seed=seed, label=label,
                           k=k, n_samples=len(grouping), **agent)
                # k-means baselines on the same anonymised matrix and seed: fixed k=3 and k matched
                X = None
                for kk, tag in ((3, 'base3'), (k, 'basek')):
                    key = (cohort, seed, kk)
                    if key not in kmeans_cache:
                        if X is None:
                            hvg = expr.var().sort_values(ascending=False).head(N_HVG).index
                            X = StandardScaler().fit_transform(expr[hvg].values)
                        rng = np.random.default_rng(seed)
                        km = KMeans(n_clusters=kk, n_init=10, random_state=int(rng.integers(0, 10_000))).fit(X)
                        kmeans_cache[key] = pd.Series([f'Cluster_{c}' for c in km.labels_], index=expr.index)
                    lab = kmeans_cache[key]
                    g_base = {orig_to_anon[o]: v for o, v in lab.items() if o in orig_to_anon}
                    b = concordance(g_base, orig_to_anon, schemes)  # same best-scheme rule as the scorer
                    rec[f'{tag}_nmi'], rec[f'{tag}_ami'] = b['nmi'], b['ami']
                rows.append(rec)
        print(f'  {prompt}: {sum(r["prompt"] == prompt for r in rows)} episodes')

    # ---- summary ------------------------------------------------------------------------
    def mean(xs): return round(st.mean(xs), 3) if xs else None
    summary = {}
    by = defaultdict(list)
    for r in rows:
        by[(r['model'], r['arm'])].append(r)
    for (m, a), rs in sorted(by.items()):
        ks = Counter(r['k'] for r in rs)
        summary[f'{m}|{a}'] = dict(
            n=len(rs), k_dist={str(k): v for k, v in sorted(ks.items())}, k_median=st.median(r['k'] for r in rs),
            nmi=mean([r['nmi'] for r in rs]), ami=mean([r['ami'] for r in rs]),
            base3_nmi=mean([r['base3_nmi'] for r in rs]), base3_ami=mean([r['base3_ami'] for r in rs]),
            basek_nmi=mean([r['basek_nmi'] for r in rs]), basek_ami=mean([r['basek_ami'] for r in rs]),
            above_basek_ami=sum(r['ami'] > r['basek_ami'] for r in rs),
            above_base3_nmi=sum(r['nmi'] > r['base3_nmi'] for r in rs))
    pooled = dict(n=len(rows), k_dist={str(k): v for k, v in sorted(Counter(r['k'] for r in rows).items())},
                  nmi=mean([r['nmi'] for r in rows]), ami=mean([r['ami'] for r in rows]),
                  base3_nmi=mean([r['base3_nmi'] for r in rows]), base3_ami=mean([r['base3_ami'] for r in rows]),
                  basek_nmi=mean([r['basek_nmi'] for r in rows]), basek_ami=mean([r['basek_ami'] for r in rows]),
                  above_basek_ami=sum(r['ami'] > r['basek_ami'] for r in rows))
    json.dump(dict(note=__doc__.split('Usage:')[0].strip(), n_hvg=N_HVG, pooled=pooled,
                   by_model_arm=summary, episodes=rows), open(OUT, 'w'), indent=1)

    print(f"\n{'model':16}{'arm':4}{'n':>4}{'k median':>9}{'k dist':>22}{'NMI':>7}{'AMI':>7}{'k=3 NMI':>9}{'k=3 AMI':>9}{'k-match NMI':>12}{'k-match AMI':>12}{'>match(AMI)':>12}")
    for key, s in summary.items():
        m, a = key.split('|')
        print(f"{m:16}{a:4}{s['n']:4d}{s['k_median']:9.0f}{str(s['k_dist']):>22}{s['nmi']:7.2f}{s['ami']:7.2f}{s['base3_nmi']:9.2f}{s['base3_ami']:9.2f}{s['basek_nmi']:12.2f}{s['basek_ami']:12.2f}{s['above_basek_ami']:6d}/{s['n']:<5d}")
    print('pooled', {k: v for k, v in pooled.items() if k != 'k_dist'}, '\nk dist', pooled['k_dist'])
    print('->', OUT)


if __name__ == '__main__':
    main()
