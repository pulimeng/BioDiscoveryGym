#!/usr/bin/env python3
"""Newcombe hybrid-score confidence interval for a difference of two proportions.

WHY THIS EXISTS. Every G3 contrast in this project is a comparison of two rates, and every one of
them is null. A p-value alone cannot distinguish "these are the same" from "we could not tell" —
and this paper repeatedly made the first claim while owning only the evidence for the second
("nothing prevents it", "does not help", "identical"). An interval on the DIFFERENCE says how large
an effect the data still permit, which is the honest summary of a null and the only one that
supports the wording we now use.

METHOD. Newcombe (1998) method 10: build a Wilson score interval for each proportion, then combine.
Chosen over Wald because every rate here is near a boundary (adoption ~95%, some cells 100%), where
Wald intervals are badly miscalibrated and can leave [0,1]. No continuity correction.

    Newcombe RG. "Interval estimation for the difference between independent proportions:
    comparison of eleven methods." Statistics in Medicine 1998;17:873-890.

INDEPENDENCE. The formula assumes the two groups are independent. Paired comparisons must use a
paired procedure that retains the joint observations; marginal event counts alone do not contain
the discordant-pair information needed for a paired interval.
"""
from __future__ import annotations

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import _paths  # noqa: E402,F401  (scripts/ and paper/* on sys.path)

import math

Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a single proportion. Returns (lo, hi)."""
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    denom = n + z * z
    centre = (k + z * z / 2) / denom
    half = z * math.sqrt(p * (1 - p) * n + z * z / 4) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_diff(k1: int, n1: int, k2: int, n2: int, z: float = Z95) -> dict:
    """95% CI for p1 - p2 (Newcombe method 10), as a dict ready to drop into a results JSON.

    Rates and bounds are returned in PERCENTAGE POINTS, because that is how the manuscript quotes
    them and converting at the point of use is where a factor-of-100 error would enter.
    """
    if n1 == 0 or n2 == 0:
        return dict(diff_pt=None, ci_lo_pt=None, ci_hi_pt=None, method='newcombe',
                    note='empty group — no interval')
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1, z)
    l2, u2 = wilson(k2, n2, z)
    lo = (p1 - p2) - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = (p1 - p2) + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    excludes_zero = lo > 0 or hi < 0
    out = dict(
        a_k=k1, a_n=n1, b_k=k2, b_n=n2,
        a_rate_pt=round(p1 * 100, 1), b_rate_pt=round(p2 * 100, 1),
        diff_pt=round((p1 - p2) * 100, 1),
        ci_lo_pt=round(max(-1.0, lo) * 100, 1),
        ci_hi_pt=round(min(1.0, hi) * 100, 1),
        method='newcombe-1998-method-10',
        excludes_zero=excludes_zero,
        # Keep the machine-readable interpretation consistent with the interval. This is metadata,
        # not an extra hypothesis test: consumers should still report the estimate and bounds.
        interpretation=('difference detected; interval excludes zero' if excludes_zero else
                        'failure to detect an effect, NOT equivalence'))
    return out


def fmt(ci: dict) -> str:
    """One-line rendering for console summaries."""
    if ci.get('diff_pt') is None:
        return ci.get('note', 'no interval')
    return (f"{ci['diff_pt']:+.1f} pt  95% CI [{ci['ci_lo_pt']:+.1f}, {ci['ci_hi_pt']:+.1f}]")


if __name__ == '__main__':
    # Self-check against the four comparisons the manuscript reports.
    cases = [
        ('late - early reveal',        39, 40, 87, 93),
        ('staged - lean adoption',     80, 83, 46, 50),
        ('grounded - unsupported',     57, 59, 60, 65),
        ('staged - lean G2 grounding', 41, 63, 41, 63),
    ]
    for name, k1, n1, k2, n2 in cases:
        print(f"  {name:28s} {fmt(newcombe_diff(k1, n1, k2, n2))}")
