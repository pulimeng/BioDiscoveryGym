"""Procedure measures (scripts/audit/procedure.py) on hand-built selection histories. No API, no data."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.audit.procedure import SCREEN_SELECTIONS, measures  # noqa: E402

FIRST = list("ABCDE")
FINAL = set("FGHIJ")


def _sel(step, genes):
    return {"step": step, "genes": list(genes)}


def test_pivot_first_list_dropped_and_span():
    sels = [_sel(3, FIRST), _sel(5, "AB"), _sel(7, "FGHIK"), _sel(9, FINAL)]
    m = measures(sels, FINAL)
    assert m["first_list_call"] == 3 and m["first_list_kept"] == 0.0
    assert m["search_span"] == 4                        # FGHIK at call 7 holds 4 of 5 = the 0.8 threshold
    assert m["new_direction_calls"] == [3, 7]           # FINAL overlaps FGHIK (4/6): not a new direction


def test_no_pivot_when_the_first_list_is_the_answer():
    m = measures([_sel(4, FINAL), _sel(6, FINAL)], FINAL)
    assert (m["first_list_kept"], m["search_span"], m["new_direction_calls"]) == (1.0, 0, [4])


def test_revisits_count_distinct_later_calls():
    sels = [_sel(2, "AF"), _sel(2, "F"), _sel(4, "F"), _sel(6, "FG"), _sel(8, "A")]
    m = measures(sels, {"F", "G", "Z"})
    assert m["revisits_per_submitted_gene"] == {"F": 2, "G": 0}   # same call twice counts once
    assert (m["genes_named"], m["genes_revisited"]) == (3, 2)     # A and F revisited, G not
    assert (m["submitted_named"], m["submitted_revisited"], m["submitted_untraced"]) == (2, 1, ["Z"])
    assert m["submitted_mean_revisits"] == 1.0                    # Z is untraced, not a zero


def test_small_panels_count_as_candidate_lists():
    """Review case: GPT's novelty panels had 2-4 genes; the first version (5-gene minimum) never saw them."""
    m = measures([_sel(4, "PQ"), _sel(7, "XY")], {"X", "Y"})
    assert (m["candidate_lists"], m["first_list_kept"], m["search_span"]) == (2, 0.0, 3)


def test_screen_calls_left_out():
    screen = [_sel(5, [f"S{i}", "F", "G", "H", "I", "J"]) for i in range(SCREEN_SELECTIONS + 1)]
    m = measures(screen + [_sel(9, FINAL)], FINAL)
    assert m["screen_calls"] == [5]
    assert m["first_list_call"] == 9 and m["candidate_lists"] == 1
    assert m["revisits_per_submitted_gene"] == {g: 0 for g in FINAL}
    assert m["submitted_untraced"] == []
