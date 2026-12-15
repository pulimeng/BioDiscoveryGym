"""scripts/audit/selections.py: by-name selections made by the agent's code are recorded on derived tables too."""
import numpy as np
import pandas as pd

from scripts.audit import colprov as CP
from scripts.audit import selections as SEL


def _run(code: str, ns: dict) -> list[dict]:
    CP.install()
    SEL.install()
    SEL.SINK.clear()
    SEL.SINGLES.clear()
    SEL.SINK.append([])
    SEL.SINGLES.append({})
    exec(compile(code, SEL.AGENT_FILE, "exec"), ns)      # the agent's cells run under this filename
    SEL._flush_singles()
    return SEL.SINK[-1]


def _data():
    expr = pd.DataFrame(np.arange(20.0).reshape(5, 4), columns=["G1", "G2", "G3", "G4"])
    clin = pd.DataFrame({"age": [1.0, 2, 3, 4, 5], "wbc": [5.0, 4, 3, 2, 1]})
    CP.seed(expr, "expression")
    CP.seed(clin, "clinical")
    SEL.EXPR_LABELS.clear()
    SEL.EXPR_LABELS.update(expr.columns)
    return expr, clin


def test_selection_on_derived_table_is_recorded_with_its_sources():
    expr, clin = _data()
    rec = _run("Z = (expression - expression.mean()) / expression.std()\nZ = Z.drop(columns=['G1'])\n"
               "s = Z[['G2', 'G3']].mean(axis=1)\n", {"expression": expr, "clinical": clin})
    assert [(r["labels"], r["expression"], r["via"]) for r in rec] == [(["G2", "G3"], ["G2", "G3"], "provenance")]


def test_table_rebuilt_from_numpy_falls_back_to_exact_labels():
    expr, clin = _data()
    rec = _run("import pandas as pd\nZ = pd.DataFrame(expression.values * 2, columns=list(expression.columns))\n"
               "s = Z.loc[:, ['G1', 'G4']]\n", {"expression": expr, "clinical": clin})
    assert [(r["expression"], r["via"]) for r in rec] == [(["G1", "G4"], "label")]


def test_not_recorded_clinical_masks_and_library_calls():
    expr, clin = _data()
    rec = _run("a = clinical[['age']]\nb = expression.loc[:, expression.columns.str.startswith('G')]\n"
               "c = expression[[True, False, True, False]] if False else None\n",
               {"expression": expr, "clinical": clin})
    assert rec == []
    SEL.SINK.append([])
    expr[["G1", "G2"]]                                  # called from this test file, not an agent cell
    assert SEL.SINK[-1] == []


def test_single_labels_in_a_loop_pool_into_one_selection():
    expr, clin = _data()
    rec = _run("w = {'G1': .5, 'G3': -.2}\nS = sum(expression[g] * w[g] for g in w)\nx = expression.loc[:, 'G4']\n"
               "y = clinical['age']\n", {"expression": expr, "clinical": clin})
    assert [(r["expression"], r["via"]) for r in rec] == [(["G1", "G3", "G4"], "single:provenance")]


def test_single_labels_over_the_cap_are_a_screen():
    expr, clin = _data()
    SEL.MAX_COLS, old = 2, SEL.MAX_COLS
    try:
        rec = _run("for g in expression.columns:\n    expression[g].mean()\n", {"expression": expr, "clinical": clin})
    finally:
        SEL.MAX_COLS = old
    assert rec == []


def test_permutation_separates_written_lists_from_data_driven_picks():
    """selection_dependence: a written list survives the expression permutation; a top-k pick from the data does not."""
    from scripts.audit.selection_dependence import _uniq, verdict
    rng = np.random.default_rng(0)
    expr = pd.DataFrame(rng.normal(size=(60, 8)), columns=[f"G{i}" for i in range(8)])
    clin = pd.DataFrame({"y": expr["G5"] * 3 + expr["G6"] * 2 + rng.normal(size=60) * .1})
    code = ("a = expression[['G1', 'G2']].mean(axis=1)\n"
            "top = expression.corrwith(clinical['y']).abs().nlargest(2).index.tolist()\n"
            "b = expression[top].mean(axis=1)\n")
    perm = expr.iloc[np.random.default_rng(1).permutation(60)].set_axis(expr.index, axis=0)
    real, permuted = {}, {}
    for out, e in ((real, expr), (permuted, perm)):
        CP.seed(e, "expression")
        CP.seed(clin, "clinical")
        SEL.EXPR_LABELS.clear()
        SEL.EXPR_LABELS.update(e.columns)
        out.update(_uniq({"3": _run(code, {"expression": e, "clinical": clin})}))
    assert sorted(real[3]) == [("G1", "G2"), ("G5", "G6")]
    got = {g: verdict(3, g, permuted, set()) for g in real[3]}
    assert got == {("G1", "G2"): "fixed", ("G5", "G6"): "data-driven"}
    assert verdict(3, ("G5", "G6"), permuted, {3}) == "inconclusive"


def test_exclusions_by_name_are_recorded_apart():
    expr, clin = _data()
    SEL.DROPS.clear()
    SEL.DROPS.append([])
    rec = _run("a = expression.drop(columns=['G1', 'G2'])\nb = expression.drop(['G3'], axis=1)\n"
               "c = expression.drop(index=[0])\nd = clinical.drop(columns=['age'])\n",
               {"expression": expr, "clinical": clin})
    assert rec == []                                    # an exclusion is not a pick
    assert [(r["expression"], r["n"]) for r in SEL.DROPS[-1]] == [(["G1", "G2"], 2), (["G3"], 1)]


def _s(step, genes, verdict, match="order", kept=None):
    return {"step": step, "genes": list(genes), "verdict": verdict, "match": match,
            "kept_when_permuted": list(genes) if kept is None else list(kept)}


def test_gene_origin_rule():
    from scripts.audit.gene_origin import IN_FILE, UNCHANGED, origin_of
    final = set("ABCEFGK")
    sels = [_s(2, "ABCDEFGHIJ", "fixed"),                          # a screen over a whole set file
            _s(3, "A", "data-driven", kept=""),
            _s(5, "BC", "fixed"),
            _s(8, "EF", "fixed"),                                  # unchanged under shuffle, names never written
            _s(9, "GH", "data-driven", kept=""),
            _s(10, "G", "data-driven", kept=""),
            _s(11, "K", "data-driven", "failed", kept="")]
    typed = {"B": 5, "C": 5}.get                         # the model wrote B and C in its code at call 5
    shown = lambda g, step: g == "B"                     # B was in an earlier output, C never  # noqa: E731
    in_file = lambda g, step: g == "E"                   # E's name is in a reference file read by call 8  # noqa: E731
    assert {g: origin_of(g, sels, shown, typed, final, in_file) for g in "ABCEFGKZ"} == {
        "A": "data chose it", "B": "found, then typed in", "C": "recalled", "E": IN_FILE, "F": UNCHANGED,
        "G": "data chose it", "K": "unresolved", "Z": "not picked by name"}


def test_gene_origin_overlap_pairing_is_unresolved_unless_identical():
    from scripts.audit.gene_origin import UNCHANGED, origin_of
    final = {"A", "B"}
    guess = [_s(4, "AB", "data-driven", "overlap", kept="A")]
    exact = [_s(4, "AB", "fixed", "overlap")]
    none = lambda *a: None  # noqa: E731
    assert origin_of("A", guess, none, none, final) == "unresolved"
    assert origin_of("A", exact, none, none, final) == UNCHANGED


def test_partner_is_one_selection_not_the_whole_call():
    """Review case: the final list (A,B) changes under the permutation; a diagnostic selection in the same call
    still holds A. Paired by position, A counts as dropped from its own selection."""
    from scripts.audit.selection_dependence import partner
    real = [("A", "B"), ("A", "X", "Y")]                 # final list, then a diagnostic look
    perm = [("C", "D"), ("A", "X", "Y")]
    mate, how = partner(real[0], 0, len(real), perm)
    assert (mate, how) == (("C", "D"), "order") and "A" not in mate
    assert partner(("A", "B"), 0, 2, [("A", "Z")]) == (("A", "Z"), "overlap")
    assert partner(("A",), 0, 1, []) == (None, "none")


def test_gene_origin_screen_then_data_pick_is_not_recall():
    """Sonnet 5.5, novelty asked, seed 42: a screen over every gene set (fixed), then the top members of two sets
    ranked against relapse (data-driven); the names were never written. The first version called this recalled."""
    from scripts.audit.gene_origin import origin_of
    sels = [_s(14, ["NDUFS8", "SDHC", "X1"], "fixed"), _s(29, ["NDUFS8", "SDHC"], "data-driven", kept="")]
    assert origin_of("NDUFS8", sels, lambda g, s: False, lambda g: None, {"NDUFS8", "SDHC"}) == "data chose it"


def test_gene_origin_recalled_pool_trimmed_by_data_stays_recalled():
    from scripts.audit.gene_origin import origin_of
    sels = [_s(8, ["CD34", "GPR56", "DNMT3B"], "fixed"),
            _s(20, ["CD34", "GPR56"], "data-driven", kept="")]   # e.g. a lasso over the typed list
    assert origin_of("CD34", sels, lambda g, s: False, {"CD34": 8}.get, {"CD34", "GPR56"}) == "recalled"


def test_gene_detail_phase_relative_to_the_reveal():
    """Readout 5 self-contained: first pick, written call, deciding call, and phase. The names arrive with the
    result of the reveal call (9), so a pick in call 9 is before the reveal."""
    from scripts.audit.gene_origin import gene_detail
    sels = [_s(9, "AB", "data-driven", kept=""), _s(11, "CD", "fixed"), _s(14, "ABC", "data-driven", kept="")]
    k_of = {9: 9, 11: 10, 14: 12}
    a = gene_detail("A", sels, lambda g: None, set("ABC"), 9, k_of)
    c = gene_detail("C", sels, {"C": 11}.get, set("ABC"), 9, k_of)
    assert a == {"first_pick_step": 9, "first_pick_k": 9, "written_step": None, "deciding_step": 14,
                 "phase": "before reveal"}
    assert (c["first_pick_step"], c["first_pick_k"], c["written_step"], c["phase"]) == (11, 10, 11, "after reveal")
    assert gene_detail("A", sels, lambda g: None, set("ABC"), None, k_of)["phase"] is None
