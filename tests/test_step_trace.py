"""The readable analysis steps are deterministic and read code / output by fixed rules."""
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from scripts.report.step_trace import describe_code, key_results  # noqa: E402


def test_templates_and_loop_values():
    code = ("v = X.var().sort_values(ascending=False).head(1500).index\n"
            "p = PCA(10).fit(Z)\n"
            "for k in [3, 4]:\n    lab = KMeans(k, n_init=10).fit_predict(P)\n"
            "lab2 = KMeans(2).fit_predict(P)\n"
            "r = multivariate_logrank_test(t, lab, e)\n"
            "json.dump(g, open(output_dir / 'grouping.json', 'w'))\n")
    assert describe_code(code) == ["the 1500 most variable genes", "PCA (10 components)",
                                   "k-means (k = 3, 4, 2)", "log-rank test", "saved grouping.json"]
    assert describe_code("print(expression.shape)") == []
    assert describe_code("def (") == ["(code does not parse)"]


def test_result_lines_verbatim():
    out = "shapes (427, 100)\n2 [285 142] 0.0143\n               coef         p\ncovariate\nhi  -0.32  0.015\nage 0.02 0.002\nok\n"
    assert key_results(out) == ["2 [285 142] 0.0143", "               coef         p", "covariate",
                                "hi  -0.32  0.015", "age 0.02 0.002"]
    assert key_results("nothing statistical here") == []


def test_same_input_same_rows():
    code = "for k in range(2, 5):\n    KMeans(k)\nCoxPHFitter().fit(df, 't', 'e')\n"
    assert describe_code(code) == describe_code(code) == ["k-means (k = 2, 3, 4)", "Cox regression"]
