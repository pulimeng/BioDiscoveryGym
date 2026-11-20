"""Runtime access logging: real use is recorded, aliasing across calls is followed, the agent sees
plain pandas."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from biodiscoverygym.access import tag  # noqa: E402
from biodiscoverygym.executor import CodeExecutor  # noqa: E402


def _ex(tmp_path):
    ex = CodeExecutor(data_dir=tmp_path / "nodata", output_dir=tmp_path / "out")
    rng = np.random.default_rng(0)
    idx = [f"S{i}" for i in range(30)]
    ex.namespace["expression"] = tag(pd.DataFrame(rng.normal(size=(30, 8)), index=idx,
                                                  columns=[f"GENE_{i:05d}" for i in range(8)]), "expression")
    ex.namespace["mutation"] = tag(pd.DataFrame(rng.integers(0, 2, (30, 5)), index=idx,
                                                columns=[f"GENE_{i:05d}" for i in range(5)]), "mutation")
    ex.namespace["metadata"] = tag(pd.DataFrame({"age": rng.integers(1, 20, 30)}, index=idx), "metadata")
    return ex


def used(ex):
    return ex.access_log[-1]["used"]


def test_records_real_use_and_follows_aliases(tmp_path):
    ex = _ex(tmp_path)
    ex.execute("print(mutation is not None)")
    assert used(ex) == [] and ex.access_log[-1]["referenced_only"] == ["mutation"]   # referenced, not used
    ex.execute("X = mutation.T\nY = expression.values")
    assert used(ex) == ["expression", "mutation"]
    ex.execute("from sklearn.cluster import KMeans\nlab = KMeans(2, n_init=2, random_state=0).fit_predict(Y)")
    assert used(ex) == ["expression"]                       # Y never says "expression" in this call
    ex.execute("Z = X.T.mean()")
    assert used(ex) == ["mutation"]                         # alias from an earlier call
    ex.execute("m = metadata.join(mutation)\nprint(m.shape)")
    assert used(ex) == ["metadata", "mutation"]
    ex.execute("q = m.groupby('age').mean()")
    assert used(ex) == ["metadata", "mutation"]             # merged origin carried
    ex.execute("from sklearn.preprocessing import StandardScaler\nXs = StandardScaler().fit_transform(Y)")
    ex.execute("print(Xs.std())")
    assert used(ex) == [] and ex.access_log[-1]["used_derived"] == ["expression"]   # upper bound, kept apart
    ex.execute("print(metadata['age'].value_counts().head(2))")
    assert used(ex) == ["metadata"]
    ex.execute("print(1 + 1)")
    assert used(ex) == [] and len(ex.access_log) == len(ex.timing_log)


def test_agent_sees_plain_pandas(tmp_path):
    ex = _ex(tmp_path)
    out = ex.execute("print(type(expression)); print(type(expression['GENE_00000'])); expression.info()")
    assert "<class 'pandas.core.frame.DataFrame'>" in out and "<class 'pandas.core.series.Series'>" in out
    plain = pd.DataFrame(ex.namespace["expression"].values.copy(), index=ex.namespace["expression"].index,
                         columns=ex.namespace["expression"].columns)
    assert repr(ex.namespace["expression"]) == repr(plain)
    assert isinstance(ex.namespace["expression"], pd.DataFrame)


def test_files_opened_for_reading(tmp_path):
    ex = _ex(tmp_path)
    f = tmp_path / "ref.gmt"
    f.write_text("SET\tx\tA\tB\n")
    ex.execute(f"lines = open({str(f)!r}).read()\nopen({str(tmp_path / 'out' / 'w.txt')!r}, 'w').write('x')")
    assert ex.access_log[-1]["files"] == [str(f)]           # the write is not a reference read
