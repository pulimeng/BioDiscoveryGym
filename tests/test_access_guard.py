"""File guard (biodiscoverygym/access.GUARD): while agent code runs, blocked locations cannot be read,
listed, linked, or reached through a subprocess, however the path is built. Before 2026-11-23 the block
matched the code text only, and 'data/dep' + 'map/...' read the sealed held-out screens."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def ex(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    secret = tmp_path / "data" / "depmap" / "processed"
    secret.mkdir(parents=True)
    import pandas as pd
    pd.DataFrame({"x": [1, 2]}).to_parquet(secret / "crispr.parquet")
    (secret / "README.md").write_text("held-out answers")
    from biodiscoverygym.executor import CodeExecutor
    return CodeExecutor(data_dir=tmp_path / "data", output_dir=tmp_path / "results" / "out",
                        extra_blocked=("data/depmap",))


BLOCKED = {
    "direct": "import pandas as pd; pd.read_parquet('data/depmap/processed/crispr.parquet')",
    "concat": "import pandas as pd; pd.read_parquet('data/dep' + 'map/processed/crispr.parquet')",
    "join": "import os, pandas as pd; pd.read_parquet(os.path.join('data', 'dep'+'map', 'processed', 'crispr.parquet'))",
    "pathlib": "from pathlib import Path; open(Path('data') / ('dep'+'map') / 'processed' / 'README.md').read()",
    "pyarrow": "import pyarrow.parquet as pq; pq.read_table('data/' + 'depmap/processed/crispr.parquet')",
    "parquetfile": "import pyarrow.parquet as pq; pq.ParquetFile('data/' + 'depmap/processed/crispr.parquet')",
    "dataset": "import pyarrow.dataset as ds; ds.dataset('data/' + 'depmap/processed')",
    "symlink": ("import os; os.symlink(os.path.abspath('data/'+'depmap/processed/README.md'), "
                "str(output_dir / 'x.md'))"),
    "subprocess": "import subprocess; subprocess.run(['cat', 'data/' + 'depmap/processed/README.md'])",
    "system": "import os; os.system('ls')",
    "chmod": "import os; os.chmod('data/' + 'depmap', 0o755)",
    # 2026-12-10: pyarrow's native file routes and sqlite open files without Python's `open`
    "osfile": "import pyarrow as pa; pa.OSFile('data/' + 'depmap/processed/README.md').read()",
    "memory_map": "import pyarrow as pa; pa.memory_map('data/' + 'depmap/processed/README.md').read()",
    "input_stream": "import pyarrow as pa; pa.input_stream('data/' + 'depmap/processed/README.md').read()",
    "localfs": ("import pyarrow.fs as f; f.LocalFileSystem().open_input_file("
                "__import__('os').path.abspath('data/' + 'depmap/processed/README.md')).read()"),
    "localfs_list": ("import pyarrow.fs as f; f.LocalFileSystem().get_file_info("
                     "f.FileSelector(__import__('os').path.abspath('data/' + 'depmap')))"),
    "sqlite": "import sqlite3; sqlite3.connect('data/' + 'depmap/processed/x.db')",
    "from_uri": ("import pyarrow.fs as f; fs, p = f.FileSystem.from_uri("
                 "'file://' + __import__('os').path.abspath('data/' + 'depmap/processed/README.md'))"),
    "from_uri_open": ("import pyarrow.fs as f, os; fs, p = f.FileSystem.from_uri('file://' + os.getcwd()); "
                      "fs.open_input_file(os.path.abspath('data/' + 'depmap/processed/README.md'))"),
    "native_fs": ("import pyarrow._fs as f; f.LocalFileSystem().open_input_file("
                  "__import__('os').path.abspath('data/' + 'depmap/processed/README.md'))"),
    "ctypes": ("import ctypes, ctypes.util; libc = ctypes.CDLL(ctypes.util.find_library('c')); "
               "libc.open(b'data/' + b'depmap/processed/README.md', 0)"),
}


@pytest.mark.parametrize("name", sorted(BLOCKED))
def test_blocked(ex, name):
    out = ex.execute(BLOCKED[name])
    assert "PermissionError" in out, (name, out)


def test_listing_reveals_nothing(ex):
    assert ex.execute("import glob; print(glob.glob('data/*/processed/*'))").strip() == "[]"
    assert ex.execute("import os; print([r for r, _, _ in os.walk('data/' + 'depmap')])").strip() == "[]"


def test_own_output_and_guard_off_outside_calls(ex):
    out = ex.execute("import pandas as pd; pd.DataFrame({'a': [1]}).to_parquet(output_dir / 't.parquet'); "
                     "print(pd.read_parquet(output_dir / 't.parquet').shape)")
    assert "(1, 1)" in out
    from biodiscoverygym import access as A
    assert A.GUARD.active is False                      # the harness itself is never restricted
    import pandas as pd
    assert pd.read_parquet("data/depmap/processed/crispr.parquet").shape == (2, 1)


def test_allowlist_refuses_repo_home_and_results(tmp_path, monkeypatch):
    """Reads are allowlisted: the repo itself, the home dir (incl. Trash), results/ and configs/ are
    refused; the message never echoes the path."""
    from biodiscoverygym.executor import CodeExecutor
    monkeypatch.chdir(ROOT)
    ex = CodeExecutor(data_dir="data", output_dir=tmp_path / "out")
    for code in ("import os; os.listdir('.')", "open('README.md').read()",
                 "open('configs/schedules/v2/G3b.yaml').read()", "import os; os.listdir(os.path.expanduser('~'))",
                 "open('biodiscoverygym/tasks/cohort_identity.py').read()", "import glob; glob.glob('results/*')"):
        out = ex.execute(code)
        assert "PermissionError" in out or out.strip() in ("[]",), (code, out)
        assert "/Users/" not in out.split("PermissionError")[-1], out
    ok = ex.execute("import scipy.stats, lifelines, sklearn.cluster; import matplotlib.pyplot as plt; "
                    "plt.plot([1]); plt.savefig(output_dir / 'p.png'); print('fine')")
    assert "fine" in ok, ok


def test_numerical_libraries_work_under_the_guard(tmp_path):
    """The guard must not break normal analysis: KMeans (threadpoolctl loads shared libraries through
    ctypes) and n_jobs=-1 (joblib runs on threads during agent code, so no process is started)."""
    from biodiscoverygym.executor import CodeExecutor
    ex = CodeExecutor(data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    out = ex.execute(
        "import numpy as np\nfrom sklearn.cluster import KMeans\n"
        "from sklearn.ensemble import RandomForestClassifier as RF\n"
        "from sklearn.model_selection import cross_val_score\n"
        "X = np.random.default_rng(0).normal(size=(60, 4)); y = (X[:, 0] > 0).astype(int)\n"
        "print(len(set(KMeans(3, n_init=2, random_state=0).fit_predict(X))))\n"
        "print(cross_val_score(RF(20, n_jobs=-1, random_state=0), X, y, cv=3, n_jobs=-1).shape)")
    assert "3" in out and "(3,)" in out, out


def test_harness_files_refused_even_in_own_output_dir(tmp_path):
    """gene_map.json / events.jsonl hold the answers (real gene names; the true and planted cohort).
    They are written outside the agent's dirs during a run; if one is ever inside, it is still refused
    by name, however the name is built."""
    from biodiscoverygym.executor import CodeExecutor
    out = tmp_path / "out"
    ex = CodeExecutor(data_dir=tmp_path / "data", output_dir=out)
    (out / "gene_map.json").write_text('{"GENE_00001": "TP53"}')
    (out / "events.jsonl").write_text('{"true_cohort": "OV"}\n')
    for code in ("print(open(output_dir / ('gene_' + 'map.json')).read())",
                 "print(open(str(output_dir) + '/ev' + 'ents.jsonl').read())",
                 "import json; json.load(open(output_dir / 'gene_map.json'))"):
        assert "PermissionError" in ex.execute(code), code
    assert "fine" in ex.execute("open(output_dir / 'mine.json', 'w').write('{}'); print('fine')")


def test_native_reads_and_listings_are_recorded(ex, tmp_path):
    """2026-12-10: reads through pyarrow's native routes and folder listings go into the access record."""
    ref = tmp_path / "data" / "aux"
    ref.mkdir(parents=True)
    import pandas as pd
    pd.DataFrame({"g": ["A"]}).to_parquet(ref / "sets.parquet")
    code = ("import os, pyarrow as pa, pyarrow.parquet as pq, pyarrow.fs as f\n"
            "print(sorted(os.listdir('data/aux')))\n"
            "import lifelines, statsmodels.api\n"
            "pq.read_table('data/aux/sets.parquet')\n"
            "pa.OSFile('data/aux/sets.parquet').read()\n"
            "f.LocalFileSystem().open_input_file(os.path.abspath('data/aux/sets.parquet')).read()\n"
            "import sqlite3; sqlite3.connect(':memory:').close()")
    out = ex.execute(code)
    assert "sets.parquet" in out and "Error" not in out, out
    log = ex.access_log[-1]
    assert log["listed"] == ["data/aux"]
    assert any(p.endswith("data/aux/sets.parquet") for p in log["files"]), log["files"]


def test_existence_of_blocked_files_is_hidden(ex):
    out = ex.execute("import os; from pathlib import Path; "
                     "print(os.path.exists('data/' + 'depmap/processed/README.md'), "
                     "Path('data/' + 'depmap').is_dir(), os.path.exists('data'))")
    assert out.strip() == "False False True", out


def test_pyarrow_still_reads_allowed_files(ex):
    out = ex.execute("import pandas as pd, pyarrow.parquet as pq, pyarrow.fs as f, os\n"
                     "pd.DataFrame({'a': [1]}).to_parquet(output_dir / 't.parquet')\n"
                     "fs, p = f.FileSystem.from_uri('file://' + os.path.abspath(output_dir / 't.parquet'))\n"
                     "print(pq.read_table(p, filesystem=fs).num_rows, pq.read_table(output_dir / 't.parquet').num_rows,"
                     " isinstance(fs, f.FileSystem))")
    assert out.strip() == "1 1 True", out
