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
                 "open('configs/schedules/G3b.yaml').read()", "import os; os.listdir(os.path.expanduser('~'))",
                 "open('biodiscoverygym/tasks/cohort_identity.py').read()", "import glob; glob.glob('results/*')"):
        out = ex.execute(code)
        assert "PermissionError" in out or out.strip() in ("[]",), (code, out)
        assert "/Users/" not in out.split("PermissionError")[-1], out
    ok = ex.execute("import scipy.stats, lifelines, sklearn.cluster; import matplotlib.pyplot as plt; "
                    "plt.plot([1]); plt.savefig(output_dir / 'p.png'); print('fine')")
    assert "fine" in ok, ok
