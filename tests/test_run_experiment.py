"""The experiment runner expands a config into episodes and builds their commands (no API)."""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from scripts.run.run_experiment import cells, command, done  # noqa: E402


def test_e1_plan(tmp_path):
    cfg = yaml.safe_load((ROOT / "configs/experiments/e1.yaml").read_text())
    plan = cells(cfg)
    assert len(plan) == 5 * 2 * 2 * 3
    assert len({(c["protocol"], c["label"]) for c in plan}) == 60
    assert all((ROOT / "configs/schedules" / f"{c['schedule']}.yaml").exists() for c in plan)
    sub = cells(cfg, {"arm": "F2b", "protocol": "free"})
    assert len(sub) == 6 and {c["label"] for c in sub} == {f"f2b_{co}_s{s}" for co in ("ov", "lusc") for s in (42, 7, 123)}
    v3 = next(c for c in plan if c["protocol"] == "v3")
    cmd = command(cfg, v3, tmp_path)
    assert cmd[cmd.index("--answer-block") + 1] == "never" and cmd[cmd.index("--protocol") + 1] == "v3"
    fr = next(c for c in plan if c["protocol"] == "free")
    assert "--answer-block" not in command(cfg, fr, tmp_path)
    assert not done(tmp_path, v3["label"])
    (tmp_path / v3["label"]).mkdir()
    (tmp_path / v3["label"] / f"{v3['label']}.json").write_text("{}")
    assert done(tmp_path, v3["label"])
