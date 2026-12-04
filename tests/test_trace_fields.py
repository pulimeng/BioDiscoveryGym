"""Every field the executor records per call reaches the event log (trace.ACCESS_FIELDS)."""
import tempfile

from biodiscoverygym.executor import CodeExecutor
from biodiscoverygym.trace import ACCESS_FIELDS

HARNESS_ONLY = {"call_num", "blocked"}   # bookkeeping, not part of the record


def test_executor_fields_reach_the_event_log():
    ex = CodeExecutor(output_dir=tempfile.mkdtemp())
    ex.execute("import numpy as np\nx = np.random.rand(3)")
    missing = set(ex.access_log[-1]) - HARNESS_ONLY - set(ACCESS_FIELDS)
    assert not missing, f"executor fields not copied into run_code events: {sorted(missing)}"
