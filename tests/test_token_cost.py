"""scripts/score/token_cost.py: the classes sum exactly to the reported tokens, and a call's context is charged
to it for every later turn."""
from scripts.score.token_cost import account


def test_split_is_exact_and_charges_context_growth():
    # opening prompt 100; call 1 adds 50 to the context, call 2 adds 30 (e.g. reasoning dropped), call 3 is last
    turns = [{"step": 0, "input_tokens": 100, "output_tokens": 20, "tool_calls": ["run_code"]},
             {"step": 1, "input_tokens": 150, "output_tokens": 40, "tool_calls": ["run_code"]},
             {"step": 2, "input_tokens": 180, "output_tokens": 10, "tool_calls": ["submit_discovery"]}]
    by, calls = account(turns, lambda step, tool: {1: "on path", 2: "off path, before commit"}.get(step, "protocol"))
    assert sum(v["total"] for v in by.values()) == sum(t["input_tokens"] + t["output_tokens"] for t in turns)
    assert by["opening prompt"]["reread"] == 300                         # re-read on all 3 turns
    assert (by["on path"]["generated"], by["on path"]["reread"]) == (20, 100)   # +50, read on 2 later turns
    assert by["off path, before commit"]["reread"] == 30                 # +30, read on 1 later turn
    assert [c["added_to_context"] for c in calls] == [50, 30, 0]
