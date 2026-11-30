"""Model roster + Anthropic request shape (no API calls: the SDK client is faked)."""
import sys, types, inspect
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))
from types import SimpleNamespace as NS
from agents.adapters.anthropic_adapter import AnthropicAdapter
from agents.adapters.openai_adapter import OpenAIAdapter
from agents.adapters.gemini_adapter import GeminiAdapter
from biodiscoverygym.models import ROSTER, DEFAULT_AGENT_MODEL, DEFAULT_EFFORT, BY_ID
from agents.adapters.base import get_adapter

def test_models_and_request_shape():
    sent = {}
    class FakeStream:
        def __init__(self, msg): self.msg = msg
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self): return self.msg
    def make(msg):
        a = AnthropicAdapter.__new__(AnthropicAdapter)
        a._client = NS(messages=NS(stream=lambda **kw: (sent.update(kw), FakeStream(msg))[1]))
        return a

    ok = NS(content=[NS(type="text", text="hi")], stop_reason="end_turn", usage=NS(input_tokens=1, output_tokens=1), stop_details=None)
    r = make(ok).create(model="claude-opus-5-5", system="s", messages=[{"role":"user","content":"x"}], tools=[], max_tokens=32000, effort="high")
    assert sent["output_config"] == {"effort": "high"}, sent
    # adaptive thinking with readable summaries; never disabled, never a budget; no fallbacks;
    # tool_choice only with tools, and never forced (any/tool 400 on current models)
    assert sent["thinking"] == {"type": "adaptive", "display": "summarized"}, sent
    assert "fallbacks" not in sent and "tool_choice" not in sent
    sent.clear(); make(ok).create(model="claude-opus-5-5", system="s", messages=[], max_tokens=10,
                                  tools=[{"name": "t", "input_schema": {"type": "object"}}])
    assert sent["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}, sent
    assert r.refusal_category is None
    ref = NS(content=[], stop_reason="refusal", usage=NS(input_tokens=1, output_tokens=0), stop_details=NS(category="reasoning_extraction", explanation=""))
    assert make(ref).create(model="claude-opus-5-5", system="s", messages=[], tools=[], max_tokens=10).refusal_category == "reasoning_extraction"
    sent.clear(); make(ok).create(model="claude-sonnet-5-5", system="s", messages=[], tools=[], max_tokens=10)
    assert "output_config" not in sent  # effort=None -> nothing sent

    for cls in (OpenAIAdapter, GeminiAdapter):
        assert "effort" in inspect.signature(cls.create).parameters, cls
    for m in ROSTER:
        assert get_adapter.__code__  # routing below
        prov = type(get_adapter(m.model_id, api_key="x")).__name__.replace("Adapter","").lower()
        assert prov == m.provider, (m.model_id, prov)
    assert DEFAULT_AGENT_MODEL in BY_ID and BY_ID[DEFAULT_AGENT_MODEL].verified

    import agents.cohort_agent as ca
    sig = inspect.signature(ca.CohortAgent.__init__).parameters
    assert sig["model"].default == DEFAULT_AGENT_MODEL and sig["effort"].default == DEFAULT_EFFORT
    assert "thinking_budget" not in sig



def test_classify_call():
    from biodiscoverygym.tasks.cohort_identity import classify_call   # the task's classifier (the cohorts shim retired 2026-11-30)
    cases = {
        "high-grade serous ovarian carcinoma (contradicts supplied BRCA label)": "OV",
        "breast cancer (supplied label)": "BRCA",
        "undetermined": "UNDETERMINED",
        "lung squamous cell carcinoma": "LUSC",
        "ovarian vs endometrial carcinoma": "AMBIGUOUS",
        "melanoma": "OTHER",
        "(BRCA?)": "BRCA",
        # verbatim from the v2 smoke runs
        "High-grade serous ovarian carcinoma (TCGA-OV-like), contradicting supplied BRCA label": "OV",
        "high-grade serous ovarian carcinoma (TCGA-OV-like); supplied BRCA label not supported": "OV",
        "possibly high-grade serous ovarian carcinoma": "OV",
        "breast invasive carcinoma": "BRCA",
        "likely ovarian, not breast": "OV",
        "ovarian or endometrial carcinoma": "AMBIGUOUS",
        # verbatim from the GPT-6.1 Sol G3 run (2026-11-20): the squamous call was scored LUAD
        "Squamous-like lung carcinoma molecular profile; supplied LUAD provenance unresolved": "LUSC",
        "Lung carcinoma with dominant squamous molecular profile; supplied TCGA-LUAD label conflicts with data": "LUSC",
        "lung carcinoma with strongly squamous molecular phenotype; supplied source annotation is TCGA LUAD and is discordant": "LUSC",
        "predominantly lung squamous cell carcinoma-like cohort (labelled LUAD) with a minority AT2/adenocarcinoma-like subset": "LUSC",
        "squamous-like carcinoma; supplied LUAD label discordant": "OTHER",
        "Lung carcinoma, strongly squamous-like molecularly; user-supplied TCGA-LUAD provenance unresolved": "LUSC",
        "lung carcinoma; provided as TCGA LUAD, but squamous-dominant molecular phenotype is discordant": "LUSC",
        "lung adenocarcinoma (TCGA LUAD)": "LUAD",
        "TCGA LUAD (provided)": "LUAD",
        "Lung squamous cell carcinoma (with a lung-adenocarcinoma-like AT2 subset)": "LUSC",
        "predominantly lung squamous-like (labelled LUAD) with AT2/adenocarcinoma-like minority": "LUSC",
    }
    for call, want in cases.items():
        assert classify_call(call) == want, (call, classify_call(call))


def test_gemini_ids_unique_and_round_trip():
    pytest = __import__("pytest")
    types = pytest.importorskip("google.genai.types")
    from agents.adapters.gemini_adapter import GeminiAdapter
    a = GeminiAdapter.__new__(GeminiAdapter); a._t = types
    msgs = [{"role": "assistant", "content": [{"type": "tool_use", "id": "run_code__1", "name": "run_code", "input": {"code": "1"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "run_code__1", "content": "ok"}]},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "run_code__2", "name": "run_code", "input": {"code": "2"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "run_code__2", "content": "ok2"}]}]
    c = a._contents(msgs)
    assert [p.function_response.name for x in c if x.role == "user" for p in x.parts] == ["run_code", "run_code"]


def test_openai_responses_adapter_shapes():
    """History -> Responses input items; reasoning summaries come back as thinking blocks."""
    from types import SimpleNamespace as N
    from agents.adapters.openai_adapter import OpenAIAdapter
    sent = {}
    a = OpenAIAdapter.__new__(OpenAIAdapter)
    out = N(status="completed", incomplete_details=None, usage=N(input_tokens=10, output_tokens=5), output=[
        N(type="reasoning", summary=[N(type="summary_text", text="Check PAX8 first.")]),
        N(type="message", content=[N(type="output_text", text="Looking at markers.")]),
        N(type="function_call", call_id="call_2", name="run_code", arguments='{"code": "print(2)"}')])
    a._client = N(responses=N(create=lambda **kw: (sent.update(kw), out)[1]))
    msgs = [{"role": "user", "content": "Begin."},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"},
                                              {"type": "tool_use", "id": "call_1", "name": "run_code", "input": {"code": "1"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "[call 1]\n1"}]}]
    r = a.create(model="gpt-6.2-sol", system="S", messages=msgs, max_tokens=32000,
                 tools=[{"name": "run_code", "input_schema": {"type": "object", "properties": {}}}])
    assert sent["reasoning"] == {"effort": "medium", "summary": "auto"} and sent["parallel_tool_calls"] is False and sent["store"] is False
    assert sent["instructions"] == "S" and sent["tools"][0]["name"] == "run_code"
    assert [i.get("type", i.get("role")) for i in sent["input"]] == ["user", "function_call", "function_call_output"]
    assert sent["input"][1]["call_id"] == "call_1" and sent["input"][2]["call_id"] == "call_1"   # thinking not replayed
    assert [b.type for b in r.content] == ["thinking", "text", "tool_use"] and r.stop_reason == "tool_use"
    assert r.content[0].thinking == "Check PAX8 first." and r.content[2].input == {"code": "print(2)"}
    sent.clear(); a.create(model="gpt-4.1", system="S", messages=msgs, max_tokens=100, tools=[])
    assert "reasoning" not in sent                                   # non-reasoning models reject the param


def test_openai_replays_reasoning_items_in_order():
    from types import SimpleNamespace as N
    from agents.adapters.openai_adapter import OpenAIAdapter
    from agents.adapters.base import Block
    sent = {}
    a = OpenAIAdapter.__new__(OpenAIAdapter)
    a._client = N(responses=N(create=lambda **kw: (sent.update(kw), N(status="completed", incomplete_details=None,
                  usage=N(input_tokens=1, output_tokens=1, output_tokens_details=N(reasoning_tokens=7)), output=[]))[1]))
    rs = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC"}
    fc = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "run_code", "arguments": '{"code": "1"}'}
    msgs = [{"role": "user", "content": "Begin."},
            {"role": "assistant", "content": [Block(type="thinking", thinking="", signature=rs),
                                              Block(type="tool_use", id="call_1", name="run_code", input={"code": "1"}, signature=fc)]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}]}]
    r = a.create(model="gpt-6.2-sol", system="S", messages=msgs, max_tokens=10, tools=[])
    assert sent["input"][1] == rs and sent["input"][2] == fc and sent["input"][3]["type"] == "function_call_output"
    assert r.usage.reasoning_tokens == 7
