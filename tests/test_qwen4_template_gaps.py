"""Qwen4 template gaps closed 2026-12-09: tool calls/results in the prompt, tool_calls in the reply,
real token counts, finish_reason=length on a cut-off reply. The golden below was produced by rendering the
model's OWN embedded chat template (GGUF tokenizer.chat_template) with jinja2 for the same conversation."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nakshatra_serve as ns  # noqa: E402
from test_nakshatra_serve import _post, _post_sse, _running_chat  # noqa: E402

TOOLS = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
          "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}]

HISTORY = [
    {"role": "user", "content": "read a.txt and list"},
    {"role": "assistant", "content": None, "reasoning_content": "need two calls",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\", \"limit\": 5}"}},
                    {"id": "c2", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "a.txt b.txt"},
    {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "hello"}]},
    {"role": "assistant", "content": "Done."},
    {"role": "user", "content": "thanks"},
]

# jinja2 render of the GGUF template: messages=HISTORY (arguments as dicts), tools=TOOLS,
# add_generation_prompt=True, enable_thinking=False.
GOLDEN_TOOLS_NO_THINK = '<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{"type": "function", "function": {"name": "read_file", "description": "Read a file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}}\n{"type": "function", "function": {"name": "ls", "parameters": {"type": "object", "properties": {}}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nread a.txt and list<|im_end|>\n<|im_start|>assistant\n<think>need two calls</think><tool_call>\n<function=read_file>\n<parameter=path>\na.txt\n</parameter>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=ls>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nhello\n<|im_end|>\n<|im_start|>tool\na.txt b.txt\n<|im_end|>\n<|im_start|>assistant\n<think></think>Done.<|im_end|>\n<|im_start|>user\nthanks<|im_end|>\n<|im_start|>assistant\n<think></think>'


def _q4_entry(think=False):
    return ns.ModelEntry(name="qwen4-35b-a3b-q4", tokenizer_gguf="t", chain_yaml="c",
                         details={"family": "qwen4exp"}, think=think)


def test_render_matches_the_model_template_with_tools_and_history():
    assert ns._render_qwen4(HISTORY, think=False, tools=TOOLS) == GOLDEN_TOOLS_NO_THINK
    # tool results were reordered to the calls' order (c1 before c2), as the template does
    out = GOLDEN_TOOLS_NO_THINK
    assert out.index("tool\nhello") < out.index("tool\na.txt b.txt")


def test_think_false_says_effort_off():
    out = ns._render_qwen4([{"role": "user", "content": "hi"}], think=False)
    assert out.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>")
    assert out.endswith("<|im_start|>assistant\n<think></think>")


def test_unresolved_tool_ids_keep_input_order():
    msgs = [HISTORY[0], HISTORY[1], dict(HISTORY[2], tool_call_id="zz"), HISTORY[3]]
    out = ns._render_qwen4(msgs, think=False, tools=TOOLS)
    assert out.index("a.txt b.txt") < out.index("tool\nhello")


def test_media_parts_and_unknown_roles_are_refused():
    with pytest.raises(ns.ChatTemplateError):
        ns._render_qwen4([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}])
    with pytest.raises(ns.ChatTemplateError):
        ns._render_qwen4([{"role": "function", "content": "x"}])


def test_parse_tool_calls_uses_schema_types_and_offered_names_only():
    text = ("Let me look.<tool_call>\n<function=read_file>\n<parameter=path>\n42\n</parameter>\n"
            "<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>"
            "<tool_call>\n<function=rm_rf>\n<parameter=path>\n/\n</parameter>\n</function>\n</tool_call>")
    content, calls = ns._parse_qwen4_tool_calls(text, TOOLS)
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "42", "limit": 5}
    assert content.startswith("Let me look.") and "rm_rf" in content  # an un-offered call is not executed
    assert ns._parse_qwen4_tool_calls("plain answer", TOOLS) == ("plain answer", [])


def test_v1_returns_tool_calls_with_finish_reason(tmp_path):
    reply = "<tool_call>\n<function=ls>\n</function>\n</tool_call>"
    with _running_chat({"qwen4-35b-a3b-q4": _q4_entry()}, ns.StubChatBackend(reply)) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "qwen4-35b-a3b-q4", "tools": TOOLS,
            "messages": [{"role": "user", "content": "list"}]})
        assert status == 200
        choice = body["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["message"]["content"] is None
        assert choice["message"]["tool_calls"][0]["function"] == {"name": "ls", "arguments": "{}"}

        chunks = _post_sse(port, "/v1/chat/completions", {
            "model": "qwen4-35b-a3b-q4", "tools": TOOLS, "stream": True,
            "messages": [{"role": "user", "content": "list"}]})
    deltas = [c["choices"][0]["delta"] for c in chunks]
    calls = [d["tool_calls"] for d in deltas if "tool_calls" in d]
    assert calls and calls[0][0]["function"]["name"] == "ls" and calls[0][0]["index"] == 0
    assert not any("<tool_call>" in (d.get("content") or "") for d in deltas)
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_v1_bad_conversation_is_400_not_sent_to_the_chain(tmp_path):
    with _running_chat({"qwen4-35b-a3b-q4": _q4_entry()}, ns.StubChatBackend("x")) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "qwen4-35b-a3b-q4",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
    assert status == 400


def test_client_stats_and_finish_reason():
    out = ("[chain] 37 prompt tokens\n[chain] step 1: id=5 'a'\n[chain] step 2: EOS 248046 — stopping\n"
           "[chain] generated 1 tokens in 0.10s  (10.00 tok/s)\n[chain] gen:  'a'\n")
    assert ns._parse_client_stats(out) == (37, 1, True)
    assert ns._finish_reason(1, 8, True) == "stop"
    assert ns._finish_reason(8, 8, False) == "length"
    assert ns._finish_reason(3, 8, False) == "stop"
    assert ns._parse_client_stats("[chain] gen:  'a'\n") == (0, 0, False)


def test_chain_backend_reports_counts_and_length(tmp_path, monkeypatch):
    fake = tmp_path / "fake_client.py"
    fake.write_text(
        "print('[chain] 12 prompt tokens')\n"
        "for i in range(4): print(f\"[chain] step {i+1}: id={i} 'w'\")\n"
        "print('[chain] generated 4 tokens in 0.40s  (10.00 tok/s)')\n"
        "print(\"[chain] gen:  'wwww'\")\n")
    backend = ns.ChainChatBackend.__new__(ns.ChainChatBackend)
    backend._timeout = 30
    backend._paid_admission = False
    monkeypatch.setattr(backend, "_cmd", lambda *a, **k: [sys.executable, str(fake)], raising=False)
    monkeypatch.setattr(backend, "_client_env", lambda: None, raising=False)

    class _Hook:
        fail_closed = False
        wants_receipt = False

        def gate(self, est):
            return True, ""
    monkeypatch.setattr(backend, "_ledger_hook", lambda: _Hook(), raising=False)
    result = backend.generate(_q4_entry(), "p", 4, {})
    assert (result.prompt_eval_count, result.eval_count, result.done_reason) == (12, 4, "length")
    result = backend.generate(_q4_entry(), "p", 64, {})
    assert result.done_reason == "stop"
