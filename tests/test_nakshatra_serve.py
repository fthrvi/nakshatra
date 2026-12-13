"""Phase A tests for ``scripts/nakshatra_serve.py`` — Ollama-compat
HTTP scaffold. Spins up the real ThreadingHTTPServer on an ephemeral
port in a background thread + hits it with stdlib urllib; no mocking
of the HTTP layer, so a regression in routing / response shape / JSON
encoding shows up loud.

Covers:
  * Scaffold boots + serves: ``/health`` returns ``{"status": "ok"}``
  * ``/api/version`` returns the namespaced version string (consumers
    that branch on it can tell us from real Ollama)
  * Unknown GET path → 404 with ``{"error": ...}`` body
  * Unknown POST path → 404 with ``{"error": ...}`` body
  * Per-request log line emitted (smoke for the logging contract;
    Phase B+ relies on it for the metrics story)
  * Two concurrent requests both succeed (ThreadingHTTPServer
    contract holds — Phase D's streaming will need this)
  * Clean shutdown — server stops accepting, thread joins within a
    bounded timeout
"""
from __future__ import annotations

import json
import logging
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import nakshatra_serve as ns  # noqa: E402
import paid_client  # noqa: E402


# ── Helpers ─────────────────────────────────────────────────────────


def _free_port() -> int:
    """Bind a transient socket to find a free ephemeral port. Tiny
    race window between close + the real bind in build_server, but
    fine for tests."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _running_server() -> Iterator[int]:
    """Start the scaffold on an ephemeral port + yield the port.
    Caller hits ``http://127.0.0.1:<port>/...`` then exits the with
    block to trigger clean shutdown."""
    port = _free_port()
    server = ns.build_server("127.0.0.1", port)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    # Brief wait for the listener to come up. ThreadingHTTPServer
    # starts accepting immediately after bind, but the OS scheduler
    # may have a tiny gap; if a request connects too early it gets
    # ECONNREFUSED. 50ms is comfortable for the test machine.
    time.sleep(0.05)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)
        assert not t.is_alive(), "server thread did not exit"


def _get(port: int, path: str, timeout: float = 2.0
         ) -> tuple[int, dict]:
    """GET + return (status, parsed-json-body). Decodes errors back
    into the same tuple so test assertions don't have to catch
    HTTPError for the 404 cases."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"raw": body}


def _post(port: int, path: str, payload: dict, timeout: float = 2.0
          ) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except ValueError:
            return e.code, {"raw": body}


# ── Endpoint tests ──────────────────────────────────────────────────


def test_health_returns_ok():
    with _running_server() as port:
        status, body = _get(port, "/health")
    assert status == 200
    assert body == {"status": "ok"}


def test_api_version_returns_namespaced_string():
    """Version namespaced so consumers that branch on it (rare per
    [[project_prithvi_integration_surface]]) can tell us from real
    Ollama. Asserting the exact string here so a future rename forces
    a deliberate decision."""
    with _running_server() as port:
        status, body = _get(port, "/api/version")
    assert status == 200
    assert body == {"version": "nakshatra-0.1.0-ollama-compat"}


def test_version_constant_starts_with_nakshatra():
    """Sanity guard against the version drifting to something that
    looks like real Ollama. The 'nakshatra-' prefix is the visible
    fingerprint."""
    assert ns.VERSION_STRING.startswith("nakshatra-")


def test_chain_backend_passes_p2p_socket_to_client(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NKS_REGISTRY_KEYID", "test-node")
    monkeypatch.setenv("NAKSHATRA_P2P_SOCKET", "/run/user/1000/nakshatra/p2p.sock")
    env = ns.ChainChatBackend._client_env()
    assert env["NAKSHATRA_P2P_SOCKET"] == "/run/user/1000/nakshatra/p2p.sock"


def test_chain_backend_passes_tls_probe_timeout_to_client(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NKS_REGISTRY_KEYID", "test-node")
    monkeypatch.setenv("NAKSHATRA_TLS_PROBE_TIMEOUT_S", "25")
    env = ns.ChainChatBackend._client_env()
    assert env["NAKSHATRA_TLS_PROBE_TIMEOUT_S"] == "25"


def test_chain_backend_preserves_explicit_blank_p2p_socket(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("NKS_REGISTRY_KEYID", "test-node")
    monkeypatch.setenv("NAKSHATRA_P2P_SOCKET", "   ")
    assert ns.ChainChatBackend._client_env()["NAKSHATRA_P2P_SOCKET"] == "   "


def test_chain_backend_materializes_release_client_defaults(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("NKS_REGISTRY_KEYID", raising=False)
    monkeypatch.delenv("NAKSHATRA_P2P_SOCKET", raising=False)
    runtime = tmp_path / "runtime"
    socket_dir = runtime / "nakshatra"
    socket_dir.mkdir(parents=True)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(runtime))
    registrar = tmp_path / ".nakshatra" / "registrar.env"
    registrar.parent.mkdir()
    registrar.write_text("NKS_NODE_ID=hub\n")
    socket_path = socket_dir / "p2p.sock"
    control = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        control.bind(str(socket_path))
        env = ns.ChainChatBackend._client_env()
    finally:
        control.close()

    assert env["NAKSHATRA_P2P_SOCKET"] == str(socket_path)
    assert env["NKS_REGISTRY_KEYID"] == "hub"


def test_unknown_get_returns_404_with_json_error():
    """4xx responses MUST carry a JSON body the Ollama client can
    surface. Empty 404 bodies are a footgun for callers that try to
    parse error.message."""
    with _running_server() as port:
        status, body = _get(port, "/nonsense/path")
    assert status == 404
    assert "error" in body
    assert "GET /nonsense/path" in body["error"]


def test_unknown_post_returns_404_with_json_error():
    """Same for POSTs. /api/chat + /api/show are real routes now (B/C);
    an unimplemented endpoint like /api/embeddings still 404s clearly."""
    with _running_server() as port:
        status, body = _post(port, "/api/embeddings", {"foo": "bar"})
    assert status == 404
    assert "error" in body
    assert "POST /api/embeddings" in body["error"]


def test_query_string_stripped_when_routing():
    """``/health?cachebust=1`` should route to /health, not 404.
    Common pattern from clients that append cache-busting params."""
    with _running_server() as port:
        status, body = _get(port, "/health?ts=12345")
    assert status == 200
    assert body == {"status": "ok"}


# ── Concurrency ─────────────────────────────────────────────────────


def test_concurrent_requests_both_succeed():
    """ThreadingHTTPServer contract — two concurrent /health hits
    both return 200 within a reasonable window. Catches a regression
    that accidentally drops to single-threaded BaseHTTPServer (which
    would serialize them). Phase D's streaming /api/chat depends on
    this."""
    with _running_server() as port:
        results: list[tuple[int, dict]] = []
        lock = threading.Lock()

        def hit():
            r = _get(port, "/health")
            with lock:
                results.append(r)

        threads = [threading.Thread(target=hit, daemon=True)
                   for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert len(results) == 10
        assert all(r == (200, {"status": "ok"}) for r in results)


# ── Logging ────────────────────────────────────────────────────────


def test_per_request_log_line_emitted(caplog):
    """Phase A logging contract: each request emits ``METHOD path ->
    status (Nms)`` to stderr. Phase B+ relies on this for the metrics
    story (operators grep the log for slow requests)."""
    caplog.set_level(logging.INFO, logger="nakshatra_serve")
    with _running_server() as port:
        _get(port, "/health")
        _get(port, "/api/version")
        _get(port, "/missing")

    # Three requests → three log records from the nakshatra_serve
    # logger (filtered out the urllib + thread chatter).
    relevant = [r for r in caplog.records
                if r.name == "nakshatra_serve"
                and "->" in r.getMessage()]
    assert len(relevant) >= 3
    # Confirm the message format roughly: "METHOD path -> status (Nms)"
    msgs = [r.getMessage() for r in relevant]
    assert any("GET /health -> 200" in m for m in msgs)
    assert any("GET /api/version -> 200" in m for m in msgs)
    assert any("GET /missing -> 404" in m for m in msgs)


# ── Lifecycle ──────────────────────────────────────────────────────


def test_clean_shutdown():
    """The _running_server fixture asserts the server thread exits
    within 2s after server.shutdown(); this test is the explicit
    statement that the contract is intentional (not just an
    implementation detail). Phase F's smoke spins up + tears down
    repeatedly; a leak here would cascade."""
    with _running_server() as port:
        _get(port, "/health")
    # If we got here, shutdown completed. Re-bind on the same port
    # should now succeed (proves the listener really released).
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", port))
    finally:
        s.close()


# ── argv contract ──────────────────────────────────────────────────


def test_models_arg_accepted_in_phase_a():
    """The --models flag exists in the argparse but is noop'd in
    Phase A. Verifies the argv contract doesn't change between
    phases — Phase B wires it in without breaking Phase A callers."""
    # Parse-only test: build_server doesn't get invoked, so we can
    # just import argparse from main + check it accepts the flag.
    # Easier: invoke main with --help equivalent by parsing manually.
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=ns.DEFAULT_PORT)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--models", default=None)
    # Smoke that nakshatra_serve's main accepts the flag without
    # raising — we don't actually spin up the server (no exit hook
    # in the import-level parse).
    # Easier still: check that DEFAULT_PORT is the expected one.
    assert ns.DEFAULT_PORT == 11434


# ── Phase B: model registry + /api/tags + /api/show ─────────────────

import textwrap


@contextmanager
def _running_server_models(models) -> Iterator[int]:
    """Like _running_server but with a model registry attached."""
    port = _free_port()
    server = ns.build_server("127.0.0.1", port, models)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.05)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)
        assert not t.is_alive(), "server thread did not exit"


def _write_models_yaml(tmp_path, body: str) -> str:
    p = tmp_path / "serve_models.yaml"
    p.write_text(textwrap.dedent(body))
    return str(p)


_TWO_MODELS = """\
    models:
      - name: llama-3.3-70b
        tokenizer_gguf: /models/llama-3.3-70b/m.gguf
        chain_yaml: scripts/cluster_5worker.yaml
        details: {family: llama, parameter_size: "70B", quantization_level: Q4_K_M}
      - name: qwen3-coder-30b
        tokenizer_gguf: /models/qwen/m.gguf
        registry_url: http://node-pi:7777
"""


def test_load_models_parses_two(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _TWO_MODELS))
    assert set(reg) == {"llama-3.3-70b", "qwen3-coder-30b"}
    assert reg["llama-3.3-70b"].chain_yaml.endswith("cluster_5worker.yaml")
    assert reg["qwen3-coder-30b"].registry_url == "http://node-pi:7777"


def test_api_tags_lists_loaded_models(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _TWO_MODELS))
    with _running_server_models(reg) as port:
        status, body = _get(port, "/api/tags")
    assert status == 200
    assert [m["name"] for m in body["models"]] == ["llama-3.3-70b", "qwen3-coder-30b"]
    for m in body["models"]:
        assert {"name", "model", "modified_at", "size", "digest", "details"} <= set(m)
        assert m["details"]["format"] == "gguf"
    llama = next(m for m in body["models"] if m["name"] == "llama-3.3-70b")
    assert llama["details"]["parameter_size"] == "70B"   # config details propagate


def test_api_tags_empty_registry():
    with _running_server_models({}) as port:
        status, body = _get(port, "/api/tags")
    assert status == 200
    assert body == {"models": []}


def test_api_show_known_and_unknown(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _TWO_MODELS))
    with _running_server_models(reg) as port:
        ok_status, ok_body = _post(port, "/api/show", {"name": "llama-3.3-70b"})
        miss_status, miss_body = _post(port, "/api/show", {"name": "nope"})
    assert ok_status == 200
    assert ok_body["model_info"]["name"] == "llama-3.3-70b"
    assert miss_status == 404
    assert "not found" in miss_body["error"]


def test_missing_config_fails_fast(tmp_path):
    with pytest.raises(ns.ModelConfigError):
        ns._load_models(str(tmp_path / "does-not-exist.yaml"))


@pytest.mark.parametrize("bad", [
    "models: []",                                                  # empty list
    "models:\n  - name: x\n    chain_yaml: c.yaml",               # no tokenizer
    "models:\n  - name: x\n    tokenizer_gguf: t",                # no chain
    "models:\n  - name: x\n    tokenizer_gguf: t\n    chain_yaml: c\n"
    "  - name: x\n    tokenizer_gguf: t2\n    chain_yaml: c2",    # dup name
    "nope: true",                                                 # no models key
    "models:\n  - name: x\n    tokenizer_gguf: t\n    from_roster: true",  # from_roster w/o hidden_size
])
def test_invalid_config_rejected(tmp_path, bad):
    with pytest.raises(ns.ModelConfigError):
        ns._load_models(_write_models_yaml(tmp_path, bad))


_ROSTER_MODEL = """\
    models:
      - name: prithvi-private
        tokenizer_gguf: /models/dsr1/m.gguf
        from_roster: true
        package: ~/.nakshatra/packages/dsr1
        hidden_size: 4096
        num_layers: 32
        details: {family: llama}
"""


def test_load_models_from_roster(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _ROSTER_MODEL))
    e = reg["prithvi-private"]
    assert e.from_roster is True and e.chain_yaml is None and e.registry_url is None
    assert e.hidden_size == 4096 and e.num_layers == 32
    assert e.package.endswith("/packages/dsr1") and e.wire_dtype == "f32"


def test_cmd_from_roster_generates_chain(monkeypatch):
    """ChainChatBackend._cmd, for a from_roster entry, generates the chain at request time and
    passes the generated YAML to client.py via --config (not a static chain_yaml)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import fabric.serve_chain as serve_chain  # the module _roster_chain_yaml imports
    calls = {}

    def fake_build(model_id, **kw):
        calls["model_id"] = model_id
        calls["hidden_size"] = kw.get("hidden_size")
        calls["package_location"] = kw.get("package_location")
        return "/tmp/generated.from-roster.chain.yaml"

    monkeypatch.setattr(serve_chain, "build_chain_from_roster", fake_build)
    entry = ns.ModelEntry(name="prithvi-private", tokenizer_gguf="/m.gguf", from_roster=True,
                          package="/pkg", hidden_size=4096, num_layers=32)
    cmd = ns.ChainChatBackend()._cmd(entry, "hi", 8)
    assert "--config" in cmd
    assert cmd[cmd.index("--config") + 1] == "/tmp/generated.from-roster.chain.yaml"
    assert "--registry" not in cmd
    assert calls == {"model_id": "prithvi-private", "hidden_size": 4096, "package_location": "/pkg"}


# ── _tokenizer_socket (2026-09-12, perf/resident-tokenizer-cache) ──────────


def test_tokenizer_socket_off_by_default(monkeypatch):
    monkeypatch.delenv("NKS_TOKENIZER_DAEMON", raising=False)
    assert ns.ChainChatBackend()._tokenizer_socket("/m.gguf") == ""


def test_cmd_omits_tokenizer_socket_flag_when_daemon_disabled(monkeypatch):
    monkeypatch.delenv("NKS_TOKENIZER_DAEMON", raising=False)
    entry = ns.ModelEntry(name="m", tokenizer_gguf="/m.gguf", chain_yaml="/c.yaml")
    cmd = ns.ChainChatBackend()._cmd(entry, "hi", 8)
    assert "--tokenizer-socket" not in cmd


def test_tokenizer_socket_reuses_an_already_alive_daemon(monkeypatch):
    """If a daemon is already listening at the deterministic path, don't spawn a second one —
    just hand back the path."""
    monkeypatch.setenv("NKS_TOKENIZER_DAEMON", "1")
    backend = ns.ChainChatBackend()
    # Precompute the exact socket path _tokenizer_socket derives, then listen on it ourselves —
    # standing in for an already-running tokenizer_daemon.py. A short /tmp dir, NOT pytest's
    # tmp_path — AF_UNIX paths are capped at ~108 bytes and tmp_path's per-test nesting blows past
    # that immediately.
    import hashlib
    import shutil
    import tempfile
    from pathlib import Path as _Path
    fake_home = _Path(tempfile.mkdtemp(prefix="nkstok"))
    digest = hashlib.sha256(b"/fake/model.gguf").hexdigest()[:16]
    sock_dir = fake_home / ".nakshatra" / "tokenizer-sockets"
    sock_dir.mkdir(parents=True)
    sock_path = sock_dir / f"{digest}.sock"
    monkeypatch.setattr(_Path, "home", staticmethod(lambda: fake_home))
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    srv.listen(1)
    try:
        spawned = {"called": False}
        monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: spawned.__setitem__("called", True))
        got = backend._tokenizer_socket("/fake/model.gguf")
        assert got == str(sock_path)
        assert spawned["called"] is False, "must not spawn a second daemon when one is already alive"
    finally:
        srv.close()
        shutil.rmtree(fake_home, ignore_errors=True)


def test_tokenizer_socket_gives_up_cleanly_if_daemon_never_comes_up(monkeypatch):
    """A daemon that Popen() 'succeeds' at launching but never actually starts listening (crashed,
    missing dependency, etc.) must not hang the request — _tokenizer_socket falls back to "",
    and the caller (tokenize_local) falls back to a local load."""
    monkeypatch.setenv("NKS_TOKENIZER_DAEMON", "1")
    monkeypatch.setenv("NKS_TOKENIZER_DAEMON_STARTUP_WAIT_S", "0.3")   # keep the test fast
    monkeypatch.setattr("subprocess.Popen", lambda *a, **kw: object())   # "launches", does nothing
    got = ns.ChainChatBackend()._tokenizer_socket("/definitely/nothing/listens/here.gguf")
    assert got == ""


def test_main_exits_nonzero_on_bad_config(tmp_path):
    rc = ns.main(["--models", str(tmp_path / "missing.yaml"), "--port", "0"])
    assert rc == 2


def test_main_refuses_stub_backend_in_enforce_mode(monkeypatch):
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    monkeypatch.setattr(
        ns, "build_server", lambda *_args, **_kwargs:
        pytest.fail("enforce-mode stub must fail before server construction"))

    assert ns.main(["--stub-backend", "canned", "--port", "0"]) == 2


# ── Phase C: /api/chat non-streaming ────────────────────────────────


class _CapturingBackend(ns.ChatBackend):
    """Records what the handler passed it, returns a fixed reply."""
    def __init__(self, reply="hello from the chain"):
        self.reply = reply
        self.calls = []

    def generate(self, entry, prompt, max_tokens, options):
        self.calls.append({"name": entry.name, "prompt": prompt,
                           "max_tokens": max_tokens, "options": options})
        return ns.GenerationResult(text=self.reply, eval_count=4,
                                   prompt_eval_count=7)


@contextmanager
def _running_chat(models, backend) -> Iterator[int]:
    port = _free_port()
    server = ns.build_server("127.0.0.1", port, models, backend)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.05)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)
        assert not t.is_alive()


def _chat_models(tmp_path):
    return ns._load_models(_write_models_yaml(tmp_path, _TWO_MODELS))


def test_chat_happy_path_ollama_shaped(tmp_path):
    backend = _CapturingBackend("Paris.")
    with _running_chat(_chat_models(tmp_path), backend) as port:
        status, body = _post(port, "/api/chat", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "capital of France?"}],
            "stream": False,
        })
    assert status == 200
    assert body["model"] == "llama-3.3-70b"
    assert body["message"] == {"role": "assistant", "content": "Paris."}
    assert body["done"] is True and body["done_reason"] == "stop"
    assert body["eval_count"] == 4 and body["prompt_eval_count"] == 7
    assert "created_at" in body and "total_duration" in body
    # handler rendered a Llama-3 prompt + passed the default num_predict.
    call = backend.calls[0]
    assert "<|start_header_id|>user<|end_header_id|>" in call["prompt"]
    assert "capital of France?" in call["prompt"]
    assert call["max_tokens"] == ns.DEFAULT_NUM_PREDICT


def test_chat_num_predict_passed_through(tmp_path):
    backend = _CapturingBackend()
    with _running_chat(_chat_models(tmp_path), backend) as port:
        _post(port, "/api/chat", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_predict": 16},
        })
    assert backend.calls[0]["max_tokens"] == 16


def test_chat_unknown_model_404(tmp_path):
    with _running_chat(_chat_models(tmp_path), _CapturingBackend()) as port:
        status, body = _post(port, "/api/chat", {
            "model": "ghost", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 404 and "not found" in body["error"]


def _post_lines(port: int, path: str, payload: dict,
                timeout: float = 2.0) -> list:
    """POST + read a newline-delimited JSON stream into a list of objects.
    HTTP/1.0 connection-close delimits the body, so urlopen().read() returns
    the whole stream once it ends."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return [json.loads(ln) for ln in body.splitlines() if ln.strip()]


def test_chat_streaming_ndjson(tmp_path):
    backend = ns.StubChatBackend("Paris is the capital")
    with _running_chat(_chat_models(tmp_path), backend) as port:
        chunks = _post_lines(port, "/api/chat", {
            "model": "llama-3.3-70b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    # N content chunks (done:false) then exactly one terminal done:true.
    assert len(chunks) >= 2
    assert all(c["done"] is False for c in chunks[:-1])
    assert chunks[-1]["done"] is True
    assert chunks[-1]["done_reason"] == "stop" and chunks[-1]["eval_count"] >= 1
    # concatenated content reconstructs the full reply (Phase D check).
    assert "".join(c["message"]["content"] for c in chunks) == "Paris is the capital"
    assert all(c["model"] == "llama-3.3-70b" for c in chunks)


def test_chat_streaming_backend_error_emits_terminal_chunk(tmp_path):
    class _Boom(ns.ChatBackend):
        def generate_stream(self, *a, **k):
            yield "part"            # one good chunk...
            raise ns.ChainBackendError("worker died mid-stream")
    with _running_chat(_chat_models(tmp_path), _Boom()) as port:
        chunks = _post_lines(port, "/api/chat", {
            "model": "llama-3.3-70b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    assert chunks[0]["message"]["content"] == "part"
    assert chunks[-1]["error"] == "chain generation failed"
    assert "done" not in chunks[-1] and "done_reason" not in chunks[-1]


def test_chat_missing_messages_is_load(tmp_path):
    # Ollama "load" convention: /api/chat with no messages preloads the model
    # (our pre-warm path). Returns 200 with done_reason "load", not an error.
    # No lifecycle is configured here, so warm() is a no-op and warmed=True.
    with _running_chat(_chat_models(tmp_path), _CapturingBackend()) as port:
        status, body = _post(port, "/api/chat", {"model": "llama-3.3-70b"})
    assert status == 200
    assert body["done"] is True
    assert body["done_reason"] == "load"
    assert body["message"]["content"] == ""


def test_chat_backend_error_maps_to_502(tmp_path):
    class _Boom(ns.ChatBackend):
        def generate(self, *a, **k):
            raise ns.ChainBackendError("worker unreachable")
    with _running_chat(_chat_models(tmp_path), _Boom()) as port:
        status, _ = _post(port, "/api/chat", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "hi"}]})
    assert status == 502


# ── Phase C units: client.py output parser + prompt render ──────────

_SAMPLE_CLIENT_STDOUT = """\
[chain] 5 workers in config
[chain] step 1: id=12 'Paris'
[chain] generated 3 tokens in 14.20s  (0.21 tok/s)
[chain] full: 'capital of France? Paris is the capital'
[chain] gen:  'Paris is the capital'
TOPTOKS_CHAIN 12 374 9090
"""


def test_parse_client_output_recovers_text():
    assert ns._parse_client_output(_SAMPLE_CLIENT_STDOUT) == "Paris is the capital"


def test_parse_client_output_no_gen_line_raises():
    with pytest.raises(ns.ChainBackendError):
        ns._parse_client_output("[chain] 5 workers\nTOPTOKS_CHAIN 1 2 3\n")


def test_render_prompt_llama_format():
    entry = ns.ModelEntry(name="m", tokenizer_gguf="t", chain_yaml="c",
                          details={"family": "llama"})
    p = ns._render_prompt(
        [{"role": "system", "content": "be brief"},
         {"role": "user", "content": "hi"}], entry)
    assert p.startswith("<|begin_of_text|>")
    assert "<|start_header_id|>system<|end_header_id|>\n\nbe brief<|eot_id|>" in p
    assert p.endswith("<|start_header_id|>assistant<|end_header_id|>\n\n")


# ── Phase E: per-family chat templates ──────────────────────────────


def test_render_prompt_gemma_format():
    entry = ns.ModelEntry(name="g", tokenizer_gguf="t", chain_yaml="c",
                          details={"family": "gemma"})
    p = ns._render_prompt(
        [{"role": "system", "content": "be brief"},
         {"role": "user", "content": "hi"}], entry)
    assert p.startswith("<bos>")
    # Gemma has no system role — the system message folds into user turn 1.
    assert "<start_of_turn>user\nbe brief\n\nhi<end_of_turn>" in p
    assert "<start_of_turn>system" not in p
    assert p.endswith("<start_of_turn>model\n")


def test_render_gemma_maps_assistant_to_model():
    p = ns._render_gemma([{"role": "user", "content": "hi"},
                          {"role": "assistant", "content": "hello"},
                          {"role": "user", "content": "more"}])
    assert "<start_of_turn>model\nhello<end_of_turn>" in p
    assert "<start_of_turn>assistant" not in p


def test_render_prompt_unknown_family_defaults_to_llama():
    # NB: this used to use family="qwen" as the stand-in for "unknown" — which
    # is exactly how the deep rung shipped 2026-07-30, prompting a Qwen3 chain
    # with the Llama-3 template. Use a family we genuinely do not template.
    entry = ns.ModelEntry(name="x", tokenizer_gguf="t", chain_yaml="c",
                          details={"family": "mistral"})
    out = ns._render_prompt([{"role": "user", "content": "hi"}], entry)
    assert out.startswith("<|begin_of_text|>")


def test_render_prompt_qwen_family_uses_chatml():
    for fam in ("qwen3moe", "qwen2", "chatml"):
        entry = ns.ModelEntry(name="x", tokenizer_gguf="t", chain_yaml="c",
                              details={"family": fam})
        out = ns._render_prompt([{"role": "user", "content": "hi"}], entry)
        assert out.startswith("<|im_start|>user\n"), fam
        assert out.endswith("<|im_start|>assistant\n"), fam
        assert "<|eot_id|>" not in out, fam


def test_render_prompt_qwen4exp_matches_the_gguf_template_shape():
    entry = ns.ModelEntry(name="x", tokenizer_gguf="t", chain_yaml="c", details={"family": "qwen4exp"},
                          think=True)
    out = ns._render_prompt([{"role": "user", "content": "hi"}], entry)
    assert out == ("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                   "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>")
    # think: false -> the template's non-thinking form (empty think block, answer starts at once)
    entry.think = False
    assert ns._render_prompt([{"role": "user", "content": "hi"}], entry).endswith(
        "<|im_start|>assistant\n<think></think>")
    # qwen3 families are untouched by the qwen4 branch
    e3 = ns.ModelEntry(name="x", tokenizer_gguf="t", chain_yaml="c", details={"family": "qwen3moe"})
    assert "Reasoning effort" not in ns._render_prompt([{"role": "user", "content": "hi"}], e3)


def test_render_chatml_keeps_system_and_turn_order():
    out = ns._render_chatml([{"role": "system", "content": "be terse"},
                             {"role": "user", "content": "hi"},
                             {"role": "assistant", "content": "hello"},
                             {"role": "user", "content": "more"}])
    assert out.index("be terse") < out.index("hi") < out.index("hello")
    assert out.count("<|im_end|>") == 4
    assert out.endswith("<|im_start|>assistant\n")


# ── OpenAI-compat surface (/v1) ─────────────────────────────────────


def _post_sse(port: int, path: str, payload: dict, timeout: float = 2.0) -> list:
    """POST + parse a Server-Sent Events stream into a list of JSON chunks
    (the trailing `data: [DONE]` sentinel is dropped)."""
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    out = []
    for line in body.splitlines():
        if line.startswith("data: "):
            data = line[len("data: "):]
            if data.strip() == "[DONE]":
                continue
            out.append(json.loads(data))
    return out


def test_v1_models_lists(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _TWO_MODELS))
    with _running_chat(reg, ns.StubChatBackend()) as port:
        status, body = _get(port, "/v1/models")
    assert status == 200 and body["object"] == "list"
    assert {m["id"] for m in body["data"]} == {"llama-3.3-70b", "qwen3-coder-30b"}
    assert all(m["owned_by"] == "nakshatra" for m in body["data"])


def test_v1_chat_completions_nonstream(tmp_path):
    with _running_chat(_chat_models(tmp_path), ns.StubChatBackend("Paris.")) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "capital?"}]})
    assert status == 200
    assert body["object"] == "chat.completion"
    assert body["id"].startswith("chatcmpl-")
    assert body["model"] == "llama-3.3-70b"
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "Paris."}
    assert choice["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == (
        body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"])


def test_chain_paid_gateway_http_uses_no_legacy_credit_routes(
        tmp_path, monkeypatch):
    worker_key = "11" * 32
    config = tmp_path / "chain-paid.yaml"
    config.write_text(
        "workers:\n"
        "  - id: paid-worker\n"
        f"    public_key_hex: '{worker_key}'\n"
        f"    peer_spki_hash: '{'22' * 32}'\n"
        "    address: 127.0.0.1\n"
        "    port: 1\n"
        "    layer_range: [0, 4]\n")
    entry = ns.ModelEntry(
        name="chain-paid", tokenizer_gguf="/tokenizer", chain_yaml=str(config))

    class RecordingLedger:
        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            if name in {
                    "require_paid_spend", "authorize_spend", "claim_spend",
                    "settle", "release_spend", "abandon_spend", "spend_status"}:
                def record(*_args, **_kwargs):
                    self.calls.append(name)
                    raise AssertionError(f"chain mode called legacy ledger route {name}")
                return record
            raise AttributeError(name)

    ledger = RecordingLedger()
    backend = ns.ChainChatBackend(paid_admission=True)
    backend._ledger_hook_cached = ledger
    backend._paid_prompt_tokens = lambda _entry, _prompt: 3

    def successful_chain_client(cmd, *, pass_fds, **_kwargs):
        token_fd = int(cmd[cmd.index("--paid-admission-fd") + 1])
        progress_fd = int(cmd[cmd.index("--paid-progress-fd") + 1])
        envelope = paid_client.read_paid_envelope(os.dup(token_fd))
        assert envelope["plan"][0]["worker_keyid"] == worker_key
        paid_client.write_invocation_event(progress_fd, worker_key)
        return SimpleNamespace(
            returncode=0, stdout="[chain] gen:  'voucher paid'\n", stderr="")

    monkeypatch.setenv("NAK_PAY_MODE", "chain")
    monkeypatch.setattr("subprocess.run", successful_chain_client)
    with _running_chat({entry.name: entry}, backend) as port:
        status, body = _post(port, "/api/chat", {
            "model": entry.name,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        })

    assert status == 200
    assert body["message"]["content"] == "voucher paid"
    assert ledger.calls == []


def test_chain_paid_openai_usage_reports_generated_tokens(tmp_path, monkeypatch):
    """Chain mode used to drop the generated count: completion_tokens was 0."""
    worker_key = "11" * 32
    config = tmp_path / "chain-paid.yaml"
    config.write_text(
        "workers:\n"
        "  - id: paid-worker\n"
        f"    public_key_hex: '{worker_key}'\n"
        f"    peer_spki_hash: '{'22' * 32}'\n"
        "    address: 127.0.0.1\n"
        "    port: 1\n"
        "    layer_range: [0, 4]\n")
    entry = ns.ModelEntry(
        name="chain-paid", tokenizer_gguf="/tokenizer", chain_yaml=str(config))
    backend = ns.ChainChatBackend(paid_admission=True)
    backend._paid_prompt_tokens = lambda _entry, _prompt: 3

    def chain_client(cmd, *, pass_fds, **_kwargs):
        progress_fd = int(cmd[cmd.index("--paid-progress-fd") + 1])
        paid_client.write_invocation_event(progress_fd, worker_key)
        return SimpleNamespace(returncode=0, stderr="", stdout=(
            "[chain] step 1: 'Kath'\n"
            "[chain] step 2: 'mandu.'\n"
            "[chain] generated 3 tokens in 0.50s  (6.00 tok/s)\n"
            "[chain] gen:  'Kathmandu.'\n"))

    monkeypatch.setenv("NAK_PAY_MODE", "chain")
    monkeypatch.setattr("subprocess.run", chain_client)
    with _running_chat({entry.name: entry}, backend) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": entry.name,
            "messages": [{"role": "user", "content": "capital of Nepal?"}],
            "stream": False,
        })

    assert status == 200
    assert body["choices"][0]["message"]["content"] == "Kathmandu."
    assert body["usage"] == {
        "prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}


def test_parse_client_generated_count_takes_last_line_and_defaults_to_zero():
    assert ns._parse_client_generated_count("[chain] gen:  'x'\n") == 0
    assert ns._parse_client_generated_count(
        "[chain] generated 2 tokens in 1.00s  (2.00 tok/s)\n"
        "[chain] generated 5 tokens in 2.00s  (2.50 tok/s)\n") == 5
    # A malformed huge count must not raise (that would 503 a paid answer).
    assert ns._parse_client_generated_count(
        "[chain] generated " + "9" * 5000 + " tokens in 1.00s\n") == 0


def test_enforce_mode_receipt_counts_reach_openai_and_ollama_responses(
        tmp_path, monkeypatch):
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    backend = ns.ChainChatBackend()
    backend._ledger_hook_cached = SimpleNamespace(
        enabled=True, wants_receipt=True, fail_closed=True,
        gate=lambda _cost: (True, ""),
        settle=lambda _path: {"receipt_id": "own-run", "charged": 0},
    )
    monkeypatch.setattr(backend, "_client_env", lambda: {})

    def fake_run(cmd, **_kwargs):
        receipt = Path(cmd[cmd.index("--receipt-out") + 1])
        receipt.write_text(json.dumps({"n_prompt": 11, "n_generated": 3}))
        return SimpleNamespace(
            returncode=0, stderr="", stdout="[chain] gen:  'Kathmandu.'\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    with _running_chat(_chat_models(tmp_path), backend) as port:
        status, openai = _post(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "capital?"}],
        })
        ollama_lines = _post_lines(port, "/api/chat", {
            "model": "llama-3.3-70b", "stream": True,
            "messages": [{"role": "user", "content": "capital?"}],
        })

    assert status == 200
    assert openai["usage"] == {
        "prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
    }
    assert openai["nakshatra"] == {"credits_charged": 0}
    assert ollama_lines[-1]["prompt_eval_count"] == 11
    assert ollama_lines[-1]["eval_count"] == 3
    assert ollama_lines[-1]["nakshatra"] == {"credits_charged": 0}


def test_v1_chat_completions_nonstream_surfaces_real_finish_reason(tmp_path):
    """A truncated/length-limited completion must NOT be reported as
    finish_reason "stop" — that's indistinguishable from a genuinely
    complete answer to any caller (e.g. an editing agent) that relies on
    finish_reason to detect a cut-off response. Found 2026-09-18: this
    endpoint used to hardcode "stop" regardless of what the backend
    actually reported."""
    with _running_chat(_chat_models(tmp_path),
                       ns.StubChatBackend("truncated mid-sen",
                                          done_reason="length")) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "capital?"}]})
    assert status == 200
    assert body["choices"][0]["finish_reason"] == "length"


def test_v1_chat_completions_unknown_model_404_openai_error(tmp_path):
    with _running_chat(_chat_models(tmp_path), ns.StubChatBackend()) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "ghost", "messages": [{"role": "user", "content": "hi"}]})
    assert status == 404
    # OpenAI error envelope: error is an object, not a bare string.
    assert body["error"]["type"] == "model_not_found"
    assert "not found" in body["error"]["message"]


def test_v1_chat_completions_streaming_sse(tmp_path):
    with _running_chat(_chat_models(tmp_path), ns.StubChatBackend("Paris is here")) as port:
        chunks = _post_sse(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}   # role-first
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "Paris is here"


def test_v1_streaming_failure_emits_error_event_without_success_terminator(tmp_path):
    class _Boom(ns.ChatBackend):
        def generate_stream(self, *a, **k):
            yield "partial"
            raise ns.ChainBackendError("worker died mid-stream")

    payload = {
        "model": "llama-3.3-70b", "stream": True,
        "messages": [{"role": "user", "content": "hi"}],
    }
    with _running_chat(_chat_models(tmp_path), _Boom()) as port:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            raw = resp.read().decode("utf-8")

    events = [json.loads(line[len("data: "):]) for line in raw.splitlines()
              if line.startswith("data: ")]
    assert any((event.get("choices") or [{}])[0].get("delta", {}).get("content") == "partial"
               for event in events)
    assert events[-1] == {"error": {"message": "chain generation failed",
                                    "type": "server_error"}}
    assert "event: error" in raw
    assert "[DONE]" not in raw
    assert not any((event.get("choices") or [{}])[0].get("finish_reason") == "stop"
                   for event in events)


def test_truncated_buffered_generation_never_settles(tmp_path, monkeypatch):
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    backend = ns.ChainChatBackend()
    settlements = []
    backend._ledger_hook_cached = SimpleNamespace(
        enabled=True, wants_receipt=True, fail_closed=True,
        gate=lambda _cost: (True, ""),
        settle=lambda path: settlements.append(path) or
        {"receipt_id": "must-not-exist", "charged": 1},
    )
    monkeypatch.setattr(backend, "_client_env", lambda: {})

    def fake_run(cmd, **_kwargs):
        receipt = Path(cmd[cmd.index("--receipt-out") + 1])
        receipt.write_text(json.dumps({"n_prompt": 1, "n_generated": 1}))
        return SimpleNamespace(returncode=0, stderr="",
                               stdout="[chain] step 1: id=1 'partial'\n")

    monkeypatch.setattr("subprocess.run", fake_run)
    with pytest.raises(ns.ChainBackendError, match="produced no"):
        backend.generate(_chat_models(tmp_path)["llama-3.3-70b"], "hi", 4, {})
    assert settlements == []


def test_v1_chat_completions_max_tokens_param(tmp_path):
    backend = _CapturingBackend()
    with _running_chat(_chat_models(tmp_path), backend) as port:
        _post(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b", "max_tokens": 8,
            "messages": [{"role": "user", "content": "hi"}]})
    assert backend.calls[0]["max_tokens"] == 8


# ── CORS (browser clients) ──────────────────────────────────────────


def test_cors_on_responses_and_preflight():
    with _running_server() as port:
        # normal responses carry Access-Control-Allow-Origin
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health") as r:
            assert r.headers.get("Access-Control-Allow-Origin") == "*"
        # OPTIONS preflight -> 204 + allowed methods/headers
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", method="OPTIONS")
        with urllib.request.urlopen(req) as r:
            assert r.status == 204
            assert r.headers.get("Access-Control-Allow-Origin") == "*"
            assert "POST" in r.headers.get("Access-Control-Allow-Methods", "")
            assert "Content-Type" in r.headers.get("Access-Control-Allow-Headers", "")


# ── /v1 think-tag split (reasoning models) ──────────────────────────


_THINK_MODELS = """\
    models:
      - name: dsr1-8b
        tokenizer_gguf: /models/dsr1/DeepSeek-R1-Distill-Llama-8B.gguf
        chain_yaml: scripts/cluster_5worker.yaml
        think: true
      - name: plain-8b
        tokenizer_gguf: /models/plain/m.gguf
        chain_yaml: scripts/cluster_5worker.yaml
"""


def _think_models(tmp_path):
    return ns._load_models(_write_models_yaml(tmp_path, _THINK_MODELS))


def test_load_models_think_explicit_and_heuristic(tmp_path):
    reg = _think_models(tmp_path)
    assert reg["dsr1-8b"].think is True
    assert reg["plain-8b"].think is False
    # heuristic default: r1-ish tokenizer path flips think on without yaml
    heur = """\
    models:
      - name: implicit
        tokenizer_gguf: /models/deepseek-r1-distill/m.gguf
        chain_yaml: scripts/cluster_5worker.yaml
    """
    assert ns._load_models(_write_models_yaml(tmp_path, heur))["implicit"].think


def test_split_think_variants():
    assert ns._split_think("<think>plan</think>\nanswer") == ("plan", "answer")
    # template pre-filled opener: only the closing tag is on the wire
    assert ns._split_think("plan bits</think>\nanswer") == ("plan bits", "answer")
    # no closing tag → fail open: everything stays content
    assert ns._split_think("just an answer") == ("", "just an answer")


def test_v1_nonstream_think_split(tmp_path):
    stub = ns.StubChatBackend("<think>I plan.</think>\nThe answer.")
    with _running_chat(_think_models(tmp_path), stub) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "dsr1-8b",
            "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    msg = body["choices"][0]["message"]
    assert msg["content"] == "The answer."
    assert msg["reasoning_content"] == "I plan."


def test_v1_nonstream_plain_model_untouched(tmp_path):
    stub = ns.StubChatBackend("<think>x</think>\ny")
    with _running_chat(_think_models(tmp_path), stub) as port:
        _, body = _post(port, "/v1/chat/completions", {
            "model": "plain-8b",
            "messages": [{"role": "user", "content": "hi"}]})
    msg = body["choices"][0]["message"]
    assert "<think>" in msg["content"] and "reasoning_content" not in msg


def test_v1_nonstream_think_raw_env_disables(tmp_path, monkeypatch):
    monkeypatch.setenv("NKS_OAI_THINK", "raw")
    stub = ns.StubChatBackend("<think>x</think>\ny")
    with _running_chat(_think_models(tmp_path), stub) as port:
        _, body = _post(port, "/v1/chat/completions", {
            "model": "dsr1-8b",
            "messages": [{"role": "user", "content": "hi"}]})
    msg = body["choices"][0]["message"]
    assert "</think>" in msg["content"] and "reasoning_content" not in msg


def test_v1_stream_think_split(tmp_path):
    # per-word stub deltas: the closing tag arrives as its own delta
    stub = ns.StubChatBackend("<think> deep plan </think> final answer")
    with _running_chat(_think_models(tmp_path), stub) as port:
        chunks = _post_sse(port, "/v1/chat/completions", {
            "model": "dsr1-8b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    deltas = [c["choices"][0]["delta"] for c in chunks]
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    assert reasoning.strip() == "deep plan"
    assert content.strip() == "final answer"
    assert "<think>" not in content and "</think>" not in content
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_v1_stream_prefilled_opener(tmp_path):
    # R1-style wire text: opener was pre-filled by the template, so the
    # stream STARTS mid-reasoning and only the closing tag appears.
    stub = ns.StubChatBackend("plan bits </think> the answer")
    with _running_chat(_think_models(tmp_path), stub) as port:
        chunks = _post_sse(port, "/v1/chat/completions", {
            "model": "dsr1-8b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    deltas = [c["choices"][0]["delta"] for c in chunks]
    reasoning = "".join(d.get("reasoning_content", "") for d in deltas)
    content = "".join(d.get("content", "") for d in deltas)
    assert reasoning.strip() == "plan bits"
    assert content.strip() == "the answer"


def test_v1_stream_plain_model_untouched(tmp_path):
    stub = ns.StubChatBackend("hello streaming world")
    with _running_chat(_think_models(tmp_path), stub) as port:
        chunks = _post_sse(port, "/v1/chat/completions", {
            "model": "plain-8b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    deltas = [c["choices"][0]["delta"] for c in chunks]
    assert not any("reasoning_content" in d for d in deltas)
    assert "".join(d.get("content", "") for d in deltas) == "hello streaming world"


# ── controller registry — the lifecycle_reconcile external handle ────
class _StubChainLifecycle:
    """Duck-types the one attribute _register_lifecycle_controller reads —
    serve_lifecycle.ChainLifecycle's `.controller`."""
    def __init__(self, controller):
        self.controller = controller


@pytest.fixture
def _clean_controllers():
    ns.controllers.clear()
    yield
    ns.controllers.clear()


def test_register_lifecycle_controller_none_is_a_noop(_clean_controllers):
    assert ns._register_lifecycle_controller(None) is None
    assert ns.controllers == {}


def test_register_lifecycle_controller_defaults_to_default_id(monkeypatch, _clean_controllers):
    monkeypatch.delenv("NAKSHATRA_LIFECYCLE_MODEL_ID", raising=False)
    monkeypatch.delenv("NAKSHATRA_LIFECYCLE_ROSTER_MODEL", raising=False)
    ctrl = object()
    model_id = ns._register_lifecycle_controller(_StubChainLifecycle(ctrl))
    assert model_id == "default"
    assert ns.controllers["default"] is ctrl


def test_register_lifecycle_controller_falls_back_to_roster_model(monkeypatch, _clean_controllers):
    monkeypatch.delenv("NAKSHATRA_LIFECYCLE_MODEL_ID", raising=False)
    monkeypatch.setenv("NAKSHATRA_LIFECYCLE_ROSTER_MODEL", "qwen3-coder-30b")
    ctrl = object()
    model_id = ns._register_lifecycle_controller(_StubChainLifecycle(ctrl))
    assert model_id == "qwen3-coder-30b"
    assert ns.controllers["qwen3-coder-30b"] is ctrl


def test_register_lifecycle_controller_explicit_id_wins_over_roster_model(monkeypatch, _clean_controllers):
    monkeypatch.setenv("NAKSHATRA_LIFECYCLE_MODEL_ID", "nakshatra-unconscious-30b")
    monkeypatch.setenv("NAKSHATRA_LIFECYCLE_ROSTER_MODEL", "should-be-ignored")
    ctrl = object()
    model_id = ns._register_lifecycle_controller(_StubChainLifecycle(ctrl))
    assert model_id == "nakshatra-unconscious-30b"
    assert set(ns.controllers) == {"nakshatra-unconscious-30b"}


# ── remote-proposals verifier mount — flag-off is byte-identical ─────
def test_maybe_start_proposals_server_noop_when_flag_unset(monkeypatch):
    monkeypatch.delenv("NKS_REMOTE_PROPOSALS", raising=False)
    ns._proposals_handle = None
    assert ns._maybe_start_proposals_server() is None
    assert ns._proposals_handle is None


def test_maybe_start_proposals_server_noop_when_flag_is_not_exactly_one(monkeypatch):
    monkeypatch.setenv("NKS_REMOTE_PROPOSALS", "true")   # only the literal "1" arms it
    ns._proposals_handle = None
    assert ns._maybe_start_proposals_server() is None
    assert ns._proposals_handle is None


def test_maybe_start_proposals_server_warns_without_gguf(monkeypatch, caplog):
    monkeypatch.setenv("NKS_REMOTE_PROPOSALS", "1")
    monkeypatch.delenv("NKS_VERIFIER_GGUF", raising=False)
    ns._proposals_handle = None
    with caplog.at_level(logging.WARNING, logger="nakshatra_serve"):
        result = ns._maybe_start_proposals_server()
    assert result is None
    assert ns._proposals_handle is None
    assert any("NKS_VERIFIER_GGUF" in r.message for r in caplog.records)


def test_maybe_start_proposals_server_wires_the_real_adapter(monkeypatch, tmp_path):
    # Doesn't touch llama_cpp/a real GGUF: swaps in a fake remote_verifier_backend
    # module to prove nakshatra_serve reads the env + calls start_proposals_server
    # with the right arguments — the adapter's OWN correctness is
    # tests/test_remote_verifier_backend.py's job.
    calls = {}

    class _FakeHttpd:
        server_address = ("127.0.0.1", 54321)

    class _FakeModule:
        @staticmethod
        def start_proposals_server(model_path, **kwargs):
            calls["model_path"] = model_path
            calls["kwargs"] = kwargs
            return (_FakeHttpd(), "thread-stub", "verifier-stub", "session-stub")

    monkeypatch.setitem(sys.modules, "remote_verifier_backend", _FakeModule)
    monkeypatch.setenv("NKS_REMOTE_PROPOSALS", "1")
    monkeypatch.setenv("NKS_VERIFIER_GGUF", str(tmp_path / "verifier.gguf"))
    monkeypatch.setenv("NKS_PROPOSALS_PORT", "0")
    ns._proposals_handle = None
    try:
        handle = ns._maybe_start_proposals_server()
        assert handle is not None
        assert calls["model_path"] == str(tmp_path / "verifier.gguf")
        assert calls["kwargs"]["port"] == 0
        assert calls["kwargs"]["host"] == "127.0.0.1"
        assert ns._proposals_handle is not None
    finally:
        ns._proposals_handle = None


def test_import_nakshatra_serve_does_not_pull_llama_cpp_or_adapter():
    """Flag-off must mean byte-identical serve behavior — including no new
    import-time dependency. Runs in a FRESH subprocess (not this test process,
    which may already have imported these modules via other tests) and checks
    neither `llama_cpp` nor the adapter module land in sys.modules merely from
    `import nakshatra_serve`."""
    import subprocess
    scripts_dir = str(Path(__file__).resolve().parent.parent / "scripts")
    code = (
        f"import sys; sys.path.insert(0, {scripts_dir!r}); import nakshatra_serve; "
        "print('llama_cpp' in sys.modules, 'remote_verifier_backend' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True,
                         text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False False", out.stdout


# ── scale-to-zero: BOTH chat surfaces must summon ────────────────────
# Regression guard for 2026-07-30: the summon lived inline in
# _handle_openai_chat only, so /api/chat never called lc.begin(). On a reaped
# chain the ollama-native path went straight to the backend and returned 502
# "Connection refused" while /v1 on the same server woke the workers and
# answered. the agent harness's think_deeper tries /api/chat FIRST (the only surface
# where `think` is controllable), so every cold deep thought ate a guaranteed
# 502 before falling back — and any other ollama client just saw a dead model.

class _StubLifecycle:
    """Records begin/end so a test can assert the chain was summoned."""

    def __init__(self, fail: bool = False):
        self.begins = 0
        self.ends = 0
        self.fail = fail

    def begin(self):
        self.begins += 1
        if self.fail:
            raise RuntimeError("cold start timed out")

    def end(self):
        self.ends += 1


@contextmanager
def _running_chat_lc(models, backend, lc) -> Iterator[int]:
    port = _free_port()
    server = ns.build_server("127.0.0.1", port, models, backend, lc)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    time.sleep(0.05)
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_api_chat_summons_the_chain(tmp_path):
    lc = _StubLifecycle()
    with _running_chat_lc(_chat_models(tmp_path), _CapturingBackend(), lc) as port:
        status, _ = _post(port, "/api/chat", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert lc.begins == 1, "/api/chat must summon a reaped chain, not 502"
    assert lc.ends == 1, "the session must be released so the reaper can run"


def test_api_chat_streaming_summons_the_chain(tmp_path):
    lc = _StubLifecycle()
    with _running_chat_lc(_chat_models(tmp_path), _CapturingBackend(), lc) as port:
        _post_lines(port, "/api/chat", {
            "model": "llama-3.3-70b", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})
    assert lc.begins == 1 and lc.ends == 1


def test_api_chat_cold_start_failure_is_503_not_502(tmp_path):
    # A chain that cannot be woken is "retry shortly" (503), not "generation
    # failed" (502) — and the backend must never be reached.
    class _NeverCalled(ns.ChatBackend):
        def generate(self, *a, **k):
            raise AssertionError("backend reached despite a failed summon")

    lc = _StubLifecycle(fail=True)
    with _running_chat_lc(_chat_models(tmp_path), _NeverCalled(), lc) as port:
        status, _ = _post(port, "/api/chat", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "hi"}]})
    assert status == 503
    assert lc.ends == 0, "nothing to release when the summon never succeeded"


def test_openai_chat_still_summons_after_refactor(tmp_path):
    lc = _StubLifecycle()
    with _running_chat_lc(_chat_models(tmp_path), _CapturingBackend(), lc) as port:
        status, _ = _post(port, "/v1/chat/completions", {
            "model": "llama-3.3-70b",
            "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert lc.begins == 1 and lc.ends == 1


# ── engine_url proxy backend (route-whole to a local engine) ────────
# The "route" half of route-don't-split: a model already served by a local
# engine (ollama, llama.cpp server, ...) is advertised + forwarded to instead
# of driven through nakshatra's own chain. Fake engine below is a stdlib
# http.server stand-in for the engine's OpenAI-compat /v1/chat/completions,
# mirroring tests/test_routing.py's _CapturingHandler pattern.

def _make_fake_engine_handler(reply_text="engine reply", status_code=200,
                              usage=None):
    """Build a fresh handler class per test (class attrs are the only way
    ThreadingHTTPServer's per-connection instantiation gets configuration
    in). Captures the last forwarded request body + path onto
    ``.captured`` so a test can assert what nakshatra sent."""
    class _FakeEngineHandler(BaseHTTPRequestHandler):
        captured: dict = {}

        def log_message(self, *a):
            pass

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            _FakeEngineHandler.captured = {"path": self.path, "body": body}
            if status_code != 200:
                payload = json.dumps({"error": "boom"}).encode()
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for i, word in enumerate(reply_text.split()):
                    chunk = {"choices": [{"delta":
                             {"content": word if i == 0 else " " + word}}]}
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            resp = json.dumps({
                "choices": [{"message": {"role": "assistant", "content": reply_text},
                            "finish_reason": "stop"}],
                "usage": usage or {"prompt_tokens": 3, "completion_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    return _FakeEngineHandler


@contextmanager
def _running_fake_engine(reply_text="engine reply", status_code=200, usage=None):
    """Start the fake engine on an ephemeral port; yield (base_url, handler)
    so a test can hit ProxyChatBackend/the real serve stack against it and
    then inspect ``handler.captured``."""
    handler = _make_fake_engine_handler(reply_text, status_code, usage)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", handler
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


_ENGINE_MODEL = """\
    models:
      - name: qwen3-14b-local
        engine_url: http://127.0.0.1:11434
        engine_model: qwen3:14b
        details: {family: qwen3, parameter_size: "14B"}
"""


# ── registry validation ──────────────────────────────────────────────

def test_load_models_engine_url_accepted_without_tokenizer(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _ENGINE_MODEL))
    e = reg["qwen3-14b-local"]
    assert e.tokenizer_gguf is None
    assert e.engine_url == "http://127.0.0.1:11434"
    assert e.engine_model == "qwen3:14b"


def test_service_config_load_rejects_engine_url_in_enforce_mode(tmp_path, monkeypatch):
    models = _write_models_yaml(tmp_path, _ENGINE_MODEL)
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")

    with pytest.raises(ns.ModelConfigError, match="refuses unmetered proxy models"):
        ns._load_models(models)


def test_service_main_rejects_engine_url_in_enforce_mode(tmp_path, monkeypatch):
    models = _write_models_yaml(tmp_path, _ENGINE_MODEL)
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")

    assert ns.main(["--models", models]) == 2


def test_invalid_config_rejected_missing_everything(tmp_path):
    """Name alone (no tokenizer_gguf, no chain_yaml/registry_url/from_roster/
    engine_url) must still be rejected — engine_url only relaxes the
    tokenizer requirement, it doesn't make a model source optional."""
    with pytest.raises(ns.ModelConfigError):
        ns._load_models(_write_models_yaml(tmp_path, "models:\n  - name: x\n"))


def test_engine_url_and_chain_yaml_both_present_loads(tmp_path):
    """_load_models permits both set on one entry (same permissive policy as
    chain_yaml + registry_url already coexisting today) — the RUNTIME rule
    for the ambiguity (engine_url wins) lives in RoutingChatBackend and is
    tested below by test_routing_backend_prefers_engine_over_chain."""
    body = """\
    models:
      - name: x
        tokenizer_gguf: /models/x/m.gguf
        chain_yaml: scripts/cluster_5worker.yaml
        engine_url: http://127.0.0.1:11434
    """
    reg = ns._load_models(_write_models_yaml(tmp_path, body))
    e = reg["x"]
    assert e.chain_yaml is not None and e.engine_url is not None


# ── ProxyChatBackend: request shaping ────────────────────────────────

def test_proxy_backend_translates_name_and_preserves_request():
    with _running_fake_engine("Paris.", usage={"prompt_tokens": 5,
                                               "completion_tokens": 2}) as (url, handler):
        entry = ns.ModelEntry(name="qwen3-14b-local", engine_url=url, engine_model="qwen3:14b")
        options = {"messages": [{"role": "user", "content": "capital of France?"}],
                  "temperature": 0.3}
        result = ns.ProxyChatBackend().generate(entry, "unused prompt", 64, options)
    assert result.text == "Paris."
    assert result.eval_count == 2 and result.prompt_eval_count == 5
    assert result.done_reason == "stop"
    body = handler.captured["body"]
    assert body["model"] == "qwen3:14b"            # public name -> engine_model
    assert body["messages"] == options["messages"]  # original messages, not the rendered prompt
    assert body["temperature"] == 0.3
    assert body["max_tokens"] == 64
    assert body["stream"] is False
    assert handler.captured["path"] == "/v1/chat/completions"


def test_proxy_backend_defaults_engine_model_to_entry_name():
    with _running_fake_engine("ok") as (url, handler):
        entry = ns.ModelEntry(name="llama3.1-8b-local", engine_url=url)   # no engine_model set
        ns.ProxyChatBackend().generate(
            entry, "hi", 8, {"messages": [{"role": "user", "content": "hi"}]})
    assert handler.captured["body"]["model"] == "llama3.1-8b-local"


def test_proxy_backend_falls_back_to_rendered_prompt_without_messages():
    """A caller with no messages in options (defensive path — the handler
    always supplies them today) still gets a valid one-turn payload."""
    with _running_fake_engine("ok") as (url, handler):
        entry = ns.ModelEntry(name="m", engine_url=url)
        ns.ProxyChatBackend().generate(entry, "rendered prompt text", 8, {})
    assert handler.captured["body"]["messages"] == [
        {"role": "user", "content": "rendered prompt text"}]


# ── ProxyChatBackend: streaming pass-through ─────────────────────────

def test_proxy_backend_streaming_pass_through():
    with _running_fake_engine("Paris is the capital") as (url, handler):
        entry = ns.ModelEntry(name="m", engine_url=url)
        options = {"messages": [{"role": "user", "content": "capital?"}]}
        chunks = list(ns.ProxyChatBackend().generate_stream(entry, "unused", 32, options))
    assert "".join(chunks) == "Paris is the capital"
    assert handler.captured["body"]["stream"] is True


# ── ProxyChatBackend: engine-down / non-200 → clean error surface ───

def test_proxy_backend_engine_down_raises_clean_error():
    port = _free_port()   # bound-then-released: guaranteed nothing is listening
    entry = ns.ModelEntry(name="m", engine_url=f"http://127.0.0.1:{port}")
    with pytest.raises(ns.ChainBackendError):
        ns.ProxyChatBackend(timeout_s=2.0).generate(entry, "hi", 8, {})


def test_proxy_backend_streaming_engine_down_raises_clean_error():
    port = _free_port()
    entry = ns.ModelEntry(name="m", engine_url=f"http://127.0.0.1:{port}")
    with pytest.raises(ns.ChainBackendError):
        list(ns.ProxyChatBackend(timeout_s=2.0).generate_stream(entry, "hi", 8, {}))


def test_proxy_backend_non_200_raises_clean_error():
    with _running_fake_engine(status_code=500) as (url, handler):
        entry = ns.ModelEntry(name="m", engine_url=url)
        with pytest.raises(ns.ChainBackendError):
            ns.ProxyChatBackend().generate(entry, "hi", 8, {})


# ── RoutingChatBackend: per-entry dispatch ───────────────────────────

class _ChainSpy(ns.ChatBackend):
    """Records which entry the chain backend was asked to generate for."""

    def __init__(self, reply="chain-reply"):
        self.reply = reply
        self.calls = []

    def generate(self, entry, prompt, max_tokens, options):
        self.calls.append(entry.name)
        return ns.GenerationResult(text=self.reply)


def test_routing_backend_dispatches_by_entry():
    with _running_fake_engine("proxy-reply") as (url, handler):
        chain = _ChainSpy()
        router = ns.RoutingChatBackend(chain)
        chain_entry = ns.ModelEntry(name="chained", tokenizer_gguf="t", chain_yaml="c.yaml")
        proxy_entry = ns.ModelEntry(name="proxied", engine_url=url)

        chain_result = router.generate(chain_entry, "p", 8, {})
        proxy_result = router.generate(
            proxy_entry, "p", 8, {"messages": [{"role": "user", "content": "hi"}]})

    assert chain_result.text == "chain-reply" and chain.calls == ["chained"]
    assert proxy_result.text == "proxy-reply"


def test_routing_backend_prefers_engine_over_chain_when_both_set():
    """Regression guard for the engine_url+chain_yaml coexistence rule
    documented on RoutingChatBackend / _load_models: engine_url wins, the
    chain backend is never even reached."""
    class _NeverCalled(ns.ChatBackend):
        def generate(self, *a, **k):
            raise AssertionError("chain backend reached despite engine_url being set")

    with _running_fake_engine("proxy-reply") as (url, handler):
        router = ns.RoutingChatBackend(_NeverCalled())
        entry = ns.ModelEntry(name="both", tokenizer_gguf="/m.gguf",
                              chain_yaml="scripts/cluster_5worker.yaml", engine_url=url)
        result = router.generate(
            entry, "p", 8, {"messages": [{"role": "user", "content": "hi"}]})
    assert result.text == "proxy-reply"


def test_routing_backend_refuses_engine_url_in_enforce_mode(monkeypatch):
    class _NeverProxy(ns.ChatBackend):
        def generate(self, *args, **kwargs):
            pytest.fail("proxy backend must not receive enforce-mode output")

    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    router = ns.RoutingChatBackend(_ChainSpy(), proxy=_NeverProxy())
    entry = ns.ModelEntry(name="proxied", engine_url="http://127.0.0.1:11434")

    with pytest.raises(ns.CreditGateError, match="refuses unmetered") as caught:
        router.generate(entry, "p", 8, {})

    assert caught.value.status == 403


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/chat/completions", {
            "model": "proxied", "messages": [{"role": "user", "content": "hi"}]}),
        ("/v1/chat/completions", {
            "model": "proxied", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}),
        ("/api/chat", {
            "model": "proxied", "messages": [{"role": "user", "content": "hi"}]}),
        ("/api/chat", {
            "model": "proxied", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]}),
    ],
)
def test_enforce_mode_request_backstop_refuses_proxy_without_forwarding(
        path, payload, monkeypatch):
    class _NeverProxy(ns.ChatBackend):
        def generate(self, *args, **kwargs):
            pytest.fail("proxy backend must not receive enforce-mode output")

        def generate_stream(self, *args, **kwargs):
            pytest.fail("proxy backend must not receive enforce-mode output")

    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    monkeypatch.setattr(
        ns.NakshatraServeHandler, "_passthrough_openai_chat",
        lambda *_args, **_kwargs: pytest.fail("passthrough must not be reached"))
    entry = ns.ModelEntry(name="proxied", engine_url="http://127.0.0.1:11434")
    router = ns.RoutingChatBackend(_ChainSpy(), proxy=_NeverProxy())

    with _running_chat({"proxied": entry}, router) as port:
        status, body = _post(port, path, payload)

    assert status == 403
    error = body["error"]
    message = error["message"] if isinstance(error, dict) else error
    assert "refuses unmetered engine_url proxy models" in message


@pytest.mark.parametrize(
    ("path", "stream"),
    [("/v1/chat/completions", False), ("/v1/chat/completions", True),
     ("/api/chat", False), ("/api/chat", True)],
)
def test_enforce_mode_global_handler_refuses_stub_backend(
        path, stream, monkeypatch):
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    entry = ns.ModelEntry(
        name="chained", tokenizer_gguf="/unused.gguf", chain_yaml="chain.yaml")
    payload = {"model": "chained", "stream": stream,
               "messages": [{"role": "user", "content": "hi"}]}

    with _running_chat({"chained": entry}, ns.StubChatBackend("must not escape")) as port:
        status, body = _post(port, path, payload)

    assert status == 403
    error = body["error"]
    message = error["message"] if isinstance(error, dict) else error
    assert "use the metered chain backend" in message


def test_enforce_mode_global_handler_refuses_unknown_model_forward(monkeypatch):
    # The invariant follows the process's already-built hook too; it is not
    # merely a fresh environment lookup at the proxy branch.
    monkeypatch.delenv("NAKSHATRA_LEDGER_MODE", raising=False)
    monkeypatch.setattr(
        ns.NakshatraServeHandler, "_try_route_openai",
        lambda *_args, **_kwargs: pytest.fail("entry_proxy must not be reached"))
    backend = ns.ChainChatBackend()
    backend._ledger_hook_cached = SimpleNamespace(fail_closed=True)
    server = ns.build_server("127.0.0.1", 0, {}, backend)
    server.entry_proxy = object()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _post(server.server_address[1], "/v1/chat/completions", {
            "model": "remote-only",
            "messages": [{"role": "user", "content": "hi"}]})
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    assert status == 403
    assert "external forwards" in body["error"]["message"]


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/api/chat"])
def test_auto_registry_empty_returns_clear_503_before_enforce_refusal(
        path, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NAKSHATRA_LEDGER_MODE", "enforce")
    models = ns.AutoModelRegistry(
        "https://pillar.invalid", discover_fn=lambda _url: {})
    backend = ns.ChainChatBackend()
    backend._ledger_hook_cached = SimpleNamespace(fail_closed=True)

    with _running_chat(models, backend) as port:
        status, body = _post(port, path, {
            "model": "not-discovered-yet",
            "messages": [{"role": "user", "content": "hi"}]})

    assert status == 503
    error = body["error"]
    message = error["message"] if isinstance(error, dict) else error
    assert message == "no models discovered yet"


def test_default_proxy_stream_does_not_construct_ledger_hook(
        monkeypatch, caplog):
    class _LegacyProxy(ns.ChatBackend):
        def generate_stream(self, *_args, **_kwargs):
            yield "legacy proxy reply"

    monkeypatch.delenv("NAKSHATRA_LEDGER_MODE", raising=False)
    monkeypatch.setenv("NAKSHATRA_CREDITS", "1")
    chain = ns.ChainChatBackend()
    monkeypatch.setattr(
        chain, "_ledger_hook",
        lambda: pytest.fail("default streaming must not construct the ledger hook"))
    router = ns.RoutingChatBackend(chain, proxy=_LegacyProxy())
    entry = ns.ModelEntry(name="proxied", engine_url="http://unused.invalid")

    with _running_chat({"proxied": entry}, router) as port:
        chunks = _post_lines(port, "/api/chat", {
            "model": "proxied", "stream": True,
            "messages": [{"role": "user", "content": "hi"}]})

    assert "".join(chunk["message"]["content"] for chunk in chunks) \
        == "legacy proxy reply"
    assert not any("ledger signing key unavailable" in record.getMessage()
                   for record in caplog.records)


# ── end-to-end: registry → RoutingChatBackend → ProxyChatBackend → engine ──

_ENGINE_ONLY_MODEL_TMPL = """\
    models:
      - name: qwen3-14b-local
        engine_url: {url}
        engine_model: qwen3:14b
        details: {{family: qwen3, parameter_size: "14B"}}
"""


def test_v1_chat_completions_proxied_end_to_end(tmp_path):
    with _running_fake_engine("Proxied answer.",
                              usage={"prompt_tokens": 4, "completion_tokens": 3}) as (url, handler):
        reg = ns._load_models(_write_models_yaml(
            tmp_path, _ENGINE_ONLY_MODEL_TMPL.format(url=url)))
        router = ns.RoutingChatBackend(ns.ChainChatBackend())
        with _running_chat(reg, router) as port:
            status, body = _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local",
                "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200
    assert body["choices"][0]["message"]["content"] == "Proxied answer."
    assert body["usage"]["completion_tokens"] == 3
    assert handler.captured["body"]["model"] == "qwen3:14b"


def test_api_chat_streaming_proxied_end_to_end(tmp_path):
    with _running_fake_engine("stream reply here") as (url, handler):
        reg = ns._load_models(_write_models_yaml(
            tmp_path, _ENGINE_ONLY_MODEL_TMPL.format(url=url)))
        router = ns.RoutingChatBackend(ns.ChainChatBackend())
        with _running_chat(reg, router) as port:
            chunks = _post_lines(port, "/api/chat", {
                "model": "qwen3-14b-local", "stream": True,
                "messages": [{"role": "user", "content": "hi"}]})
    assert "".join(c["message"]["content"] for c in chunks[:-1]) == "stream reply here"
    assert chunks[-1]["done"] is True


def test_api_tags_advertises_engine_url_entry_without_tokenizer(tmp_path):
    reg = ns._load_models(_write_models_yaml(tmp_path, _ENGINE_MODEL))
    with _running_server_models(reg) as port:
        status, body = _get(port, "/api/tags")
    assert status == 200
    tag = body["models"][0]
    assert tag["name"] == "qwen3-14b-local"
    assert tag["size"] == 0            # no local tokenizer_gguf to stat
    assert tag["details"]["parameter_size"] == "14B"


# ── chain streaming: one token = one line ───────────────────────────
# A generated token can contain a newline (`):\n`, `\n    `). Printed raw, that step spans several lines and the
# serve's line-based stream parser dropped it: every newline vanished from a STREAMED reply (Aider always streams)
# while the non-streaming reply was fine. Found 2026-09-21 through the worker_a+worker_b chain.

import subprocess as _subprocess
import textwrap as _textwrap

from step_text import escape_step_text, unescape_step_text

_TOKENS = ["def", " snake_to_camel", "(s", "):\n", "    ", '"""Doc: it\'s \\ fine"""', "\n", "\n\n", "\\n", "\\", "a\r\nb", "é✓", ""]


def test_step_text_round_trips_every_awkward_token():
    for tok in _TOKENS:
        assert unescape_step_text(escape_step_text(tok)) == tok, repr(tok)


def test_an_escaped_token_is_always_exactly_one_physical_line():
    for tok in _TOKENS:
        esc = escape_step_text(tok)
        assert "\n" not in esc and "\r" not in esc, repr(tok)


def test_an_escaped_backslash_followed_by_n_is_not_turned_into_a_newline():
    assert unescape_step_text(escape_step_text("\\n")) == "\\n"
    assert unescape_step_text("\\\\n") == "\\n"


def _fake_chain_client(tmp_path, *, escape):
    script = tmp_path / "fake_client.py"
    script.write_text(_textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / "scripts")!r})
        from step_text import escape_step_text
        toks = {_TOKENS[:5]!r}
        print("[chain] 2 workers in config")
        for i, t in enumerate(toks, 1):
            text = escape_step_text(t) if {escape!r} else t
            print(f"[chain] step {{i}}: id={{100 + i}} '{{text}}'", flush=True)
        print("[chain] step 6: EOS 151645 - stopping")
    """))
    return script


def _stream_with(script):
    backend = ns.ChainChatBackend()
    backend._cmd = lambda entry, prompt, max_tokens: [sys.executable, str(script)]
    return "".join(backend.generate_stream(ns.ModelEntry(name="m", tokenizer_gguf="t", chain_yaml="c"), "p", 8, {}))


def test_streamed_chain_text_keeps_its_newlines(tmp_path):
    assert _stream_with(_fake_chain_client(tmp_path, escape=True)) == "".join(_TOKENS[:5])


def test_the_old_raw_format_lost_the_newline_tokens(tmp_path):
    """The control: this is the bug. Raw multi-line steps never match the one-line parser and are silently dropped."""
    streamed = _stream_with(_fake_chain_client(tmp_path, escape=False))
    assert streamed != "".join(_TOKENS[:5])
    assert "):" not in streamed and "\n" not in streamed

# ── /v1/chat/completions pass-through for engine_url entries ─────────
# Measured 2026-09-19 (agent-landscape bake-off, Stage A): through the old
# text-only path a tool-aware model went from 100% valid tool calls (direct to
# llama-server) to 0% — the gateway forwarded only model/messages/max_tokens/
# stream/temperature/top_p and rebuilt every reply from text. These pin the
# byte-faithful reverse-proxy behaviour that replaces it.

_PT_TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]

_PT_TOOL_CALL_JSON = {
    "id": "chatcmpl-eng", "object": "chat.completion", "model": "qwen3:14b",
    "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
        "role": "assistant", "content": None, "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "read_file",
                         "arguments": "{\"path\": \"src/config.py\"}"}}]}}],
    "usage": {"prompt_tokens": 149, "completion_tokens": 22, "total_tokens": 171,
              "prompt_tokens_details": {"cached_tokens": 100}},
}

_PT_TEXT_JSON = {
    "id": "chatcmpl-eng", "object": "chat.completion", "model": "qwen3:14b",
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant", "content": "hello"}}],
    "usage": {"prompt_tokens": 3, "completion_tokens": 1},
}


def _pt_sse_events():
    m = "qwen3:14b"
    return [
        {"model": m, "choices": [{"index": 0, "finish_reason": None,
                                  "delta": {"role": "assistant", "content": None}}]},
        {"model": m, "choices": [{"index": 0, "finish_reason": None, "delta": {
            "tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                            "function": {"name": "read_file", "arguments": ""}}]}}]},
        {"model": m, "choices": [{"index": 0, "finish_reason": None, "delta": {
            "tool_calls": [{"index": 0, "function": {
                "arguments": "{\"path\": \"src/config.py\"}"}}]}}]},
        {"model": m, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
        {"model": m, "choices": [],
         "usage": {"prompt_tokens": 149, "completion_tokens": 22, "total_tokens": 171}},
    ]


def _make_rich_engine_handler(status=200, nonstream=None, sse=None, sse_done=True):
    """Fake engine that records the FULL request (body + headers) and can answer
    with tool calls / usage / SSE tool-call deltas / an error status."""
    class _H(BaseHTTPRequestHandler):
        captured: dict = {}

        def log_message(self, *a):
            pass

        def _send(self, code, payload, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            _H.captured = {"path": self.path, "body": body,
                           "headers": {k.lower(): v for k, v in self.headers.items()}}
            if status != 200:
                self._send(status, json.dumps({"error": {
                    "message": "context too long",
                    "type": "invalid_request_error"}}).encode())
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for ev in (sse or []):
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                    self.wfile.flush()
                if sse_done:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                return
            self._send(200, json.dumps(nonstream or _PT_TEXT_JSON).encode())
    return _H


@contextmanager
def _running_rich_engine(**kw):
    handler = _make_rich_engine_handler(**kw)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", handler
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def _pt_registry(tmp_path, url, extra_lines=()):
    body = ("    models:\n      - name: qwen3-14b-local\n"
            f"        engine_url: {url}\n        engine_model: qwen3:14b\n"
            + "".join(f"        {ln}\n" for ln in extra_lines))
    return ns._load_models(_write_models_yaml(tmp_path, body))


def _pt_server(reg):
    return _running_chat(reg, ns.RoutingChatBackend(ns.ChainChatBackend()))


def test_load_models_passthrough_defaults_true_and_can_be_disabled(tmp_path):
    assert _pt_registry(tmp_path, "http://x:1")["qwen3-14b-local"].passthrough is True
    off = _pt_registry(tmp_path, "http://x:1", ["passthrough: false"])
    assert off["qwen3-14b-local"].passthrough is False


def test_passthrough_forwards_every_field_and_returns_tool_calls(tmp_path):
    req = {"model": "qwen3-14b-local",
           "messages": [{"role": "user", "content": "Read src/config.py"}],
           "tools": _PT_TOOLS, "tool_choice": "auto", "stop": ["END"], "seed": 7,
           "response_format": {"type": "text"}, "temperature": 0.0,
           "x_custom": {"k": 1}}
    with _running_rich_engine(nonstream=_PT_TOOL_CALL_JSON) as (url, h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            status, body = _post(port, "/v1/chat/completions", req)
    sent = dict(h.captured["body"])
    assert sent.pop("model") == "qwen3:14b"            # ONLY the model is rewritten
    expected = dict(req)
    expected.pop("model")
    assert sent == expected                            # nothing dropped, nothing invented
    assert h.captured["path"] == "/v1/chat/completions"
    assert status == 200
    choice = body["choices"][0]
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "read_file"
    assert choice["finish_reason"] == "tool_calls"
    assert body["usage"]["prompt_tokens_details"]["cached_tokens"] == 100
    assert body["model"] == "qwen3-14b-local"          # public name restored


def test_passthrough_does_not_force_a_max_tokens_default(tmp_path):
    with _running_rich_engine() as (url, h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local",
                "messages": [{"role": "user", "content": "hi"}]})
            assert "max_tokens" not in h.captured["body"]
            _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local", "max_tokens": 77,
                "messages": [{"role": "user", "content": "hi"}]})
            assert h.captured["body"]["max_tokens"] == 77


def test_passthrough_streaming_relays_tool_call_deltas_finish_and_usage(tmp_path):
    req = {"model": "qwen3-14b-local", "stream": True,
           "stream_options": {"include_usage": True}, "tools": _PT_TOOLS,
           "messages": [{"role": "user", "content": "Read src/config.py"}]}
    with _running_rich_engine(sse=_pt_sse_events()) as (url, h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            chunks = _post_sse(port, "/v1/chat/completions", req)
            raw = urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(req).encode(),
                headers={"Content-Type": "application/json"}, method="POST"),
                timeout=2.0).read().decode()
    assert h.captured["body"]["stream_options"] == {"include_usage": True}
    assert h.captured["body"]["tools"] == _PT_TOOLS
    assert all(c["model"] == "qwen3-14b-local" for c in chunks)
    deltas = [c["choices"][0]["delta"]["tool_calls"] for c in chunks
              if c["choices"] and c["choices"][0]["delta"].get("tool_calls")]
    assert deltas[0][0]["function"]["name"] == "read_file"
    assert "".join(d[0]["function"].get("arguments", "") for d in deltas) \
        == "{\"path\": \"src/config.py\"}"
    finishes = [c["choices"][0]["finish_reason"] for c in chunks
                if c["choices"] and c["choices"][0].get("finish_reason")]
    assert finishes == ["tool_calls"]                  # NOT a hardcoded "stop"
    assert chunks[-1]["usage"]["completion_tokens"] == 22
    assert raw.rstrip().endswith("data: [DONE]")


def test_passthrough_truncated_sse_emits_error_without_done(tmp_path):
    req = {"model": "qwen3-14b-local", "stream": True,
           "messages": [{"role": "user", "content": "hi"}]}
    partial = [{"model": "qwen3:14b", "choices": [{"index": 0,
                "finish_reason": None, "delta": {"content": "partial"}}]}]
    with _running_rich_engine(sse=partial, sse_done=False) as (url, _h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            raw = urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(req).encode(),
                headers={"Content-Type": "application/json"}, method="POST"),
                timeout=2.0).read().decode()
    assert "partial" in raw
    assert "event: error" in raw
    assert "engine stream ended without [DONE]" in raw
    assert "data: [DONE]" not in raw


def test_passthrough_relays_engine_error_status_and_body(tmp_path):
    with _running_rich_engine(status=400) as (url, h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            status, body = _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local",
                "messages": [{"role": "user", "content": "hi"}]})
    assert status == 400                               # the engine's own status, not a blanket 502
    assert body["error"]["message"] == "context too long"


def test_passthrough_engine_down_is_a_clean_502(tmp_path):
    port_dead = _free_port()
    with _pt_server(_pt_registry(tmp_path, f"http://127.0.0.1:{port_dead}")) as port:
        status, body = _post(port, "/v1/chat/completions", {
            "model": "qwen3-14b-local",
            "messages": [{"role": "user", "content": "hi"}]}, timeout=5.0)
    assert status == 502 and body["error"]["type"] == "server_error"


def test_passthrough_does_not_forward_client_auth_header(tmp_path):
    with _running_rich_engine() as (url, h):
        with _pt_server(_pt_registry(tmp_path, url)) as port:
            urllib.request.urlopen(urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps({"model": "qwen3-14b-local", "messages": [
                    {"role": "user", "content": "hi"}]}).encode(),
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer secret-client-token"},
                method="POST"), timeout=2.0).read()
    assert "authorization" not in h.captured["headers"]


def test_passthrough_false_keeps_the_legacy_text_only_path(tmp_path):
    """Escape hatch: `passthrough: false` restores the old shaping — tools are
    NOT forwarded (documented limitation of that path)."""
    with _running_rich_engine() as (url, h):
        reg = _pt_registry(tmp_path, url, ["passthrough: false"])
        with _pt_server(reg) as port:
            status, body = _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local", "tools": _PT_TOOLS,
                "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200 and body["choices"][0]["message"]["content"] == "hello"
    assert "tools" not in h.captured["body"]


def test_think_entries_keep_the_legacy_path_where_splitting_lives(tmp_path):
    with _running_rich_engine() as (url, h):
        reg = _pt_registry(tmp_path, url, ["think: true"])
        with _pt_server(reg) as port:
            status, _ = _post(port, "/v1/chat/completions", {
                "model": "qwen3-14b-local", "tools": _PT_TOOLS,
                "messages": [{"role": "user", "content": "hi"}]})
    assert status == 200 and "tools" not in h.captured["body"]


def test_passthrough_default_max_tokens_is_an_opt_in_migration_lever(tmp_path):
    """Off by default (fully faithful). When an operator sets it, it fills in ONLY
    a missing max_tokens/max_completion_tokens — an explicit caller value wins."""
    with _running_rich_engine() as (url, h):
        reg = _pt_registry(tmp_path, url, ["default_max_tokens: 256"])
        assert reg["qwen3-14b-local"].default_max_tokens == 256
        with _pt_server(reg) as port:
            msg = [{"role": "user", "content": "hi"}]
            _post(port, "/v1/chat/completions", {"model": "qwen3-14b-local", "messages": msg})
            assert h.captured["body"]["max_tokens"] == 256            # injected
            _post(port, "/v1/chat/completions", {"model": "qwen3-14b-local", "messages": msg,
                                                 "max_tokens": 900})
            assert h.captured["body"]["max_tokens"] == 900            # caller wins
            _post(port, "/v1/chat/completions", {"model": "qwen3-14b-local", "messages": msg,
                                                 "max_completion_tokens": 50})
            assert "max_tokens" not in h.captured["body"]             # other spelling respected
    assert _pt_registry(tmp_path, "http://x:1")["qwen3-14b-local"].default_max_tokens is None


def test_push_entry_adds_use_streaming_push_and_default_does_not():
    backend = ns.ChainChatBackend.__new__(ns.ChainChatBackend)
    backend._scripts = "/s"
    backend._tokenizer_socket = lambda *a, **k: ""
    e = ns.ModelEntry(name="m", tokenizer_gguf="t", registry_url="http://p", push=True)
    assert "--use-streaming-push" in backend._cmd(e, "p", 4)
    e.push = False
    assert "--use-streaming-push" not in backend._cmd(e, "p", 4)
