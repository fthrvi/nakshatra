"""An arch that cannot roll back its KV (qwen4exp: recurrent state) must neither ADVERTISE nor SERVE
speculative decode, EAGLE or verify-all-logits — cleanly, so the client degrades to plain decode.
Also: the arch is read from the slice's own GGUF header, and a wide (4x2048) boundary hidden flows through
the existing size checks because the daemon's INFO reports that width. No GPU / subprocess / ~/.nakshatra."""
import struct
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import arch_caps
import worker
import nakshatra_pb2 as pb
from test_worker_eagle_sleep_rpc import FakeDaemon, FakeCtx

ROLLBACK = {"speculative", "eagle_hidden", "stream_spec"}


def _servicer(daemon, arch, mode="first"):
    return worker.WorkerServicer(daemon=daemon, mode=mode, layer_start=0, layer_end=20,
                                 model_id="qwen4-35b-a3b-q4", arch=arch)


def _gguf_header(path, arch, extra_before=True):
    """Minimal GGUF header: magic, v3, 0 tensors, KVs [(a uint32), (array of strings), architecture]."""
    def s(x): b = x.encode(); return struct.pack("<Q", len(b)) + b
    kvs = b""
    if extra_before:
        kvs += s("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", 32)            # uint32
        kvs += s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + s("a") + s("bb")
        kvs += s("x.f") + struct.pack("<I", 6) + struct.pack("<f", 1.5)
    kvs += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    n_kv = 4 if extra_before else 1
    Path(path).write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, n_kv) + kvs)


def test_read_gguf_arch_walks_past_other_kvs(tmp_path):
    p = tmp_path / "s.gguf"
    _gguf_header(p, "qwen4exp")
    assert arch_caps.read_gguf_arch(p) == "qwen4exp"
    _gguf_header(p, "qwen3moe", extra_before=False)
    assert arch_caps.read_gguf_arch(p) == "qwen3moe"


def test_read_gguf_arch_unreadable_is_none(tmp_path):
    (tmp_path / "bad.gguf").write_bytes(b"not a gguf at all")
    assert arch_caps.read_gguf_arch(tmp_path / "bad.gguf") is None
    assert arch_caps.read_gguf_arch(tmp_path / "missing.gguf") is None


def test_info_drops_rollback_caps_only_for_qwen4exp():
    d = FakeDaemon(n_embd=8192)
    q4 = set(_servicer(d, "qwen4exp").Info(pb.InfoRequest(), FakeCtx()).protocol_capabilities)
    old = set(_servicer(d, "qwen3moe").Info(pb.InfoRequest(), FakeCtx()).protocol_capabilities)
    unknown = set(_servicer(d, None).Info(pb.InfoRequest(), FakeCtx()).protocol_capabilities)
    assert not (q4 & ROLLBACK)
    assert ROLLBACK <= old and ROLLBACK <= unknown          # legacy behaviour untouched
    assert q4 == old - ROLLBACK                              # nothing else changed
    assert {"streaming", "sleep_wake", "recovery_replay"} <= q4


def test_info_reports_the_wide_boundary_width():
    resp = _servicer(FakeDaemon(n_embd=8192), "qwen4exp").Info(pb.InfoRequest(), FakeCtx())
    assert resp.hidden_size == 8192


def test_eagle_and_all_logits_refused_without_touching_the_daemon():
    d = FakeDaemon(n_embd=8192)
    s = _servicer(d, "qwen4exp")
    ids = struct.pack("<3i", 1, 2, 3)
    for kw in ({"eagle_hidden": True}, {"all_logits": True}):
        r = s.Forward(pb.ForwardRequest(hidden_in=ids, batch=1, n_tokens=3, has_token_ids=True, **kw), FakeCtx())
        assert d.calls == [] and len(r.hidden_out) == 0


def test_truncate_kv_is_failed_precondition_not_internal():
    import grpc
    d = FakeDaemon(n_embd=8192)
    ctx = FakeCtx()
    _servicer(d, "qwen4exp").TruncateKV(pb.TruncateRequest(session_id="s", n_keep=2), ctx)
    assert ctx.code == grpc.StatusCode.FAILED_PRECONDITION
    assert all(c[0] != worker.CMD_KV_TRUNCATE for c in d.calls)


def test_plain_forward_still_works_with_wide_hidden():
    d = FakeDaemon(n_embd=8192)
    d.call = lambda cmd, n, payload, start_pos=0, flags=0: (0, struct.pack("<I", 0) + b"\0" * (n * 8192 * 4))
    s = _servicer(d, "qwen4exp", mode="first")
    r = s.Forward(pb.ForwardRequest(hidden_in=struct.pack("<2i", 5, 6), batch=1, n_tokens=2,
                                    has_token_ids=True), FakeCtx())
    assert len(r.hidden_out) == 2 * 8192 * 4
