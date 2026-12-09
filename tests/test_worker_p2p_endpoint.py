"""U4 C3 worker registration endpoint tests."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import worker  # noqa: E402


def test_worker_omits_endpoint_without_release_peer_id():
    assert worker.activation_endpoint_from_env({}) is None


def test_worker_registers_activation_endpoint_from_release_peer_id():
    peer_id = "12D3KooReleaseDerivedPeer"
    assert worker.activation_endpoint_from_env(
        {"NAKSHATRA_P2P_PEER_ID": peer_id}) == {
            "kind": "libp2p-activation-v1",
            "peer_id": peer_id,
        }


def test_worker_refuses_line_injection_in_peer_id():
    with pytest.raises(ValueError, match="invalid"):
        worker.activation_endpoint_from_env(
            {"NAKSHATRA_P2P_PEER_ID": "peer\nFORWARD attacker"})


def test_worker_refuses_non_ascii_peer_id():
    with pytest.raises(ValueError, match="invalid"):
        worker.activation_endpoint_from_env(
            {"NAKSHATRA_P2P_PEER_ID": "12D3KooUnicodePeeré"})


def test_push_to_p2p_address_dials_own_sidecar_and_pins_the_registered_spki(monkeypatch):
    """2026-12-09: a 'p2p:<PeerId>' next hop is dialled through THIS worker's sidecar FORWARD, pinned to the SPKI the
    pillar attests for that PeerId; with no attested SPKI it refuses instead of falling through to plaintext."""
    import types
    import worker
    import client
    calls = {}
    monkeypatch.setattr(worker, "_own_p2p_socket", lambda: "/run/user/1000/nakshatra/p2p.sock")
    monkeypatch.setattr(client, "_sidecar_forward",
                        lambda pid, socket_path=None, **kw: calls.setdefault("fwd", (pid, socket_path)) and ("127.0.0.1", 40123))

    def pinned(address, expected, refuse_unpinned=True):
        calls["pinned"] = (address, expected)
        return "channel"
    monkeypatch.setattr(worker._wtls, "open_pinned_channel", pinned)
    servicer = types.SimpleNamespace(
        peer_resolver=types.SimpleNamespace(expected_spki=lambda a: "ab" * 32 if a == "p2p:12D3KooWNext" else None,
                                            is_registered_address=lambda a: a in ("p2p:12D3KooWNext", "p2p:12D3KooWUnpinned")),
        refuse_unpinned_peers=False, _spki_unpinned_refusals=0, _spki_mismatch_refusals=0, _spki_probe_failures=0)
    assert worker.WorkerServicer._open_outbound_channel(servicer, "p2p:12D3KooWNext") == "channel"
    assert calls["fwd"] == ("12D3KooWNext", "/run/user/1000/nakshatra/p2p.sock")
    assert calls["pinned"] == ("127.0.0.1:40123", "ab" * 32)
    with pytest.raises(worker._wtls.PinError):
        worker.WorkerServicer._open_outbound_channel(servicer, "p2p:12D3KooWUnpinned")


def test_unregistered_p2p_hop_is_refused_before_any_sidecar_forward_even_in_mode_a(monkeypatch):
    """Review fix 2026-12-09: with NAKSHATRA_REFUSE_UNREGISTERED_PEERS=false the push-path SSRF check is skipped, so the
    p2p branch itself must refuse an unregistered PeerId BEFORE asking the sidecar to dial it."""
    import types
    import worker
    import client
    monkeypatch.setattr(worker, "_own_p2p_socket", lambda: "/run/user/1000/nakshatra/p2p.sock")
    monkeypatch.setattr(client, "_sidecar_forward",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("FORWARD for an unregistered peer")))
    servicer = types.SimpleNamespace(
        peer_resolver=types.SimpleNamespace(expected_spki=lambda a: "ab" * 32, is_registered_address=lambda a: False),
        refuse_unpinned_peers=False, refuse_unregistered_peers=False,
        _spki_unpinned_refusals=0, _spki_mismatch_refusals=0, _spki_probe_failures=0)
    with pytest.raises(RuntimeError, match="not a registered peer endpoint"):
        worker.WorkerServicer._open_outbound_channel(servicer, "p2p:12D3KooWAttackerChosen")


def test_peer_stream_open_does_not_hold_the_peer_lock(monkeypatch):
    """Review fix 2026-12-09: a slow libp2p FORWARD must not stall other sessions' cache access."""
    import collections
    import threading
    import types
    import worker
    lock = threading.Lock()
    seen = {}

    def slow_open(address):
        seen["lock_free_during_open"] = lock.acquire(blocking=False)
        if seen["lock_free_during_open"]:
            lock.release()
        return types.SimpleNamespace(close=lambda: None, unary_unary=None)
    servicer = types.SimpleNamespace(_peer_lock=lock, _peer_streams=collections.OrderedDict(),
                                     _open_outbound_channel=slow_open, _peer_evictions=0)
    monkeypatch.setattr(worker.pb_grpc, "NakshatraStub",
                        lambda ch: types.SimpleNamespace(Inference=lambda gen: iter(())))
    worker.WorkerServicer._get_peer_stream(servicer, "p2p:12D3KooWNext", "principal")
    assert seen["lock_free_during_open"] is True
    assert ("p2p:12D3KooWNext", "principal") in servicer._peer_streams


def test_new_push_stream_is_signed_over_its_first_frame_and_verifies_as_the_pushing_worker(monkeypatch):
    """2026-12-09: outbound push carried no authorization, so an auth_required next worker refused every push
    ('malformed authorization header'). A new stream now carries the pusher's signature over its FIRST frame,
    and that frame is the push step itself."""
    import collections
    import threading
    import types
    import worker
    import nakshatra_grpc_auth as ga
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization as ser
    k = Ed25519PrivateKey.generate()
    priv = k.private_bytes(ser.Encoding.Raw, ser.PrivateFormat.Raw, ser.NoEncryption())
    pub_hex = k.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw).hex()
    seen = {}

    def fake_inference(gen, metadata=None):
        seen["metadata"] = metadata
        seen["first"] = next(gen)
        return iter(())
    monkeypatch.setattr(worker.pb_grpc, "NakshatraStub", lambda ch: types.SimpleNamespace(Inference=fake_inference))
    servicer = types.SimpleNamespace(
        _peer_lock=threading.Lock(), _peer_streams=collections.OrderedDict(), _peer_evictions=0,
        _open_outbound_channel=lambda a: types.SimpleNamespace(close=lambda: None),
        worker_priv=priv, node_id="bw-q4a")
    servicer._peer_push_auth_metadata = lambda st: worker.WorkerServicer._peer_push_auth_metadata(servicer, st)
    step = worker.pb.InferenceStep(session_id="s1", step_id="1", pushed=True)
    worker.WorkerServicer._get_peer_stream(servicer, "p2p:12D3KooWNext", "principal", first_step=step)
    assert seen["first"] == step
    header = dict(seen["metadata"])["authorization"]
    keyid = ga.verify_grpc_call("/nakshatra.Nakshatra/Inference", header, step.SerializeToString(),
                                pubkey_resolver=lambda kid: pub_hex if kid == "bw-q4a" else None, is_streaming=True)
    assert keyid == "bw-q4a"
    # a second push on the cached stream is enqueued, not re-signed
    step2 = worker.pb.InferenceStep(session_id="s1", step_id="2", pushed=True)
    q, _ = worker.WorkerServicer._get_peer_stream(servicer, "p2p:12D3KooWNext", "principal", first_step=step2)
    assert q.get_nowait() == step2


def test_push_auth_metadata_is_none_without_an_identity():
    import types
    import worker
    s = types.SimpleNamespace(worker_priv=None, node_id="x")
    assert worker.WorkerServicer._peer_push_auth_metadata(s, worker.pb.InferenceStep()) is None
    s = types.SimpleNamespace(worker_priv=b"\0" * 32, node_id="")
    assert worker.WorkerServicer._peer_push_auth_metadata(s, worker.pb.InferenceStep()) is None


def test_downstream_session_id_separates_clients_that_reuse_a_session_id():
    """Review 2026-12-09: a signed push binds the downstream session to the PUSHER's keyid, so two clients using
    session_id 's1' must not share one downstream KV session."""
    import worker
    d = worker.WorkerServicer._downstream_session_id
    a, b = d(("clientA", "s1"), "s1"), d(("clientB", "s1"), "s1")
    assert a != b and a.startswith("push-") and len(a.encode()) <= 256
    assert d(("clientA", "s1"), "s1") == a                 # stable across steps of one session
    assert d("s1", "s1") == "s1"                           # Mode A: unchanged
