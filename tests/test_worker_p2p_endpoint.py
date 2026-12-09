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
        peer_resolver=types.SimpleNamespace(expected_spki=lambda a: "ab" * 32 if a == "p2p:12D3KooWNext" else None),
        refuse_unpinned_peers=False, _spki_unpinned_refusals=0, _spki_mismatch_refusals=0, _spki_probe_failures=0)
    assert worker.WorkerServicer._open_outbound_channel(servicer, "p2p:12D3KooWNext") == "channel"
    assert calls["fwd"] == ("12D3KooWNext", "/run/user/1000/nakshatra/p2p.sock")
    assert calls["pinned"] == ("127.0.0.1:40123", "ab" * 32)
    with pytest.raises(worker._wtls.PinError):
        worker.WorkerServicer._open_outbound_channel(servicer, "p2p:12D3KooWUnpinned")
