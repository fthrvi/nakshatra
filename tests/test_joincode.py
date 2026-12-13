import pytest
from joincode import encode_join, decode_join


class TestJoinCode:
    def test_round_trip_full(self):
        coordinator = "https://example.com"
        token = "secret-token-123"
        relay = "https://relay.example.com"
        expires_at = 9999999999

        code = encode_join(coordinator, token, relay=relay, expires_at=expires_at)
        result = decode_join(code, now=1000000000)

        assert result["coordinator"] == coordinator
        assert result["token"] == token
        assert result["relay"] == relay
        assert result["expires_at"] == expires_at

    def test_round_trip_minimal(self):
        coordinator = "https://example.com"
        token = "secret-token-123"

        code = encode_join(coordinator, token)
        result = decode_join(code, now=1000000000)

        assert result["coordinator"] == coordinator
        assert result["token"] == token
        assert result["relay"] == ""
        assert result["expires_at"] == 0

    def test_expired_code_raises(self):
        coordinator = "https://example.com"
        token = "secret-token-123"
        expires_at = 2000000000

        code = encode_join(coordinator, token, expires_at=expires_at)

        with pytest.raises(ValueError) as exc_info:
            decode_join(code, now=3000000000)

        assert "expired" in str(exc_info.value).lower()

    def test_valid_before_expiry(self):
        coordinator = "https://example.com"
        token = "secret-token-123"
        expires_at = 3000000000

        code = encode_join(coordinator, token, expires_at=expires_at)

        result = decode_join(code, now=2000000000)

        assert result["coordinator"] == coordinator
        assert result["token"] == token
        assert result["expires_at"] == expires_at

    def test_missing_c_raises(self):
        coordinator = "https://example.com"
        token = "secret-token-123"
        relay = "https://relay.example.com"
        expires_at = 9999999999

        code = encode_join(coordinator, token, relay=relay, expires_at=expires_at)
        # Manually remove 'c' from the encoded code by decoding, modifying, re-encoding
        import base64
        import json

        # Decode the code
        padding = 4 - (len(code) % 4)
        if padding != 4:
            code += "=" * padding
        decoded = base64.urlsafe_b64decode(code)
        data = json.loads(decoded.decode("utf-8"))
        del data["c"]
        modified_payload = json.dumps(data, separators=(",", ":"))
        modified_code = base64.urlsafe_b64encode(modified_payload.encode("utf-8")).decode("ascii").rstrip("=")

        with pytest.raises(ValueError) as exc_info:
            decode_join(modified_code, now=1000000000)

        assert "coordinator" in str(exc_info.value).lower()

    def test_missing_t_raises(self):
        coordinator = "https://example.com"
        token = "secret-token-123"
        relay = "https://relay.example.com"
        expires_at = 9999999999

        code = encode_join(coordinator, token, relay=relay, expires_at=expires_at)
        # Manually remove 't' from the encoded code
        import base64
        import json

        # Decode the code
        padding = 4 - (len(code) % 4)
        if padding != 4:
            code += "=" * padding
        decoded = base64.urlsafe_b64decode(code)
        data = json.loads(decoded.decode("utf-8"))
        del data["t"]
        modified_payload = json.dumps(data, separators=(",", ":"))
        modified_code = base64.urlsafe_b64encode(modified_payload.encode("utf-8")).decode("ascii").rstrip("=")

        with pytest.raises(ValueError) as exc_info:
            decode_join(modified_code, now=1000000000)

        assert "token" in str(exc_info.value).lower()

    def test_empty_t_raises(self):
        coordinator = "https://example.com"
        token = ""

        code = encode_join(coordinator, token)
        with pytest.raises(ValueError) as exc_info:
            decode_join(code, now=1000000000)

        assert "token" in str(exc_info.value).lower()

    def test_non_url_coordinator_raises(self):
        coordinator = "ftp://example.com"
        token = "secret-token-123"

        code = encode_join(coordinator, token)
        with pytest.raises(ValueError) as exc_info:
            decode_join(code, now=1000000000)

        assert "http" in str(exc_info.value).lower()

    def test_malformed_base64_raises(self):
        with pytest.raises(ValueError) as exc_info:
            decode_join("!!!invalid_base64!!!", now=1000000000)

        assert "base64" in str(exc_info.value).lower() or "invalid" in str(exc_info.value).lower()

    def test_base64_of_json_array_raises(self):
        import base64
        import json

        arr = ["not", "an", "object"]
        payload = json.dumps(arr, separators=(",", ":"))
        code = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("ascii").rstrip("=")

        with pytest.raises(ValueError) as exc_info:
            decode_join(code, now=1000000000)

        assert "object" in str(exc_info.value).lower()

    def test_unknown_key_raises(self):
        coordinator = "https://example.com"
        token = "secret-token-123"

        code = encode_join(coordinator, token)
        # Manually add an unknown key
        import base64
        import json

        # Decode the code
        padding = 4 - (len(code) % 4)
        if padding != 4:
            code += "=" * padding
        decoded = base64.urlsafe_b64decode(code)
        data = json.loads(decoded.decode("utf-8"))
        data["unknown"] = "value"
        modified_payload = json.dumps(data, separators=(",", ":"))
        modified_code = base64.urlsafe_b64encode(modified_payload.encode("utf-8")).decode("ascii").rstrip("=")

        with pytest.raises(ValueError) as exc_info:
            decode_join(modified_code, now=1000000000)

        assert "unknown" in str(exc_info.value).lower()

    def test_token_not_in_error_messages(self):
        coordinator = "https://example.com"
        token = "secret-token-123"

        # Test various error conditions and ensure token is not in error messages
        test_cases = [
            # Empty token
            lambda: encode_join(coordinator, ""),
            # Malformed base64
            lambda: decode_join("!!!invalid_base64!!!", now=1000000000),
            # JSON array instead of object
            lambda: (
                __import__("base64").urlsafe_b64encode(
                    __import__("json").dumps(["not", "an", "object"], separators=(",", ":")).encode("utf-8")
                ).decode("ascii").rstrip("=")
            ),
            # Unknown key
            lambda: (
                __import__("base64").urlsafe_b64encode(
                    __import__("json").dumps(
                        {"c": coordinator, "t": token, "unknown": "value"}, separators=(",", ":")
                    ).encode("utf-8")
                ).decode("ascii").rstrip("=")
            ),
        ]

        for i, test_case in enumerate(test_cases):
            try:
                result = test_case()
                if isinstance(result, str):
                    decode_join(result, now=1000000000)
            except ValueError as e:
                error_msg = str(e)
                assert token not in error_msg, f"Token found in error message for test case {i}: {error_msg}"
            except Exception:
                # Some test cases may raise other exceptions, which is fine
                pass

        # Test expired code
        code = encode_join(coordinator, token, expires_at=2000000000)
        try:
            decode_join(code, now=3000000000)
        except ValueError as e:
            assert token not in str(e), f"Token found in error message for expired code: {str(e)}"

        # Test non-URL coordinator
        code = encode_join("ftp://example.com", token)
        try:
            decode_join(code, now=1000000000)
        except ValueError as e:
            assert token not in str(e), f"Token found in error message for non-URL coordinator: {str(e)}"

# ── signed network invites ──
import base64 as _b64
import json as _json
import threading as _th

from cryptography.hazmat.primitives.asymmetric import ed25519 as _ed

from joincode import _canon, encode_invite, decode_invite, InviteBook, INVITE_PREFIX  # noqa: E402
from joincode import (ADDRESS_PREFIX, address_pub, address_rendezvous, decode_address,
                      encode_address)  # noqa: E402

_NODE = "ab" * 32
_PEERS = [{"node": "cd" * 32, "addrs": ["203.0.113.5:4433"]}]


def _person():
    k = _ed.Ed25519PrivateKey.generate()
    return k, k.public_key().public_bytes_raw().hex()


def _reencode(inv):
    return INVITE_PREFIX + _b64.urlsafe_b64encode(_json.dumps(inv, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")


class TestSignedInvite:
    def test_round_trip(self):
        k, pub = _person()
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, ttl_s=60, now=1000), now=1010)
        assert inv["inviter"] == pub and inv["peers"] == _PEERS and inv["inviter_node"] == _NODE
        assert "kind" not in inv and inv.get("kind", "contact") == "contact"  # pre-U4 shape stays valid

    def test_worker_round_trip_and_fields_are_signed(self):
        k, _ = _person()
        worker = {"redeem": "https://onboard.example/base", "code": "one-time", "tier": "known"}
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, kind="worker", worker=worker, now=1000), now=1001)
        assert inv["kind"] == "worker" and inv["worker"] == worker
        inv["worker"]["tier"] = "trusted"
        with pytest.raises(ValueError, match="signature does not verify"):
            decode_invite(_reencode(inv), now=1001)

    def test_consumer_round_trip_and_starter_is_signed(self):
        k, _ = _person()
        consumer = {"redeem": "https://onboard.example/base", "code": "one-time",
                    "tier": "known", "starter": 1234}
        inv = decode_invite(encode_invite(
            k, _NODE, _PEERS, kind="consumer", consumer=consumer, now=1000), now=1001)
        assert inv["kind"] == "consumer" and inv["consumer"] == consumer
        inv["consumer"]["starter"] += 1
        with pytest.raises(ValueError, match="signature does not verify"):
            decode_invite(_reencode(inv), now=1001)

    @pytest.mark.parametrize("consumer,reason", [
        (None, "details"),
        ({"redeem": "file:///tmp/x", "code": "c", "tier": "known", "starter": 0}, "http"),
        ({"redeem": "https://x", "code": "c", "tier": "self", "starter": 0}, "tier"),
        ({"redeem": "https://x", "code": "c", "tier": "known", "starter": -1}, "starter"),
        ({"redeem": "https://x", "code": "c", "tier": "known", "starter": True}, "starter"),
    ])
    def test_consumer_shape_is_strict(self, consumer, reason):
        k, _ = _person()
        with pytest.raises(ValueError, match=reason):
            encode_invite(k, _NODE, _PEERS, kind="consumer", consumer=consumer, now=1000)

    @pytest.mark.parametrize("kind,worker,reason", [
        ("device", None, "kind"),
        ("contact", {"redeem": "https://x", "code": "c", "tier": "known"}, "must not"),
        ("worker", None, "details"),
        ("worker", {"redeem": "file:///tmp/x", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "http:///missing-host", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "http://host:bad", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "http://host:0", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "http://host:65536", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "http://host:", "code": "c", "tier": "known"}, "http"),
        ("worker", {"redeem": "https://x", "code": "", "tier": "known"}, "code"),
        ("worker", {"redeem": "https://x", "code": "x" * 65, "tier": "known"}, "code"),
        ("worker", {"redeem": "https://x", "code": "c", "tier": "self"}, "tier"),
    ])
    def test_worker_shape_is_strict(self, kind, worker, reason):
        k, _ = _person()
        with pytest.raises(ValueError, match=reason):
            encode_invite(k, _NODE, _PEERS, kind=kind, worker=worker, now=1000)

    def test_signed_contact_cannot_carry_explicit_null_worker_details(self):
        k, _ = _person()
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        inv["worker"] = None
        inv["sig"] = {"alg": "Ed25519", "keyid": inv["inviter"][:16],
                      "value": _b64.b64encode(k.sign(_canon(inv))).decode()}
        with pytest.raises(ValueError, match="must not contain worker details"):
            decode_invite(_reencode(inv), now=1001)

    def test_tampered_peer_address_breaks_signature(self):
        k, _ = _person()
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        inv["peers"] = [{"node": "cd" * 32, "addrs": ["198.51.100.66:4433"]}]   # redirect the newcomer
        with pytest.raises(ValueError, match="signature does not verify"):
            decode_invite(_reencode(inv), now=1001)

    def test_expired_and_untrusted_inviter(self):
        k, pub = _person()
        code = encode_invite(k, _NODE, _PEERS, ttl_s=60, now=1000)
        with pytest.raises(ValueError, match="expired"):
            decode_invite(code, now=1060)
        with pytest.raises(ValueError, match="does not trust"):
            decode_invite(code, now=1001, trusted_inviters={"ef" * 32})
        assert decode_invite(code, now=1001, trusted_inviters={pub})

    def test_rejects_unknown_fields_bad_peers_and_legacy_codes(self):
        k, _ = _person()
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        with pytest.raises(ValueError, match="unknown fields"):
            decode_invite(_reencode(dict(inv, admin=True)), now=1001)
        with pytest.raises(ValueError, match="1-16 peers"):
            encode_and_decode_empty = encode_invite(k, _NODE, [], now=1000)
            decode_invite(encode_and_decode_empty, now=1001)
        with pytest.raises(ValueError, match="not a network invite"):
            decode_invite(encode_join("https://example.com", "tok"), now=1001)

    def test_legacy_join_code_still_decodes(self):
        assert decode_join(encode_join("https://example.com", "tok"), now=1)["token"] == "tok"

    def test_single_use_under_concurrency(self, tmp_path):
        k, _ = _person()
        inv = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        book = InviteBook(tmp_path / "invites.sqlite")
        wins = []
        ts = [_th.Thread(target=lambda i=i: wins.append(book.consume(inv, f"{i:064x}"))) for i in range(10)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert wins.count(True) == 1 and wins.count(False) == 9


    def test_invite_carries_a_one_time_key(self):
        from joincode import invite_pub, invite_rendezvous
        k, _ = _person()
        a = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        b = decode_invite(encode_invite(k, _NODE, _PEERS, now=1000), now=1001)
        assert len(a["ik"]) == 64 and a["ik"] != b["ik"]
        assert len(invite_pub(a)) == 64 and len(invite_rendezvous(a)) == 16
        assert invite_rendezvous(a) != invite_rendezvous(b)


class TestRequestAddress:
    release = {"url": "https://releases.example", "channel": "canary",
               "pubkey": "ef" * 32, "version": "1.2.3"}

    def test_round_trip_is_signed_canonical_and_publicly_dialable(self):
        key, pub = _person()
        code = encode_address(key, _NODE, _PEERS, days=90, now=1000,
                              from_name="the operator", release=self.release)
        address = decode_address(code, now=1001)
        assert code.startswith(ADDRESS_PREFIX)
        assert address["kind"] == "address" and address["inviter"] == pub
        assert address["from_name"] == "the operator" and address["release"] == self.release
        assert len(address["aid"]) == 32 and len(address["ik"]) == 64
        assert len(address_pub(address)) == 64 and len(address_rendezvous(address)) == 16

    def test_tamper_expiry_and_lifetime_limit(self):
        key, _ = _person()
        code = encode_address(key, _NODE, _PEERS, days=90, now=1000, release=self.release)
        address = decode_address(code, now=1001)
        address["aid"] = "ab" * 16
        forged = ADDRESS_PREFIX + _b64.urlsafe_b64encode(
            _json.dumps(address, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")
        with pytest.raises(ValueError, match="signature"):
            decode_address(forged, now=1001)
        with pytest.raises(ValueError, match="expired"):
            decode_address(code, now=1000 + 90 * 86400)
        with pytest.raises(ValueError, match="1-365"):
            encode_address(key, _NODE, _PEERS, days=366, now=1000, release=self.release)

    @pytest.mark.parametrize("changes", [
        {"url": "https://releases.example/x;curl evil"},
        {"channel": "canary;curl"},
        {"version": "1.2.3' && evil"},
    ])
    def test_release_coordinates_are_safe_for_the_pinned_install_line(self, changes):
        key, _ = _person()
        release = dict(self.release, **changes)
        with pytest.raises(ValueError, match="release"):
            encode_address(key, _NODE, _PEERS, now=1000, release=release)

    def test_invite_and_address_kinds_never_cross_decode(self):
        key, _ = _person()
        invite = encode_invite(key, _NODE, _PEERS, now=1000)
        address = encode_address(key, _NODE, _PEERS, now=1000, release=self.release)
        with pytest.raises(ValueError, match="not a network invite"):
            decode_invite(address, now=1001)
        with pytest.raises(ValueError, match="not a Nakshatra request address"):
            decode_address(invite, now=1001)

    def test_noncanonical_json_is_refused_even_with_a_valid_signature(self):
        key, _ = _person()
        address = decode_address(
            encode_address(key, _NODE, _PEERS, now=1000, release=self.release), now=1001)
        raw = _json.dumps(address, indent=1).encode()
        code = ADDRESS_PREFIX + _b64.urlsafe_b64encode(raw).decode().rstrip("=")
        with pytest.raises(ValueError, match="canonical"):
            decode_address(code, now=1001)
