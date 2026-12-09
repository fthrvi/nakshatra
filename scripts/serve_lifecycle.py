"""serve_lifecycle.py — scale-to-zero for the worker chain behind nakshatra_serve.

The principle: **compute is summoned, not squatted.** A worker holds a GPU only
while it's serving an active session. When the chain goes idle past an
ownership-aware grace window, it's torn down and the (often borrowed) machine
returns to its owner. On the next request the chain is re-summoned (cold-start).

This is the L4/serve-side bridge to the eventual L3 (Sthambha) compute-lease
manager: the *policy* (idle grace, ownership-aware) and the *mechanism* (the
`ChainController` actions) live behind a small interface so the destination — the
pillar leasing + reaping chains across the whole mesh — can swap the controller
without touching the serve. Today the controller is local systemd units; tomorrow
it's the pillar summoning remote workers.

Wiring (env on the serve; absent ⇒ feature OFF, legacy always-on behaviour):
  NAKSHATRA_LIFECYCLE_UNITS        space-sep systemd --user units to start/stop
                                   (e.g. "nakshatra-unconscious-worker@a nakshatra-unconscious-worker@b")
  NAKSHATRA_LIFECYCLE_PROBES       space-sep host:port readiness probes (the worker
                                   gRPC ports; LISTEN ⇒ daemon loaded + ready)
  NAKSHATRA_LIFECYCLE_IDLE_GRACE_S idle seconds before reaping (default 600 on a
                                   dedicated box; set SHORT — ~90 — for borrowed nodes)
  NAKSHATRA_LIFECYCLE_START_TIMEOUT_S  max wait for cold-start readiness (default 90)
  NAKSHATRA_PACKAGE_TRUSTED_PUBKEY operator-pinned Ed25519 signer for remote
                                   roster package manifests (required remotely)
"""
from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import threading
import time
from typing import Callable, Optional


# ── pluggable mechanism: start/stop/probe the chain ──────────────────
class ChainController:
    """The actions the lifecycle drives. Local-systemd impl here; a future
    Sthambha impl summons/reaps REMOTE workers via the pillar with the same
    surface."""

    def start(self) -> None:        # bring the chain up
        raise NotImplementedError

    def stop(self) -> None:         # tear the chain down (free the GPU)
        raise NotImplementedError

    def is_ready(self) -> bool:     # are all workers serving?
        raise NotImplementedError


class SystemdLocalController(ChainController):
    """Start/stop local `systemctl --user` units; readiness = the worker gRPC
    ports accept a TCP connection (worker.py listens only after its daemon has
    loaded the model)."""

    def __init__(self, units: list[str], probes: list[tuple[str, int]],
                 log: Callable[[str], None] = print):
        self.units = units
        self.probes = probes
        self._log = log

    def _systemctl(self, *args: str) -> int:
        return subprocess.run(["systemctl", "--user", *args],
                              capture_output=True).returncode

    def start(self) -> None:
        for u in self.units:
            self._systemctl("start", u)

    def stop(self) -> None:
        for u in self.units:
            self._systemctl("stop", u)

    def is_ready(self) -> bool:
        for host, port in self.probes:
            try:
                with socket.create_connection((host, port), timeout=2):
                    pass
            except OSError:
                return False
        return True


from dataclasses import dataclass, field  # noqa: E402


class ChainRefused(RuntimeError):
    """A node declined to start its worker (its launch command exited non-zero and the worker is `launch_must_succeed`).
    The lifecycle fails the request at once and returns anything already started, instead of waiting out the start timeout.
    Also raised, BEFORE anything is started, when Sthambha refuses the chain's lease because a node is held by another workload
    (a mesh_compute GPU job): two GPU workloads on one card is what hard-crashed blackwell on 2026-09-29."""


@dataclass
class RemoteWorker:
    """One worker on a REMOTE node, summoned/reaped over SSH. `launch` is the full
    detached command to start it (it should `nohup … &`); `probe` is the
    host:port to TCP-check for readiness; `stop_match` is the `pkill -f` pattern
    that tears it down. This is the borrowed-machine member of a chain — it runs
    ONLY while a session is active, then the node returns to its owner."""
    name: str
    ssh: str                      # user@host (Tailscale ok)
    launch: str                   # remote shell command (must self-detach)
    probe: tuple                  # (host, port) reachable from the orchestrator
    stop_match: str               # pkill -f pattern
    stop: str = ""                # optional explicit remote stop command; empty = the `pkill -f stop_match` default
    probe_grpc: bool = False      # readiness = a gRPC Info() answers, not just a TCP accept (see _grpc_info_ok)
    launch_must_succeed: bool = False  # a NON-ZERO exit from `launch` means "refused" (e.g. the node's VRAM guard): fail the summon fast
    probe_peer_id: str = ""       # readiness over NAKSHATRA'S OWN PATH: FORWARD to this libp2p PeerId via the local sidecar, then
                                  # gRPC Info() - for a worker that listens on loopback only and is reachable solely through
                                  # its sidecar (an external node off the mesh). Replaces `probe` when set.


def _grpc_info_ok(host: str, port: int, timeout: float = 3.0) -> bool:
    """True iff a real gRPC worker is SERVING and READY at host:port: its Info() answers. Nothing weaker counts.

    A TCP accept is not readiness (blackwell's Windows portproxy accepts on 10.42.0.7:5562 whether or not the WSL worker behind it
    exists). A completed TLS handshake is not readiness either: a worker binds its port BEFORE it registers with the pillar and
    fills its peer-key cache, so the first authenticated request died while the handshake had long succeeded. The worker withholds
    Info (UNAVAILABLE, "worker starting: <why>") until it can actually authenticate callers, so only a real answer proves it:
      * plaintext Info() (Mode A workers; Info is exempt from worker auth), else
      * Info() over TLS, pinning the cert the server just presented (workers registered with a pillar serve TLS by default).
    Certificate identity is deliberately NOT checked - this is liveness; the client pins SPKI itself. There is NO "TLS handshake
    is good enough" fallback: it silently reverted to the bug this probe exists to prevent for any Info failure (timeout, missing
    stubs, a busy executor). The client dials with target name `nakshatra.local`, so a cert the probe cannot Info() against
    is one the client could not use either."""
    try:
        import grpc
        import nakshatra_pb2 as pb
        import nakshatra_pb2_grpc as pbg
        with grpc.insecure_channel(f"{host}:{port}") as channel:
            pbg.NakshatraStub(channel).Info(pb.InfoRequest(), timeout=timeout)
        return True
    except Exception:
        pass
    try:
        import ssl
        import grpc
        import nakshatra_pb2 as pb
        import nakshatra_pb2_grpc as pbg
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        ctx.set_alpn_protocols(["h2"])
        with socket.create_connection((host, port), timeout=timeout) as raw, \
                ctx.wrap_socket(raw, server_hostname=host) as tls:
            if tls.selected_alpn_protocol() != "h2":
                return False
            der = tls.getpeercert(binary_form=True)
        pem = ssl.DER_cert_to_PEM_cert(der).encode()
        creds = grpc.ssl_channel_credentials(root_certificates=pem)
        with grpc.secure_channel(f"{host}:{port}", creds,
                                 options=[("grpc.ssl_target_name_override", "nakshatra.local")]) as channel:
            pbg.NakshatraStub(channel).Info(pb.InfoRequest(), timeout=timeout)
        return True
    except Exception:
        return False


def _p2p_info_ok(peer_id: str) -> bool:
    """True iff the worker behind libp2p PeerId `peer_id` answers gRPC Info() through the local sidecar's FORWARD -
    the same path the client will dial, so "ready" means reachable over Nakshatra, not over some other network."""
    try:
        from client import _sidecar_forward
        host, port = _sidecar_forward(peer_id)
    except Exception:
        return False
    return _grpc_info_ok(host, port, timeout=5.0)


class RemoteSshController(ChainController):
    """Summon/reap a set of REMOTE workers over SSH — the multi-machine arm of
    scale-to-zero. Same surface as the local controller, so the same
    `ChainLifecycle` policy governs it. This is the seam the L3 (Sthambha) lease
    manager replaces with pillar-summoned workers; until then the serve drives it
    directly. Ownership-aware grace is set on the ChainLifecycle, not here."""

    def __init__(self, workers: "list[RemoteWorker]",
                 ssh_opts: str = "-o BatchMode=yes -o StrictHostKeyChecking=accept-new "
                                 "-o ConnectTimeout=8",
                 log: Callable[[str], None] = print):
        self.workers = workers
        self.ssh_opts = ssh_opts
        self._log = log

    def _ssh(self, uh: str, remote_cmd: str, timeout: float = 30.0) -> int:
        return subprocess.run(
            ["ssh", *self.ssh_opts.split(), uh, remote_cmd],
            capture_output=True, timeout=timeout).returncode

    def start(self) -> None:
        for w in self.workers:
            self._log(f"[lifecycle] summon remote {w.name} on {w.ssh}")
            try:
                rc = self._ssh(w.ssh, w.launch)
            except Exception as e:        # pragma: no cover - network
                self._log(f"[lifecycle] summon {w.name} failed: {e}")
                continue
            if rc != 0 and w.launch_must_succeed:
                # Do not go on to launch the REST of the chain around a stage that will never come up.
                self._log(f"[lifecycle] {w.name} on {w.ssh} refused to start (launch exit {rc})")
                raise ChainRefused(f"{w.name} on {w.ssh} refused to start (launch exit {rc}) - "
                                   f"e.g. another model holds its GPU; not summoning the rest of the chain")

    def stop(self) -> None:
        for w in self.workers:
            self._log(f"[lifecycle] reap remote {w.name} on {w.ssh} "
                      f"(returning the borrowed machine)")
            try:
                self._ssh(w.ssh, w.stop or (f"pkill -f '{w.stop_match}' 2>/dev/null; "
                                            f"pkill -f llama-nakshatra-worker 2>/dev/null; true"))
            except Exception as e:        # pragma: no cover - network
                self._log(f"[lifecycle] reap {w.name} failed: {e}")

    def is_ready(self) -> bool:
        for w in self.workers:
            if w.probe_peer_id:
                if not _p2p_info_ok(w.probe_peer_id):
                    return False
                continue
            host, port = w.probe
            if w.probe_grpc:
                if not _grpc_info_ok(host, port):
                    return False
                continue
            try:
                with socket.create_connection((host, port), timeout=3):
                    pass
            except OSError:
                return False
        return True


class CompositeController(ChainController):
    """A chain spread across local + remote nodes: start/stop every member,
    ready iff ALL are ready. Lets one ChainLifecycle govern a mixed-ownership
    chain (e.g. this box `[0,10)` local + 3 lab Macs remote)."""

    def __init__(self, controllers: "list[ChainController]"):
        self.controllers = controllers

    def start(self) -> None:
        for c in self.controllers:
            c.start()

    def stop(self) -> None:
        for c in self.controllers:
            c.stop()

    def is_ready(self) -> bool:
        return all(c.is_ready() for c in self.controllers)


@dataclass
class RosterWorkerSpec:
    """How to summon the LOCAL workers for a from_roster model — the autonomous arm of slice 4.
    Instead of fixed pre-cut systemd units, the controller asks the planner (serve_chain) for the
    current firewall-eligible assignment and launches one `worker.py` per LOCAL slot, each
    SELF-PROVISIONING its layer slice from the content-addressed package (`--package-url`). Remote
    slots are left to the mesh/SSH controllers — this one only owns this box's workers."""
    model_id: str
    hidden_size: int
    package_location: str
    package_trusted_pubkey: str = ""
    num_layers: Optional[int] = None
    daemon_bin: str = str(__import__("pathlib").Path.home() / "llama.cpp" / "build" / "bin" / "llama-nakshatra-worker")
    python_bin: str = ""                   # which python runs worker.py (default: this interpreter)
    scripts_dir: str = ""                  # where worker.py lives (default: this file's dir)
    slice_dir: str = ""                    # self-provision dest dir (default ~/.nakshatra/slices)
    n_ctx: int = 2048
    n_gpu_layers: int = 99
    worker_env: dict = field(default_factory=dict)
    lifecycle_gate: bool = False           # opt-in: gate summon on the 3-state unconscious lifecycle
                                           # (toggle + owned-hardware presence). Off → today's behavior.


class RosterWorkerController(ChainController):
    """Summon/reap THIS box's workers for a from_roster model at the planner's assigned ranges,
    self-provisioning each slice from the package. Same ChainController surface as the others, so the
    same ChainLifecycle (scale-to-zero, reaper, optional pillar lease) governs it unchanged.

    `plan_fn` is injectable (returns the chain dict {model, workers:[{id,address,port,layer_range,
    mode}]}) so this tests without a control plane; `launch_fn(spec_dict)->Popen` is injectable so it
    tests without a GPU."""

    def __init__(self, spec: RosterWorkerSpec, *, plan_fn: Optional[Callable] = None,
                 launch_fn: Optional[Callable] = None, log: Callable[[str], None] = print):
        self.spec = spec
        self._plan_fn = plan_fn
        self._launch_fn = launch_fn
        self._log = log
        self._procs: list = []
        self._probes: "list[tuple[str, int]]" = []
        self._adopted_ports: "list[int]" = []
        self.chain_yaml: Optional[str] = None
        # Reject an unusable remote-package configuration when lifecycle is
        # assembled, before planning can launch any workers.
        self._package_trust_args()

    def _plan(self):
        if self._plan_fn is not None:
            return self._plan_fn()
        import sys as _sys
        from pathlib import Path as _P
        fab = str(_P(self.spec.scripts_dir or _P(__file__).resolve().parent) / "fabric")
        if fab not in _sys.path:
            _sys.path.insert(0, fab)
        from serve_chain import build_chain_from_roster
        import yaml as _yaml
        self.chain_yaml = build_chain_from_roster(
            self.spec.model_id, hidden_size=self.spec.hidden_size,
            num_layers=self.spec.num_layers, package_location=self.spec.package_location)
        return _yaml.safe_load(open(self.chain_yaml))

    def _default_launch(self, w: dict):
        import sys as _sys
        from pathlib import Path as _P
        scripts = self.spec.scripts_dir or str(_P(__file__).resolve().parent)
        py = self.spec.python_bin or _sys.executable
        slice_dir = _P(self.spec.slice_dir or (_P.home() / ".nakshatra" / "slices"))
        slice_dir.mkdir(parents=True, exist_ok=True)
        s, e = w["layer_range"]
        dest = slice_dir / f"{self.spec.model_id}-selfprov-L{s}-{e}.gguf"
        env = {**os.environ, **(self.spec.worker_env or {})}
        cmd = [py, str(_P(scripts) / "worker.py"), "--port", str(w["port"]),
               "--sub-gguf", str(dest), "--package-url", self.spec.package_location,
               "--mode", w["mode"], "--layer-start", str(s), "--layer-end", str(e),
               "--model-id", self.spec.model_id, "--daemon-bin", self.spec.daemon_bin,
               "--n-ctx", str(self.spec.n_ctx), "--n-gpu-layers", str(self.spec.n_gpu_layers),
               "--node-id", f"roster-{w['id']}"]
        cmd.extend(self._package_trust_args())
        # start_new_session → own process group, so stop() can reap the worker AND its
        # spawned daemon (the GPU-VRAM holder) in one killpg, not orphan the daemon.
        return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env=env, start_new_session=True)

    def _package_trust_args(self) -> list[str]:
        """Validate roster package trust before any worker is launched."""
        from packaging.fetch_package import package_location_requires_trusted_key

        key = (self.spec.package_trusted_pubkey or "").strip().lower()
        if package_location_requires_trusted_key(self.spec.package_location) and not key:
            raise ChainRefused(
                "remote roster package requires an operator-pinned signing key; "
                "set NAKSHATRA_PACKAGE_TRUSTED_PUBKEY"
            )
        if not key:
            return []
        try:
            raw = bytes.fromhex(key)
        except ValueError as e:
            raise ChainRefused(
                "NAKSHATRA_PACKAGE_TRUSTED_PUBKEY must be 64 hex characters"
            ) from e
        if len(raw) != 32:
            raise ChainRefused(
                "NAKSHATRA_PACKAGE_TRUSTED_PUBKEY must be 64 hex characters"
            )
        return ["--package-trusted-pubkey", key]

    def _lifecycle_placement(self):
        """Consult the 3-state lifecycle (operator toggle + owned-hardware presence) using the SAME
        firewall (eligible_workers) and roster source as _plan — so READY ⇔ _plan will succeed.
        Writes the status JSON the hub reads. Returns a Placement."""
        import sys as _sys
        from pathlib import Path as _P
        fab = str(_P(self.spec.scripts_dir or _P(__file__).resolve().parent) / "fabric")
        if fab not in _sys.path:
            _sys.path.insert(0, fab)
        import unconscious_lifecycle as ul
        from serve_planner import standings_from_roster
        standings = standings_from_roster()
        placement = ul.decide_placement(ul.read_enabled(ul.DEFAULT_FLAG_PATH),
                                        standings, model_id=self.spec.model_id)
        min_tier = ""
        try:
            import worker_join as wj
            adm = wj._load_admission()
            min_tier = adm.model_min_tier(self.spec.model_id, adm.load_models())
        except Exception:
            pass
        try:
            ul.write_status(ul.DEFAULT_STATUS_PATH, placement,
                            model_id=self.spec.model_id, min_tier=min_tier)
        except OSError:
            pass                          # status is best-effort (e.g. /run not writable)
        return placement

    def start(self) -> None:
        if self.spec.lifecycle_gate:
            placement = self._lifecycle_placement()
            if not placement.is_ready:
                # disabled or no owned hardware present → idle gracefully, don't summon (and don't
                # let _plan's empty-eligible PermissionError crash the service).
                self._log(f"[lifecycle] unconscious {placement.state.value}: {placement.reason} "
                          f"— not summoning (stays scaled-to-zero)")
                self._probes = []
                self._adopted_ports = []
                return
        # Preflight before planning or launching so a remote package without an
        # operator trust anchor cannot leave a partially started chain behind.
        self._package_trust_args()
        chain = self._plan()
        self._probes = []
        self._adopted_ports = []          # LOCAL ports already served by a PRIOR process
        launch = self._launch_fn or self._default_launch
        for w in chain["workers"]:
            host, port = w["address"], int(w["port"])
            self._probes.append((host, port))
            if host not in ("127.0.0.1", "localhost", "0.0.0.0"):
                self._log(f"[lifecycle] {w['id']} is REMOTE ({host}:{port}) — left to the "
                          f"mesh/SSH controller, not launched locally")
                continue
            if self._port_open(host, port):
                # A worker is already serving this port — from a PREVIOUS serve process
                # (we didn't launch it, so we hold no Popen handle). Record it so stop()
                # can still reap it BY PORT; else it squats VRAM forever across restarts.
                self._adopted_ports.append(port)
                continue
            self._log(f"[lifecycle] summon roster worker {w['id']} "
                      f"layers={w['layer_range']} (self-provision from package)")
            self._procs.append(launch(w))
            if launch == self._default_launch and w is not chain["workers"][-1]:
                # `==` not `is`: bound methods aren't singletons — self._default_launch accessed
                # twice gives two distinct-identity-but-equal objects, so `is` here is ALWAYS
                # False even for the real launcher (confirmed: this exact bug shipped once and
                # silently made the whole stagger a no-op). Only the real subprocess launcher
                # spawns a GPU daemon that can race another one — an injected test launch_fn
                # spawns nothing to wait for. Skipped after the LAST worker — nothing summons
                # after it, so there's nothing left to stagger against.
                self._stagger_after_launch(w["id"])

    def _stagger_after_launch(self, worker_id: str) -> None:
        """Sleep (bounded) before summoning the NEXT worker. Two llama-nakshatra-worker daemons
        launched back-to-back have been observed to race during HIP/ROCm multi-device init and
        segfault (general protection fault in libamdhip64.so) — reproduced twice, deterministic,
        only when launched together; the same daemon loads cleanly every time run alone.

        NOT implemented as "wait for the gRPC port to open": measured live, the port opens
        (~1s) long before the daemon finishes HIP init (~5-14s) — a port-based wait returns
        almost immediately and doesn't actually serialize the part that races. A plain bounded
        sleep, sized to real observed load time, does: confirmed live with two raw daemons
        launched 8s apart under real GPU load (including a THIRD unrelated daemon already
        resident) — both reported ready, no fault, reproduced clean twice."""
        try:
            delay = float(os.environ.get("NKS_SUMMON_STAGGER_S", "") or 8.0)
        except ValueError:
            delay = 8.0
        if delay > 0:
            time.sleep(delay)

    def stop(self) -> None:
        # 1) workers WE launched: kill the whole process group (worker + its daemon child)
        for p in self._procs:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=10)
            except Exception:
                # fallback: no real process group (e.g. injected test procs) → terminate directly
                for fn in (getattr(p, "terminate", None), getattr(p, "kill", None)):
                    try:
                        if fn:
                            fn()
                    except Exception:
                        pass
        self._procs = []
        # 2) workers adopted from a prior process: reap BY PORT (frees their VRAM too)
        for port in getattr(self, "_adopted_ports", []):
            self._reap_listener(port)
        self._adopted_ports = []

    @staticmethod
    def _reap_listener(port: int) -> None:
        """Best-effort: terminate the process listening on `port` AND its children
        (the worker.py holds the gRPC port; its daemon child holds the VRAM). Used to
        reap workers a previous serve process launched, which we hold no handle to."""
        try:
            out = subprocess.run(["ss", "-tlnpH", f"sport = :{port}"],
                                 capture_output=True, text=True, timeout=5).stdout
        except Exception:
            return
        pids = set(re.findall(r"pid=(\d+)", out))
        for pid in pids:
            pid = int(pid)
            # children first (the daemon), then the listener
            try:
                kids = subprocess.run(["pgrep", "-P", str(pid)], capture_output=True,
                                      text=True, timeout=5).stdout.split()
            except Exception:
                kids = []
            for tgt in [int(k) for k in kids] + [pid]:
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.kill(tgt, sig)
                        break
                    except Exception:
                        pass

    @staticmethod
    def _port_open(host: str, port: int) -> bool:
        try:
            with socket.create_connection((host, port), timeout=2):
                return True
        except OSError:
            return False

    def is_ready(self) -> bool:
        return bool(self._probes) and all(self._port_open(h, p) for h, p in self._probes)


# ── L3: the pillar (Sthambha) as the lease authority ─────────────────
class PillarLeaseClient:
    """Consumer side of the pillar compute-lease. The pillar OWNS the lease (the
    global, multi-consumer view + the ownership-aware grace + the expiry clock);
    this client just (1) leases a model's chain, (2) RENEWS per request via the
    pure renew endpoint (no chain re-resolution → robust to transient peer-state
    blips), and (3) reads the lease state — an `expired` read is the pillar telling
    the serve to reap. So the serve reaps only when ALL consumers have gone idle
    (the politeness the serve can't see alone). Signs as a registered peer."""

    def __init__(self, pillar_url: str, model_id: str, keyid: str,
                 priv_key: bytes, log: Callable[[str], None] = print):
        self.base = pillar_url.rstrip("/")
        self.model_id = model_id
        self.keyid = keyid
        self.priv = priv_key
        self._log = log
        self.lease_id: Optional[str] = None
        # Set when the pillar EXPLICITLY refused the chain (409 + node_conflicts: another workload holds one of its nodes);
        # None otherwise. ChainLifecycle reads it to fail closed - see lease().
        self.last_refusal: Optional[dict] = None

    def _call(self, method: str, path: str, body: Optional[dict] = None,
              timeout: float = 10.0):
        import json
        import urllib.request
        import urllib.error
        import nakshatra_auth as _na
        raw = json.dumps(body).encode() if body is not None else b""
        hdr, _ = _na.build_signed_envelope(self.priv, self.keyid, method, path, raw)
        req = urllib.request.Request(
            self.base + path, data=(raw if body is not None else None),
            method=method,
            headers={"Content-Type": "application/json", "Authorization": hdr})
        try:
            pin = os.environ.get("STHAMBHA_PILLAR_SPKI_SHA256", "").strip() or None
            with _na.open_pillar_url(
                req, timeout=timeout, expected_spki_hash=pin,
            ) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except Exception:
                return e.code, {}
        except Exception as e:                       # network — fail soft
            return 0, {"error": str(e)}

    def lease(self, retries: int = 3) -> Optional[dict]:
        """Summon-or-renew the shared lease; returns the lease dict (incl.
        idle_grace_s, chain) or None. Retries a transient 409.

        Two very different failures land here and must not be conflated:
          * REFUSAL - 409 whose body carries `node_conflicts`: another workload (e.g. a mesh_compute GPU job lease) holds a node
            of this chain. Not transient, so never retried; recorded in `last_refusal` and the caller MUST NOT start the chain.
          * UNAVAILABLE - unreachable pillar (status 0), 5xx, or a plain 409 ("chain not ready", nothing online to plan from):
            None with `last_refusal` unset. Callers fail OPEN on these - inference must not depend on the Pi being up."""
        self.last_refusal = None
        for _ in range(max(1, retries)):
            st, b = self._call("POST", "/lease", {"model_id": self.model_id})
            if st == 200:
                self.lease_id = b.get("lease_id")
                return b
            if st == 409 and isinstance(b, dict) and b.get("node_conflicts"):
                self.last_refusal = {"node_conflicts": b["node_conflicts"], "error": b.get("error")}
                self._log(f"[lease] REFUSED by pillar - node(s) held by another workload: {b['node_conflicts']}")
                return None
            if st != 409:
                self._log(f"[lease] POST /lease -> {st}: {b.get('error')}")
                return None
        self._log("[lease] POST /lease kept returning 409 (chain not ready)")
        return None

    def renew(self) -> Optional[dict]:
        if not self.lease_id:
            return self.lease()
        st, b = self._call("POST", f"/lease/{self.lease_id}/renew", {})
        if st == 200:
            self.last_refusal = None
            return b
        if st in (404, 410):                         # lease gone (unknown / expired) → re-lease
            # Sthambha answers 410 for an expired/released lease (2026-09-30; it used to say 200
            # with state:"expired", which left a dead id held forever). Mid-serve this must not kill
            # in-flight generations: the caller keeps serving; only a NEW cold start honours a
            # refusal from the re-lease (ChainLifecycle._raise_if_lease_refused).
            self._log(f"[lease] lease {self.lease_id} lost (renew -> {st}); re-leasing")
            self.lease_id = None
            return self.lease()
        return None

    def is_expired(self) -> bool:
        """True iff the pillar says the lease has expired (all consumers idle) —
        i.e. it's safe/right to reap. Fail-SAFE: on a network error we say NOT
        expired (don't reap on uncertainty)."""
        if not self.lease_id:
            return False
        st, b = self._call("GET", f"/lease/{self.lease_id}")
        if st == 200:
            return b.get("state") == "expired"
        if st == 404:
            return True
        return False                                 # network blip → keep alive


# ── the policy: summon-on-demand + idle reap, request-aware ──────────
class ChainLifecycle:
    """Gates requests through the chain: summon-if-down (block until ready),
    count in-flight requests, and a background reaper that tears the chain down
    once it's been idle (no in-flight requests) past the grace window.

    Never reaps mid-request (the active counter guards it), so a long streaming
    generation can outlast the grace window safely."""

    def __init__(self, controller: ChainController, idle_grace_s: float = 600.0,
                 start_timeout_s: float = 90.0, poll_s: float = 1.0,
                 lease_client: "Optional[PillarLeaseClient]" = None,
                 warm_paths: "Optional[list[str]]" = None,
                 ensure_fn: "Optional[Callable[[], list[str]]]" = None,
                 ready_cache_s: float = 30.0,
                 log: Callable[[str], None] = print):
        self.controller = controller
        # Node-local GGUF slice files to pre-read into the page cache on summon,
        # so the worker's mmap load skips the multi-GB disk read (slice_warm.py).
        # Page cache survives reaping → re-summon stays fast. Best-effort.
        self.warm_paths = list(warm_paths or [])
        # Optional acquisition step (slice_fetch): called before warming to
        # FETCH-IF-ABSENT the model's slices (cache → mesh peer → origin) and
        # return their local paths. Makes summon = fetch-if-absent → warm → load.
        self.ensure_fn = ensure_fn
        self.idle_grace_s = idle_grace_s
        self.start_timeout_s = start_timeout_s
        self.poll_s = poll_s
        # Optional L3 authority: when set, the pillar's lease grace overrides the
        # local one and the pillar's expiry decides the reap (so we never reap
        # while ANOTHER consumer holds the lease — the global politeness view).
        self.lease_client = lease_client
        self._log = log
        self._lock = threading.Lock()
        self._active = 0                 # in-flight requests
        self._last_active = 0.0          # last begin/end (monotonic)
        self._up = False                 # our belief about chain state
        # A remote readiness probe is ~5 RTTs (about 1 s to a far node). Once the chain has answered, trust it for
        # `ready_cache_s` instead of re-probing on EVERY request; 0 disables. Cleared on reap.
        self.ready_cache_s = max(0.0, float(ready_cache_s))
        self._ready_until = 0.0
        self._summoning = False          # a cold start is in flight: concurrent requests wait for it, never launch again
        self._stop_evt = threading.Event()
        self._reaper: Optional[threading.Thread] = None

    def _raise_if_lease_refused(self) -> None:
        """Fail CLOSED only on an explicit refusal (the pillar said a node of this chain is held by another workload).
        Everything else - no lease client, pillar unreachable, 5xx, plain 409 - stays fail-OPEN (logged by the callers): the
        availability of inference must not depend on the Pi being up. Called on the cold-start path only, before anything is
        started, so an in-flight chain that loses its lease (renew 404) is never torn down by this."""
        ref = getattr(self.lease_client, "last_refusal", None) if self.lease_client is not None else None
        if ref:
            raise ChainRefused(f"Sthambha refused the lease for this chain: node(s) held by another workload "
                               f"{ref.get('node_conflicts')} - not starting")

    # request gate ----------------------------------------------------
    def begin(self) -> None:
        """Ensure the chain is up (cold-start + block until ready), then mark a
        request in-flight. Raises TimeoutError if it can't summon in time."""
        # L3: register this consumer's activity with the pillar (renew the shared
        # lease) + adopt the pillar's ownership-aware grace. Best-effort.
        if self.lease_client is not None:
            try:
                info = self.lease_client.renew()
                if info and info.get("idle_grace_s"):
                    self.idle_grace_s = float(info["idle_grace_s"])
            except Exception as e:
                self._log(f"[lease] renew failed (continuing, fail-open): {e}")
        with self._lock:
            self._active += 1
            self._last_active = time.monotonic()
            if self._up and self._chain_ready_cached():
                return
            if self._summoning:
                pass  # another request is already summoning: just wait for readiness below
            else:
                # cold start. An explicit lease refusal starts NOTHING (so no controller.stop() either).
                try:
                    self._raise_if_lease_refused()
                except ChainRefused:
                    self._active = max(0, self._active - 1)
                    raise
                if self.lease_client is not None and not getattr(self.lease_client, "lease_id", None):
                    self._log("[lifecycle] no pillar lease (pillar unreachable/not ready) - starting anyway (fail-open)")
                self._summoning = True
                try:
                    self._ensure_slices() # fetch-if-absent (cache→peer→origin) …
                    self._warm_slices()   # …then page-cache slices before the worker loads them
                    self._log("[lifecycle] chain idle/down — summoning workers…")
                    self.controller.start()
                except BaseException as e:
                    self._summoning = False
                    self._active = max(0, self._active - 1)
                    if isinstance(e, ChainRefused):
                        try:
                            self.controller.stop()  # give back whatever DID start before the refusal
                        except Exception as stop_err:  # noqa: BLE001
                            self._log(f"[lifecycle] stop after refused summon failed: {stop_err}")
                    raise
        # wait for readiness OUTSIDE the lock (cold-start can take ~10-20s)
        deadline = time.monotonic() + self.start_timeout_s
        while time.monotonic() < deadline:
            if self.controller.is_ready():
                with self._lock:
                    self._up = True
                    self._summoning = False
                    self._ready_until = time.monotonic() + self.ready_cache_s
                self._log("[lifecycle] chain ready (summoned)")
                self._lease_if_missing()
                return
            self._stop_evt.wait(self.poll_s)
        with self._lock:
            self._active = max(0, self._active - 1)
            self._summoning = False
        raise TimeoutError(
            f"chain not ready within {self.start_timeout_s}s of summon")

    def _chain_ready_cached(self) -> bool:
        """controller.is_ready(), but a positive answer is trusted for ready_cache_s (caller holds the lock)."""
        if self.ready_cache_s and time.monotonic() < self._ready_until:
            return True
        if self.controller.is_ready():
            self._ready_until = time.monotonic() + self.ready_cache_s
            return True
        self._ready_until = 0.0
        return False

    def _lease_if_missing(self) -> None:
        """begin() leases BEFORE it summons, and a cold chain answers 409 (nothing online to plan from), so the first request of a
        cold start ran with no lease and - with is_expired() False for "no lease" - could never be reaped. Now that the chain is
        up, take the lease so the pillar knows it is being consumed. Best-effort."""
        lc = self.lease_client
        if lc is None or getattr(lc, "lease_id", None):
            return
        try:
            info = lc.lease()
            if info and info.get("idle_grace_s"):
                self.idle_grace_s = float(info["idle_grace_s"])
        except Exception as e:  # noqa: BLE001
            self._log(f"[lease] post-summon lease failed (reaping falls back to the local idle clock): {e}")

    def end(self) -> None:
        with self._lock:
            self._active = max(0, self._active - 1)
            self._last_active = time.monotonic()

    # pre-warm --------------------------------------------------------
    def warm(self) -> bool:
        """Proactively summon the chain AHEAD of the first request — the
        pre-warm-on-model-select path. The holder nodes load their layer slices
        into VRAM before the user ever waits, so the cold-start cost is paid off
        the critical path. Unlike begin(), this does NOT count as an in-flight
        request: it only resets the idle clock, so the reaper still grants the
        full grace window and will reap if no real request follows. Idempotent;
        returns True iff the chain is hot."""
        if self.lease_client is not None:
            try:
                info = self.lease_client.renew()
                if info and info.get("idle_grace_s"):
                    self.idle_grace_s = float(info["idle_grace_s"])
            except Exception as e:
                self._log(f"[lease] warm renew failed (continuing, fail-open): {e}")
        with self._lock:
            self._last_active = time.monotonic()
            if self._up and self._chain_ready_cached():
                return True
            self._raise_if_lease_refused()   # explicit refusal: start nothing (raises ChainRefused)
            self._ensure_slices() # fetch-if-absent (cache→peer→origin) …
            self._warm_slices()   # …then page-cache the slices before the worker loads them
            self._log("[lifecycle] pre-warm: summoning workers ahead of demand…")
            self.controller.start()
        deadline = time.monotonic() + self.start_timeout_s
        while time.monotonic() < deadline:
            if self.controller.is_ready():
                with self._lock:
                    self._up = True
                self._log("[lifecycle] pre-warm complete — chain hot")
                return True
            self._stop_evt.wait(self.poll_s)
        self._log("[lifecycle] pre-warm timed out (cold-start deferred to first request)")
        return False

    def _ensure_slices(self) -> None:
        """Fetch-if-absent: acquire this model's slices (cache→peer→origin) before
        summon, and adopt the returned local paths as the warm set. Best-effort —
        a fetch failure degrades to whatever's already on disk, never breaks summon."""
        if self.ensure_fn is None:
            return
        try:
            paths = self.ensure_fn()
            if paths:
                self.warm_paths = list(paths)
        except Exception as e:
            self._log(f"[lifecycle] slice-fetch skipped: {e}")

    def _warm_slices(self) -> None:
        """Pre-read this model's local GGUF slices into the page cache so the
        worker's mmap load skips disk. Best-effort — never blocks/breaks summon."""
        if not self.warm_paths:
            return
        try:
            import slice_warm
            slice_warm.warm_paths(self.warm_paths, log=self._log)
        except Exception as e:
            self._log(f"[lifecycle] slice-warm skipped: {e}")

    # reaper ----------------------------------------------------------
    def start_reaper(self) -> None:
        if self._reaper is not None:
            return
        self._last_active = time.monotonic()
        # Adopt an already-running chain (e.g. workers up from a previous boot)
        # so the reaper will reap it after grace even if no request arrives.
        try:
            if self.controller.is_ready():
                self._up = True
                self._log("[lifecycle] adopted already-running chain")
        except Exception:
            pass
        self._reaper = threading.Thread(target=self._reap_loop, daemon=True)
        self._reaper.start()
        self._log(f"[lifecycle] reaper armed: idle-grace={self.idle_grace_s:.0f}s "
                  f"units={getattr(self.controller, 'units', '?')}")

    def _reap_loop(self) -> None:
        while not self._stop_evt.is_set():
            self._stop_evt.wait(min(30.0, self.idle_grace_s / 2 or 30.0))
            with self._lock:
                busy = self._active > 0
                idle = time.monotonic() - self._last_active
                local_due = (self._up and not busy and idle >= self.idle_grace_s)
            if busy and self.lease_client is not None:
                # A request longer than the pillar's lease grace would otherwise let the lease lapse under it.
                try:
                    self.lease_client.renew()
                except Exception:  # noqa: BLE001
                    pass
            if not local_due:
                continue
            # L3: when leased, the PILLAR decides (it sees all consumers). Only
            # reap if the pillar's lease has expired — never while another
            # consumer holds it. Fail-safe: a network blip keeps the chain up.
            # No lease id (the pillar never granted one) means nobody else can be holding it through us: fall back to the local
            # idle clock, or a chain that was up with no lease would hold its GPUs forever.
            if self.lease_client is not None and getattr(self.lease_client, "lease_id", None):
                try:
                    if not self.lease_client.is_expired():
                        continue
                except Exception:
                    continue
            elif self.lease_client is not None:
                self._log("[lifecycle] no pillar lease held - reaping on the local idle clock")
            with self._lock:
                # Re-check under the lock: a request may have arrived while we asked the pillar, and stopping OUTSIDE the lock
                # let a begin() launch workers while this reap was still killing them.
                if (not self._up or self._active > 0
                        or time.monotonic() - self._last_active < self.idle_grace_s):
                    continue
                self._log(f"[lifecycle] idle {idle:.0f}s ≥ grace — reaping chain "
                          f"(freeing GPU; re-summoned on next request)")
                try:
                    self.controller.stop()
                finally:
                    self._up = False
                    self._ready_until = 0.0

    def stop_reaper(self) -> None:
        self._stop_evt.set()


def _remote_workers_from_json(path: str) -> "list[RemoteWorker]":
    """Load remote worker specs from a JSON file:
      {"remote_workers": [
        {"name","ssh","launch","probe":"host:port","stop_match" and/or "stop"}, ...]}
    `stop` is an explicit remote command (needed where the ssh login shell is not bash - a Windows/WSL node lands in
    PowerShell, where `pkill -f '...' 2>/dev/null` does not exist); without it the pkill default applies, so `stop_match`
    is then required. `probe_grpc: true` makes readiness a real gRPC Info() call instead of a TCP accept (needed behind a
    port forwarder that accepts connections before its backend exists)."""
    import json
    data = json.loads(open(path).read())
    out = []
    for w in data.get("remote_workers", []):
        if not w.get("stop") and not w.get("stop_match"):
            raise ValueError(f"remote worker {w.get('name')!r} needs 'stop' or 'stop_match'")
        probe_peer_id = str(w.get("probe_peer_id") or "").strip()
        if not probe_peer_id and not w.get("probe"):
            raise ValueError(f"remote worker {w.get('name')!r} needs 'probe' or 'probe_peer_id'")
        host, _, port = str(w.get("probe") or "127.0.0.1:0").rpartition(":")
        out.append(RemoteWorker(
            name=w["name"], ssh=w["ssh"], launch=w["launch"],
            probe=(host or "127.0.0.1", int(port)), stop_match=w.get("stop_match", ""),
            stop=w.get("stop", ""), probe_grpc=bool(w.get("probe_grpc", False)),
            launch_must_succeed=bool(w.get("launch_must_succeed", False)),
            probe_peer_id=probe_peer_id))
    return out


# ── build from env (returns None when not configured) ────────────────
def from_env(log: Callable[[str], None] = print) -> Optional[ChainLifecycle]:
    """Assemble the lifecycle from env. Local units and/or a remote-worker config
    compose into one chain controller (a CompositeController when both present).
    Returns None when nothing is configured (legacy always-on)."""
    units = (os.environ.get("NAKSHATRA_LIFECYCLE_UNITS") or "").split()
    remote_cfg = os.environ.get("NAKSHATRA_LIFECYCLE_REMOTE_CONFIG") or ""
    roster_model = os.environ.get("NAKSHATRA_LIFECYCLE_ROSTER_MODEL") or ""
    if not units and not remote_cfg and not roster_model:
        return None

    controllers: "list[ChainController]" = []
    if units:
        probes: list[tuple[str, int]] = []
        for hp in (os.environ.get("NAKSHATRA_LIFECYCLE_PROBES") or "").split():
            host, _, port = hp.rpartition(":")
            probes.append((host or "127.0.0.1", int(port)))
        controllers.append(SystemdLocalController(units, probes, log=log))
    if remote_cfg:
        controllers.append(RemoteSshController(
            _remote_workers_from_json(remote_cfg), log=log))
    if roster_model:
        # Autonomous from_roster launch: summon THIS box's workers at the planner's assigned ranges,
        # each self-provisioning its slice from the package. Hidden size is required (the chain header).
        spec = RosterWorkerSpec(
            model_id=roster_model,
            hidden_size=int(os.environ["NAKSHATRA_LIFECYCLE_ROSTER_HIDDEN_SIZE"]),
            package_location=os.environ.get("NAKSHATRA_LIFECYCLE_ROSTER_PACKAGE", ""),
            package_trusted_pubkey=os.environ.get(
                "NAKSHATRA_PACKAGE_TRUSTED_PUBKEY", ""),
            num_layers=int(os.environ["NAKSHATRA_LIFECYCLE_ROSTER_NUM_LAYERS"])
            if os.environ.get("NAKSHATRA_LIFECYCLE_ROSTER_NUM_LAYERS") else None,
            daemon_bin=os.environ.get("NAKSHATRA_LIFECYCLE_DAEMON_BIN")
            or RosterWorkerSpec.daemon_bin,
            python_bin=os.environ.get("NAKSHATRA_LIFECYCLE_PYTHON_BIN", ""),
            n_gpu_layers=int(os.environ.get("NAKSHATRA_LIFECYCLE_N_GPU_LAYERS", "99")),
            n_ctx=int(os.environ.get("NAKSHATRA_LIFECYCLE_N_CTX", "2048")))
        controllers.append(RosterWorkerController(spec, log=log))

    ctrl = controllers[0] if len(controllers) == 1 else CompositeController(controllers)
    grace = float(os.environ.get("NAKSHATRA_LIFECYCLE_IDLE_GRACE_S", "600"))
    start_to = float(os.environ.get("NAKSHATRA_LIFECYCLE_START_TIMEOUT_S", "90"))

    # L3: optional pillar lease authority. When a pillar URL + lease model are
    # set, the serve becomes a lease consumer — the pillar's ownership-aware grace
    # + global expiry govern the reap (so we never reap a chain another consumer
    # is using). Signs as a registered peer (the worker key on this box).
    lease_client = None
    pillar = os.environ.get("NAKSHATRA_LIFECYCLE_PILLAR_URL") or ""
    lease_model = os.environ.get("NAKSHATRA_LIFECYCLE_LEASE_MODEL") or ""
    if pillar and lease_model:
        try:
            import nakshatra_auth as _na
            priv, _pub = _na.load_or_create_worker_key()
            keyid = os.environ.get("NAKSHATRA_LIFECYCLE_LEASE_KEYID") or "unconscious-a"
            lease_client = PillarLeaseClient(pillar, lease_model, keyid, priv, log=log)
            log.info("L3 lease authority: pillar=%s model=%s as=%s",
                     pillar, lease_model, keyid) if hasattr(log, "info") else \
                log(f"[lease] pillar={pillar} model={lease_model} as={keyid}")
        except Exception as e:
            log(f"[lease] client unavailable: {e}")
    # Slice acquisition + page-cache warm. With peers/refs configured, summon
    # becomes fetch-if-absent (cache→peer→origin) → page-cache warm → load.
    warm_paths = None
    ensure_fn = None
    cache_dir = (os.environ.get("NAKSHATRA_SLICE_CACHE_DIR")
                 or os.path.expanduser("~/.nakshatra/slices"))
    warm_env = (os.environ.get("NAKSHATRA_WARM_PATHS") or "").replace(",", " ").split()
    refs_env = (os.environ.get("NAKSHATRA_SLICE_REFS") or "").replace(",", " ").split()
    peers_env = (os.environ.get("NAKSHATRA_SLICE_PEERS") or "").replace(",", " ").split()
    if warm_env:
        warm_paths = warm_env
    dir_path = os.environ.get("NAKSHATRA_SLICE_DIR_PATH") or ""
    dir_ttl = float(os.environ.get("NAKSHATRA_SLICE_DIR_TTL_S", "120"))
    if refs_env:
        try:
            import slice_fetch as _sf
            refs = [_parse_slice_ref(x) for x in refs_env]
            holders_fn = None
            if dir_path:
                import slice_directory as _sd
                holders_fn = _sd.holders_from_dir(dir_path, ttl_s=dir_ttl)
                log(f"[slice] dynamic holders via directory {dir_path} (ttl={dir_ttl:.0f}s)")
            ensure_fn = _sf.make_ensure_fn(refs, cache_dir, peers=peers_env or None,
                                           holders_fn=holders_fn, log=log)
            if warm_paths is None:
                warm_paths = [_sf.cache_path(cache_dir, r) for r in refs]
            log(f"[slice] fetch-if-absent armed: {len(refs)} refs, "
                f"peers={peers_env or 'none'}, cache={cache_dir}")
        except Exception as e:
            log(f"[slice] fetch wiring failed: {e}")

    return ChainLifecycle(ctrl, idle_grace_s=grace, start_timeout_s=start_to,
                          lease_client=lease_client, warm_paths=warm_paths,
                          ensure_fn=ensure_fn, log=log)


def _parse_slice_ref(s: str):
    """Parse 'model@hash-L<a>-<b>[.gguf]' into a SliceRef."""
    import slice_fetch as _sf
    s = s.strip()
    if s.endswith(".gguf"):
        s = s[:-5]
    head, _, lr = s.rpartition("-L")
    model, _, h = head.partition("@")
    a, _, b = lr.partition("-")
    return _sf.SliceRef(model=model, model_hash=h,
                        layer_start=int(a), layer_end=int(b))
