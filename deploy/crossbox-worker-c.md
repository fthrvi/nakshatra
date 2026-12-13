# Cross-box unconscious / federation proof (worker A) — ALL 3 GATES CLOSED, awaiting worker A online

The last open piece of Fork A: a **true cross-box run** — a 2nd operator's box (`worker A`) serving part of
a chain over the mesh.

**STATUS 2026-06-17 — every gate on the hub/infra side is CLOSED; only worker A-being-online remains:**
- **(a) worker A daemon build:** ✅ verified CUDA recipe `deploy/build-worker-a-cuda.sh` (patches verified clean at -p4).
- **(b) shared rendezvous:** ✅ LIVE — `nakshatra-rendezvous.service` on the VPS `192.0.2.50:51820`
  (neutral blind-L4 junction; hub publishes to it cleanly, validated). No home-mesh port exposed.
- **(c) drift-class:** ✅ resolved — heterogeneous worker A will mismatch the behavioral gauge, so the hub
  side runs drift-UNSET (validated: proof meshd published to the VPS with no `--drift-class`).
- Data-plane through the meshd tunnel: ✅ de-risked (`257ff02`).

**To finish:** worker A comes online → runs `build-worker-a-cuda.sh` → scp the package → meshd(→VPS, no drift)
+ worker → ping me → I start the hub proof meshd + wire `hub[0,16)+worker A[16,32)` on `general-7b` → token.

## The proof (what we run when worker A is up)
NOT "worker A serves the unconscious" — the firewall forbids that, by design:
- `nakshatra-unconscious` is unlisted → **strictest tier = self**. `worker A` = **trusted** < self → **firewalled OUT**.
  The private Prithvi (agent harness) workload stays on self-tier nodes. Proving worker A is *excluded* from it is half the proof.
- So the cross-box span uses a **general/public model** worker A's trusted tier satisfies — e.g. `general-7b`
  (`known` in `trisul/infra/control-plane/models.tsv`; trusted ≥ known ✓). Hub (self) + worker A (trusted)
  both eligible → the chain spans both boxes → a real token flows across two operators.

Full federation thesis in one run: **shared compute for shareable models, sovereign isolation for the self.**

## Prerequisites (NOT yet met)
1. **worker A box online + rostered as a WORKER** (not just the operator key). Today worker A is an operator row
   with coord `-` (no serving address). Needs the worker-join path (federation/onboarding lane):
   `worker-invite trusted` → worker A runs `/worker.sh` → generates its own key → rostered with a real
   `host:port` serving coord reachable from the hub over the mesh/relay.
2. **Roster approach = SERVE-LOCAL** (federation lane's call): add worker A's worker row to a serve-local
   `<private-state-dir>/nakshatra/crossbox-roster.tsv` (copy pubkey+coord from the junction roster). Do NOT point the serve
   at the shared VPS roster, and do NOT `scp` git over it — until the **roster-merge-on-deploy** that
   preserves the VPS-only self-join rows (3 stranger workers + 2 models) is built. That merge is the
   federation lane's prerequisite for the junction path; unbuilt as of 2026-06-16.

## Steps (when prereqs met)
1. `<private-state-dir>/nakshatra/crossbox-roster.tsv`:
   ```
   pk-uncon-a  unconscious-a  me    self     t-self  127.0.0.1:5540     # hub self slot
   <worker-a-pubkey>  worker-a-gpu  worker-a  trusted  t-worker-a  <worker-a-host>:<port>   # the 2nd operator's worker
   ```
2. `<private-state-dir>/nakshatra/serve_models.crossbox.yaml`: model `general-7b`, `from_roster: true`,
   `package: <private-state-dir>/nakshatra/packages/dsr1-llama8b` (weights immaterial — proving the path/firewall),
   `hidden_size: 4096`, `num_layers: 32`.
3. Start a test serve (`:11699`) with `MESH_PEERS=<private-state-dir>/nakshatra/crossbox-roster.tsv` +
   `NAKSHATRA_LIFECYCLE_ROSTER_MODEL=general-7b` (+ HIDDEN_SIZE/NUM_LAYERS/PACKAGE/DAEMON_BIN/PYTHON_BIN).
   The hub slot is summoned locally by `RosterWorkerController`; **worker A's slot is REMOTE → the controller
   skips it** (already coded) — worker A's own worker (from worker-join) serves it. client.py dials worker A's coord.
4. Verify: a real token flows through the hub+worker A chain (`general-7b`), AND `nakshatra-unconscious`
   still generates a chain with ONLY the hub (worker A firewalled out). Both = the complete proof.

## worker A-side worker launch (the commands to relay to the operator)
worker A has the python repo (cloned) + is rostered trusted. To become a meshd-tunneled serving worker it
needs FOUR things. **It is NOT one command — (B) the daemon build is the gating step.**

**(A) Python env** (deps; the worker spawns the daemon, needs no llama_cpp python):
```
python3 -m venv <private-state-dir>/nks-venv && <private-state-dir>/nks-venv/bin/pip install grpcio protobuf cryptography pyyaml gguf numpy
```

**(B) THE DAEMON — `llama-nakshatra-worker` — NOT in the repo; BUILD it on worker A.**
worker A = **Linux x86-64 + NVIDIA** (confirmed 2026-06-17) → **CUDA build**. The hub's binary is gfx1201-ROCm
and won't run elsewhere, but the partial-load patches are backend-agnostic — the only difference is the
`-DGGML_CUDA=ON` configure flag. **A verified, idempotent build script is committed: `deploy/build-worker-a-cuda.sh`.**
On worker A, from its nakshatra checkout: `nvcc --version` (CUDA toolkit must be installed) then
`bash deploy/build-worker-a-cuda.sh` → produces `<adjacent-project-path>/llama.cpp/build/bin/llama-nakshatra-worker`. The script
pins llama.cpp to base `c46583b` (tag b8445), applies the 5 Llama m4 partial-load patches (verified clean
at `-p4` on that base 2026-06-17; NOT the qwen3moe patches — DeepSeek-R1-Distill-Llama is Llama arch),
drops the fabric example + registers it, CUDA-configures and builds. Override the SM arch with
`CUDA_ARCH=86 bash deploy/build-worker-a-cuda.sh` if `native` autodetect fails. The patch set lives at
`experiments/v0.0/m4_patches/`; the worker source at `experiments/v0.0/{worker_daemon.cpp,shm_ring.hpp}`.
⚠ **drift-class (CORRECTED 2026-06-17 — it is NOT a build string).** `drift_compatible`
(`scripts/recovery/drift_aware.py`) compares a **behavioral fingerprint**, not an engine label: the
hub's live class is `<agent-harness-drift-class>` — a hash of the **greedy token-id sequence** the
node produces for a fixed canonical prompt (`scripts/discovery/drift_gauge.py`). Per
`docs/cross-machine-validation.md`, two boxes with byte-identical weights but different CPUs/builds
still diverge on a close-call argmax → different fingerprint → refused (a bit-deterministic chain
needs same-class nodes). **Consequence:** a heterogeneous worker A (CPU, or any non-gfx1201 build) will
**almost certainly MISMATCH** the hub's fingerprint → meshd skips it (`drift_aware.py:38`,
`meshd.py:159`). So for the first proof the hub side **MUST run with drift-class UNSET** (legacy branch
`if not primary_class: return True` → any peer allowed) — it is **required**, not merely recommended,
for a heterogeneous box. Same-class production chaining across different hardware is a genuine open
limitation (the cross-machine-determinism finding), not a config flag. **Hub-side UNSET = staged below.**

**(C) The model slice** — worker A self-provisions via `--package-url`. **⚠ The hub is NOT on the VPS relay
net** (hub = `192.0.2.10` home-mesh + `192.0.2.20` LAN; worker A = `192.0.2.30` VPS junction client — no shared
L3). So `http.server` on a hub addr is **not reachable from worker A** without routing over the junction.
**Preferred for worker A = SCP the package dir + use a LOCAL `--package-url` path** (the slicer accepts a
local dir):
```
# from the HUB (over the existing junction/relay or any reachable hop), one-time:
scp -r <private-state-dir>/nakshatra/packages/dsr1-llama8b  worker A:<private-state-dir>/nakshatra/packages/dsr1-llama8b
# worker A worker then uses:  --package-url <private-state-dir>/nakshatra/packages/dsr1-llama8b   (local path, no http)
```
(If a hub addr IS routable from worker A later, `python3 -m http.server 8099 --bind <routable-hub-addr>` +
`--package-url http://<addr>:8099/dsr1-llama8b` also works — but scp is the robust default for a NAT'd box.)

**(D) meshd publish + worker run** — so the hub's meshd discovers + tunnels worker A's worker. worker A's layer
range is assigned by ME at chain-build time (proof: hub=[0,16) first, worker A=[16,32) last, general-7b/32L):
```
# meshd (publish to the SHARED cross-NAT rendezvous — the VPS neutral junction, LIVE 2026-06-17:
# nakshatra-rendezvous.service on 192.0.2.50:51820, reachable over the internet). Same --mesh-id
# (`<mesh-id>`) as the hub. NOT the hub's local 127.0.0.1:51820.
# ⚠ OMIT --drift-class on the FIRST proof: worker A's CUDA build won't match the hub's behavioral
#   fingerprint (`<agent-harness-drift-class>`); the hub side runs drift-UNSET so this side can too.
<private-state-dir>/nks-venv/bin/python <adjacent-project-path>/nakshatra/scripts/mesh/meshd.py --relay-dir <private-state-dir>/nakshatra/relay \
  --rendezvous 192.0.2.50:51820 --worker-addr 127.0.0.1:5570 \
  --mesh-id <mesh-id>   # & (background) — no --drift-class for the proof
# the worker (last slot [16,32); NVIDIA → offload with --n-gpu-layers 99):
NAKSHATRA_TLS_REQUIRED=false NAKSHATRA_AUTH_REQUIRED=false NAKSHATRA_REFUSE_UNREGISTERED_PEERS=false \
<private-state-dir>/nks-venv/bin/python <adjacent-project-path>/nakshatra/scripts/worker.py --port 5570 \
  --sub-gguf <private-state-dir>/nakshatra/worker-a-L16-32.gguf --package-url <private-state-dir>/nakshatra/packages/dsr1-llama8b \
  --mode last --layer-start 16 --layer-end 32 --model-id general-7b \
  --daemon-bin <adjacent-project-path>/llama.cpp/build/bin/llama-nakshatra-worker --n-ctx 2048 --n-gpu-layers 99 --node-id worker-a
```
Then ping me: the hub's meshd tunnels worker A's worker to a local `127.0.0.1:<local_port>`; I put that port
in the chain as the `last` worker (hub serves `first` [0,16)), run client.py → the real two-box token.

**Cross-lane prerequisites (NOT serve-layers):** (1) the SHARED cross-NAT rendezvous — DIAGNOSED FULLY
2026-06-17 (see below); (2) worker A's daemon build — CLOSED (`build-worker-a-cuda.sh`). Data-plane de-risked
(`257ff02`).

### Gate (b) FULLY DIAGNOSED 2026-06-17 — it's a firewall boundary, not a missing address
Topology: relay VPS `192.0.2.50`, roaming-client pool `192.0.2.0/24` (relay self `192.0.2.31`),
bridged into the home mesh `192.0.2.0/24` by the **Pi** (`192.0.2.12`, holds both nets:
`<mesh-interface>` + wg-egress). worker A = roaming client `192.0.2.30`.
- The hub's nakshatra-relay (`relay.py`, the rendezvous) ALREADY listens on `*:51820` → reachable at
  `192.0.2.10:51820`; meshd merely *connects* to `127.0.0.1`. Routing hub↔worker A exists via the Pi.
- **BUT** the Pi's `<RELAY_FORWARD_CHAIN>` scopes roaming clients to ONLY `192.0.2.11:80,443`
  (server apps) + `192.0.2.12:53` (DNS), else **DROP**. So **worker A CANNOT reach `192.0.2.10:51820` today** —
  the rendezvous is firewalled off by design (the VPS-relay multi-tenant scoping). This is gate (b).
- **Two ways to open it (the operator's security call):**
  - **(b2, RECOMMENDED, sovereign-correct):** run `relay.py` on the VPS `192.0.2.50` as the neutral
    blind-L4 junction (it's an *untrusted byte-forwarder* by design; the meshd tunnel is E2E-encrypted
    over it, so the VPS sees only ciphertext). Both hub (route via wg) + worker A (relay client) reach it
    WITHOUT exposing any home-mesh port to the roaming net. Matches `infra/nakshatra-junction`'s
    "a blind-L4 junction must be listening". Rendezvous = `192.0.2.50:<port>`. Requires a VPS deploy.
  - **(b1, faster, weaker):** add one scoped rule to the Pi's `<RELAY_FORWARD_CHAIN>`:
    `-d 192.0.2.10/32 -p tcp --dport 51820 -j ACCEPT` (insert before the trailing DROP). Then rendezvous
    = `192.0.2.10:51820`. Pokes a single hole into the home mesh for the roaming net — reversible, but
    weakens the boundary the audit established. Acceptable for a one-off proof; revert after.

## HUB-SIDE proof prep (my lane — staged, run at proof time; reversible)
All three are non-destructive and leave the LIVE consumer meshd + the live unconscious untouched.

1. **drift-UNSET meshd for the proof.** Do NOT edit the live `nakshatra-meshd.service` (it's the
   consumer-only daemon, drift-class `<agent-harness-drift-class>`). Run a SEPARATE proof meshd
   pointed at the shared VPS rendezvous with drift-class omitted (→ legacy branch admits any peer):
   ```
   <adjacent-project-path>/nakshatra/.venv/bin/python <adjacent-project-path>/nakshatra/scripts/mesh/meshd.py \
     --mesh-id <mesh-id> --relay-dir <private-state-dir>/nakshatra/relay \
     --rendezvous 192.0.2.50:51820  --worker-addr 127.0.0.1:5540 \
     --endpoint hub-proof   # NO --drift-class  → drift_compatible() returns True for any worker A class
   ```
   (`--worker-addr` = the hub's first-half worker so meshd advertises it; the proof chain itself is
   wired by me via client.py once meshd reports worker A's tunnel local-port.)
2. **Serve-local crossbox roster** (`<private-state-dir>/nakshatra/crossbox-roster.tsv`) + `general-7b` from_roster model
   yaml — already specified in "Steps" above; touches neither git nor the VPS roster.
3. **Chain wiring** — when meshd logs worker A's tunnel up (`127.0.0.1:<local_port>`), I put that port as
   the `last` worker [16,32), hub serves `first` [0,16), run client.py → real two-box token. Minutes.

## State
- Mechanism: 100% built + proven single-box (slices 1–4b, live cutover `a9354f3`). Only the real 2nd
  serving box is missing.
- Memory: `<private-state-dir>/project_serve_layers_next`. Coordination thread: `<adjacent-project-path>/INBOX.md` (2026-06-16).
