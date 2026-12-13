# deep-bw — the worker B + worker A `qwen3-30b-q3` chain, alive on demand

Snapshot of the live config (was NOT in git until 2026-09-21). No secrets in here: placeholder paths, documentation IPs and key *ids* only — keys live in
each node's `<private-state-dir>/nakshatra/keys` and the pillar.

```
request ─► nakshatra-deep-bw.service (hub :11601, scripts/nakshatra_serve.py + serve_lifecycle.py)
             │ cold?  ssh-summon both workers  (lifecycle-deep30b-bw.json → nks-q3a / nks-q3b)
             │ ready = each worker's Info() answers (a TLS handshake or TCP accept is NOT readiness)
             │ POST /lease to Sthambha (inference runtime) at 192.0.2.12:7777 → planned chain → client.py signed gRPC
             └ idle 600 s  → stop both workers (pillar lease expiry, or the local idle clock if no lease was granted)
```

| file | lives at |
|---|---|
| `nakshatra-deep-bw.service` | hub `<private-state-dir>/config/systemd/user/` (`systemctl --user daemon-reload && systemctl --user enable --now nakshatra-deep-bw`) |
| `lifecycle-deep30b-bw.json`, `serve_models.deepbw.yaml` | hub `<private-state-dir>/nakshatra/` |
| `ssh-config.worker-a-nks.snippet` | hub `<private-state-dir>/ssh/config` |
| `nks-q3a.worker-b.sh` | worker B WSL `<private-state-dir>/nks-q3a.sh` |
| `nks-wsl-portproxy.worker-b.ps1` | worker B Windows `<private-state-dir>/nks-wsl-portproxy.ps1` |
| `nks-q3b.worker-a.sh` | worker A `<private-state-dir>/nks-q3b.sh` |
| `nks-registrar.worker-a.service` | worker A `<private-state-dir>/config/systemd/user/` + `<private-state-dir>/nks-registrar/registrar.py` (copy at `<adjacent-project-path>/registrar.py`) — advertises IDLE capacity as node `worker-a` (added 2026-09-21) |
| `deploy-workers.sh` | run from any checkout: pushes the worker code to both nodes and verifies sha256 of every file the worker imports |

## Gotchas (each cost real time)
- **Worker code drifts.** The nodes run hand-copied trees. After ANY change to `scripts/worker.py` (or a `nakshatra_*` module it imports) run
  `bash deploy/deep-bw/deploy-workers.sh`; `--check` verifies without touching anything.
- **worker B = Windows + WSL2 (NAT).** The Windows localhost relay does not forward the worker's IPv6-wildcard `:5562`, so
  `netsh portproxy 192.0.2.13:5562 → <WSL eth0 IP>` is required; the WSL IP changes on every WSL restart, so the launch command re-points it
  first. The ssh login shell is PowerShell: pipe scripts into `wsl -e bash -l -s` (`bash -l` is needed for `systemd-run --user`).
- **A worker binds its port before it can authenticate anyone** (sha256 of a 10 GB slice + pillar registration ≈ 5–8 s). It answers Info
  `UNAVAILABLE "worker starting: <why>"` until registered AND its peer-key cache holds its own key; `/healthz` shows `starting`.
- **worker B's 12 GB cannot hold this worker (~6.5 GB) and the Ollama coder (10 GB) together.** The chain is on-demand only.
  ⚠️ Nothing yet stops a summon while Ollama holds the card (open item: refuse in `nks-q3a.sh start` when free VRAM < 7 GB).
- The hub's `launch`/`stop` strings are arbitrary shell on both nodes. Bounding that door (forced command) is a decision for the owner of
  each machine — see `infra/mesh-agent/install-agent-reach.sh` for the pattern.

- **Idle capacity is advertised by a separate *registrar*, not by the chain worker.** The worker (`worker-a-q3b`, `worker-b-q3a`) only exists while a chain runs; the registrar (node `worker-a`, node `worker-b`) heartbeats free VRAM every 30 s for the Sthambha (inference runtime) integration. worker B's registrar was already running (started by hand 2026-09-15 in WSL, `<private-state-dir>/nakshatra-worker/registrar/`, reserve 4 GB, advertises its Ollama models) - NOT a unit, so a WSL restart drops it. Never run a second one under the same node id: two processes alternate different values into one peer record.
