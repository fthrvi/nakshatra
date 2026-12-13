# iMac CPU workers → the agent harness's unconscious (bring-up runbook)

State after 2026-06-19: all 3 iMacs (worker-g/worker-h/the operator-mac) are on the home mesh, fully provisioned
(cmake + the nakshatra `llama-nakshatra-worker` daemon built w/ Metal, Python venv, the full
DSR1-8B Q4 gguf, and a packaged `~/pkg`). **PROVEN:** worker-h serves DSR1-8B via a 2-node nakshatra
**CPU** chain (coherent output, 5.8 tok/s). Reach: `ssh worker-g|worker-h|the operator-mac` (via Pi jump host).

**Why CPU:** Metal is numerically broken on these Intel-iMac Radeon Pro 5700 XT GPUs (vanilla
llama.cpp garbles on Metal; CPU is correct). Run workers with `--n-gpu-layers 0`.

## The ONE thing that needs the operator's sudo (on the GPU box, 192.0.2.10)
The unconscious coordinator (client.py, on this box) must reach the Macs at 10.51.0.x over WG, but
this box's WG peer for the Pi lacks that subnet. In a terminal ON the GPU box:

```sh
# pi peer pubkey = i2g15kFmkv4p04rAZOXV3n/y/tnaJBSecuOeT1rcyQI=  (from mesh-roster.tsv)
sudo wg set prithvi-wg0 peer i2g15kFmkv4p04rAZOXV3n/y/tnaJBSecuOeT1rcyQI= \
     allowed-ips 192.0.2.10/32,192.0.2.10/24
sudo ip route replace 192.0.2.10/24 dev prithvi-wg0
# verify: ssh worker-h from the box directly should now work without the Pi jump host
```
(The Pi side already routes/forwards mesh→client — `prithvi-mesh-door.sh` persists it.)

## Then (all from here, no Mac physical access — `ssh worker-h` etc.)
1. **Run a CPU worker on each Mac** (2-node split shown; a 3-way is fine too). On each Mac, the
   worker self-provisions its slice from `~/pkg`:
   ```sh
   ssh worker-h '~/nakshatra-venv/bin/python ~/nakshatra-scripts/worker.py \
     --port 5540 --sub-gguf ~/slices/a.gguf --package-url ~/pkg --mode first \
     --layer-start 0 --layer-end 16 --model-id dsr1-8b \
     --daemon-bin ~/llama-nak/build/bin/llama-nakshatra-worker \
     --n-ctx 2048 --n-gpu-layers 0 --node-id worker-h-a --no-file-server --local-dev --skip-sha256 &'
   # ...and a `last` worker (layers 16-32) on another Mac (or same Mac, port 5541).
   ```
   NOTE: cross-Mac (worker→worker push, or client→multiple Macs) needs the Pi to forward
   client↔client — NOT enabled (the VPS-reflector path made it asymmetric). For a multi-Mac chain,
   either (a) run all workers' ports on ONE Mac, or (b) put the coordinator on the Pi, or (c) make
   the Macs full mesh nodes (<mesh-addr-range>) instead of relay clients. Single-Mac 2-node works today.
2. **Roster:** add the Mac worker(s) to `~/.nakshatra/unconscious-roster.tsv` as `tier=self`
   (coord = `192.0.2.10:5540` etc.), and flip the unconscious model to `from_roster` + enable the
   lifecycle gate (`spec.lifecycle_gate=True` / `NAKSHATRA_UNCONSCIOUS_LIFECYCLE`). The lifecycle
   (`scripts/fabric/unconscious_lifecycle.py`) then auto-places onto the self-tier Mac workers.
3. The hub toggle (`/unconscious` on infra.html) reflects the placement.

## Cleanup if needed
- Stop Mac workers: `ssh worker-h 'pkill -f worker.py; pkill -f llama-nakshatra-worker'`
- Pi routes are reboot-persistent (in `/usr/local/sbin/prithvi-mesh-door.sh`).
