#!/usr/bin/env bash
# nks-q4.sh start|stop|status - blackwell's Qwen4-35B-A3B Nakshatra rung. blackwell is EXTERNAL (Biswa 12-08): the stages are
# reachable ONLY through Nakshatra - each listens on 127.0.0.1 behind its own libp2p sidecar (own node key, own PeerId), reaches
# the pillar through the public pinned VPS front, and talks to the relay only as an admitted roster member. No mesh address.
#   bw-q4a  L0-19   127.0.0.1:5641  sidecar libp2p :29611   HOME ~/.nks-q4a-home
#   bw-q4b  L20-39  127.0.0.1:5642  sidecar libp2p :29612   HOME ~/.nks-q4b-home
# 12+12 GPU layers = ~13.6 tok/s at ~9.4 GB VRAM (sweep 12-08). YIELDS: refuses unless NKS_MIN_FREE_VRAM_MB (9000) is free.
# 12-09 (tracker 2.5, no ssh): the stages are LONG-RUNNING. nks-q4-ensure.timer runs `start` every 5 min (no-op when up,
# refused while the card is busy). Each worker unloads its GPU daemon after 600 s idle and re-loads on the next request ONLY
# if enough VRAM is free (NAKSHATRA_WORKER_RELOAD_MIN_FREE_VRAM_MB); gpu-yield still evicts mid-run when the owner wants it.
W=$HOME/.nakshatra-worker; S=$W/nks-qwen4/scripts; B=$HOME/nks-qwen4-build/bin; SC=$HOME/.local/bin/nakshatra-sidecar
PILLAR=https://45.63.109.137:7778; PILLAR_PIN=17c3832151cb61139d33924307c9b07523da5ef1a13ffde277792ba65f9bebe0
RELAY=/ip4/45.63.109.137/udp/29700/quic-v1/p2p/12D3KooWDfHFtM8PP7TV46nssrix2hTL3kzMkv7kKMhULDakFGB7,/ip4/45.63.109.137/tcp/29700/p2p/12D3KooWDfHFtM8PP7TV46nssrix2hTL3kzMkv7kKMhULDakFGB7
NGL_A=${NGL_A:-12}; NGL_B=${NGL_B:-12}
UNITS="nks-q4-a nks-q4-b nks-q4p-a nks-q4p-b"
case "${1:-}" in
  start)
    if systemctl --user is-active --quiet nks-q4-a nks-q4-b nks-q4p-a nks-q4p-b; then exit 0; fi
    MIN=${NKS_MIN_FREE_VRAM_MB:-9000}
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' \r')
    if ! systemctl --user is-active --quiet nks-q4-a && [ -n "$FREE" ] && [ "$FREE" -lt "$MIN" ] 2>/dev/null; then
      echo "nks-q4: refusing to start - only ${FREE} MiB of VRAM free (< ${MIN}); the card is in use" >&2; exit 75; fi
    for st in "a 5641 29611 first 0 20 qwen4-q4-L0-19.gguf $NGL_A 5500" "b 5642 29612 last 20 40 qwen4-q4-L20-39.gguf $NGL_B 5000"; do
      set -- $st; H=$HOME/.nks-q4$1-home; PID=$(awk '{print $3}' $H/ids.txt)
      if ! systemctl --user is-active --quiet nks-q4p-$1; then
        systemctl --user reset-failed nks-q4p-$1 2>/dev/null
        systemd-run --user --unit=nks-q4p-$1 --collect -p Restart=always -p RestartSec=10 $SC -key $H/sidecar.key -listen /ip4/0.0.0.0/tcp/$3 -quic \
          -inbound 127.0.0.1:$2 -require-direct-activation -allow-relayed-activation -relays $RELAY \
          -dial-listen=$H/p2p.sock -relay-activation-fallback >/dev/null 2>&1
      fi
      systemctl --user is-active --quiet nks-q4-$1 && continue
      systemctl --user reset-failed nks-q4-$1 2>/dev/null
      systemd-run --user --unit=nks-q4-$1 --collect --nice=10 -p Restart=on-failure -p RestartSec=30 --setenv=HOME=$H \
        --setenv=PATH=/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin --setenv=NAKSHATRA_WORKER_IDLE_UNLOAD_S=600 --setenv=NAKSHATRA_WORKER_RELOAD_MIN_FREE_VRAM_MB=$9 \
        --setenv=PYTHONPATH=$S --setenv=LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/cuda/targets/x86_64-linux/lib:$B \
        --setenv=NAKSHATRA_P2P_PEER_ID=$PID --setenv=NAKSHATRA_P2P_SOCKET=$H/p2p.sock --setenv=STHAMBHA_PILLAR_SPKI_SHA256=$PILLAR_PIN \
        $W/venv/bin/python -u $S/worker.py --sub-gguf $HOME/.nakshatra/slices/$7 --mode $4 --layer-start $5 --layer-end $6 \
        --model-id qwen4-35b-a3b-q4 --daemon-bin $B/llama-nakshatra-worker --n-ctx 4096 --n-threads 8 --n-gpu-layers $8 \
        --port $2 --listen-address 127.0.0.1 \
        --pillar-url $PILLAR --node-id bw-q4$1 --public-address 127.0.0.1:$2 \
        --gpu-vendor NVIDIA --gpu-model "RTX 5070" --gpu-vram-gb 12 --gpu-backend cuda --vram-offered-gb 4 \
        --ownership-class dedicated --idle-grace-s 600 >/dev/null 2>&1
    done ;;
  stop) systemctl --user stop $UNITS 2>/dev/null; true ;;
  status) systemctl --user is-active $UNITS; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
          journalctl --user -u nks-q4-a -u nks-q4-b -u nks-q4p-a -u nks-q4p-b --no-pager -n 14 -o cat ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 2 ;;
esac
