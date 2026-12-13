# 51 tok/s on the split Q3 chain — CUDA offload + the spec-decode trap (2026-07-29 night)

Two independent findings, measured back-to-back on the same chain, same prompt, same 96-token
budget: `<private-state-dir>/nakshatra/qwen3-30b-q3-chain-v2.yaml` (Qwen3-30B-A3B Q3_K_M, hub ROCm 9070 XT
L0-15 / worker A RTX 3060 L15-48).

## The table

| run | worker A backend | decode path | tok/s | worker A ms/step | hub ms/step |
|---|---|---|---|---|---|
| tonight's baseline | CPU | speculative (unary) | 4.58 | 123 | 10 |
| after layer rebalance | CPU | speculative (unary) | 4.94 | 127 | 10 |
| CUDA worker | **CUDA** | speculative (unary) | 3.74 | 27 | 14 |
| CPU worker | CPU | **plain streaming** | 22.81 | 34 | 6 |
| **CUDA worker** | **CUDA** | **plain streaming** | **51.16** | **11** | **7** |

## Finding 1 — the 3060 works, and it is worth 2.2×

The CUDA build lands: worker A's per-step falls **34 ms → 11 ms**, chain **22.81 → 51.16 tok/s**
on the same plain-streaming path. VRAM on the 3060 goes to **10 808 MiB** during service
(idle baseline 429 MiB) — the offload is real, not a log artifact.

Build recipe that works (see `worker-a-cuda-rebuild.md` for the dead ends):
`cmake -S . -B build-cuda-static -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
-DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_C_COMPILER=gcc-13 -DCMAKE_CXX_COMPILER=g++-13
-DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DLLAMA_CURL=OFF`
(gcc-13 pin is mandatory — CUDA 12.4 rejects worker A's default gcc-15; SHARED builds silently
drop the backend.) Point workers at
`<adjacent-project-path>/llama.cpp/build-cuda-static/bin/llama-nakshatra-worker`.

## Finding 2 — the bigger one: our whole bench history used a pathological path

Every chain number this project has quoted (1.86 → 4.58 → 4.94 tok/s) came from the
**speculative + unary** path with a **CPU-resident draft model** (llama-cpp-python in the
client venv is a CPU build). On the same hardware the **plain streaming** path is **4.6×
faster** (4.94 → 22.81 with worker A still on CPU). With CUDA the gap widens to 13.7×
(3.74 spec vs 51.16 plain), because once the workers are fast the CPU draft is nearly all of
the wall clock: in the CUDA+spec run the two workers together used 2.2 s of a 25.7 s run —
the other ~23 s was the client drafting (`user` time 3m25s ≈ 7.5 cores busy).

**Consequences to take seriously:**
- Speculative decoding is only a win when the draft runs on a GPU. On this stack it is a
  large net LOSS. Either build llama-cpp-python with HIP for the client venv, or keep spec
  OFF for chain serving.
- Tonight's earlier conclusions stand but should be read in that light: the async-pipelining
  LAN-negative verdict and the +8 % rebalance were both measured on the spec path. The
  rebalance conclusion (hub underused) is *unchanged* — plain-streaming step times show the
  same shape (hub 7 ms vs worker A 11 ms, now nearly balanced).
- **Re-run DONE (same night, both stages on GPU): the async-pipelining verdict got WORSE,
  decisively.** Same chain, same prompt, spec path both sides: sequential **4.99 tok/s** vs
  pipelined **0.10 tok/s** — a 50× penalty (946 s for 96 tokens). Worker time in that run:
  hub 1.88 s + worker A 3.39 s out of **946 s** — i.e. >99 % of the wall clock was the client's
  CPU draft doing speculative-continuation re-proposals, and the far stage's per-step even
  degraded (26 ms → 38 ms) from interleaving contention. Conclusion, now measured in both
  regimes: **async pipelining is not a LAN technique on this stack at all** — its cost scales
  with draft work, and our draft is CPU-bound. It becomes worth re-testing only when BOTH
  (a) the draft runs on a GPU and (b) there is real WAN RTT to hide. `NKS_ASYNC_PIPELINE`
  stays default OFF; correctness remains proven (byte-identical), so the code stays.

## Where this puts the project

A 30B-class MoE **split across two heterogeneous boxes** (AMD ROCm + NVIDIA CUDA, different
llama.cpp builds) now serves at **51 tok/s** — vs 1.86 tok/s for the June split experiment
that produced the "route, don't split" doctrine. The doctrine still holds for *latency-bound
WAN* topologies, but on a LAN with both stages on GPUs, splitting is no longer a penalty:
it is how a 30B fits at all when one card cannot hold it.

## Reproduce

```
# worker A (CUDA worker)
cd <adjacent-project-path>/nakshatra && python3 scripts/worker.py --port 5572 \
  --sub-gguf <private-state-dir>/nakshatra/slices/qwen3-30b-q3-L15-48.gguf --mode last \
  --layer-start 15 --layer-end 48 \
  --daemon-bin <adjacent-project-path>/llama.cpp/build-cuda-static/bin/llama-nakshatra-worker \
  --n-ctx 4096 --n-gpu-layers 99
# hub (ROCm worker, 9070 XT)
cd <adjacent-project-path>/nakshatra && HIP_VISIBLE_DEVICES=1 .venv/bin/python scripts/worker.py --port 5562 \
  --sub-gguf <private-state-dir>/nakshatra/slices/qwen3-30b-q3-L0-15.gguf --mode first \
  --layer-start 0 --layer-end 15 \
  --daemon-bin <adjacent-project-path>/llama.cpp/build/bin/llama-nakshatra-worker --n-ctx 4096 --n-gpu-layers 99
# client
.venv/bin/python scripts/client.py --config <private-state-dir>/nakshatra/qwen3-30b-q3-chain-v2.yaml \
  --model-path <full Q3 gguf or the ollama blob> --max-tokens 96 --tls-mode off --use-streaming \
  --prompt "Explain, step by step, why the sky appears blue at noon and red at sunset."
```
⚠️ Test hygiene learned the hard way: run the daemon **through `worker.py`**, not directly over
SSH — a direct run gets EOF on stdin, exits immediately, and frees its VRAM, which reads as
"no offload" if you measure a moment later. Verify with `nvidia-smi` *while the worker serves*.


## Addendum — the GPU draft: BUILT and PROVEN, but it does not fit tonight (2026-07-29 ~22:00)

Acting on the consequence above, `llama-cpp-python 0.3.28` was rebuilt for ROCm and installed
into the client venv:
`CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1201 -DCMAKE_C_COMPILER=/opt/rocm/bin/hipcc
-DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc" pip wheel llama-cpp-python==0.3.28`
(built as a WHEEL first so the working CPU install was never at risk; wheel kept at
`<private-state-dir>/tmp/hip-wheel/`). **It works**: loading the 0.6B draft printed
`ggml_cuda_init: found 1 ROCm devices … Device 0: AMD Radeon RX 9070 XT, gfx1201` and
`load_tensors: layer N assigned to device ROCm0` — so RDNA4 + llama-cpp-python + HIP is a
solved problem on this box.

**But the honest blocker is VRAM budget, not code.** With the Prithvi (agent harness) workload (`<agent-harness-model>`,
~8.8 GB) and a separate voice workload (`qwen3:30b-a3b`, 22 GB) both pinned resident, plus the chain's
hub stage (~4.5 GB), the 9070 XT had **~0.9 GB free** — the draft's `llama_context` creation
failed and the client correctly fell back to plain decode
(`[spec] draft load failed (ValueError('Failed to create llama_context')) — plain decode`,
which still ran at **53.40 tok/s**, consistent with the 51.16 measured earlier).

⚠️ **Safety lesson, recorded deliberately:** while pushing that budget, ollama demoted
`<agent-harness-model>` to **44 %/56 % CPU/GPU** — i.e. the bench degraded the live agent workload. It recovered
to 100 % GPU as soon as the bench workers were killed, but this is exactly the failure mode the
agent-harness VRAM-reserve work exists to prevent, and it argues for extending that reserve concept
from the *placement planner* to *any* bench/experiment path.

**The clean GPU-draft test therefore needs headroom, not more code.** Options, in order of
preference: (a) run it when the worker B joins and the voice model lives there; (b) run the draft on
a node with real free VRAM rather than the same card as the chain stage; (c) a deliberate,
an operator-approved maintenance window where the pinned voice model is released first. Until one of
those exists, the standing recommendation is unchanged: **plain streaming for chain serving
(51 tok/s), speculation OFF.**


## The GPU-draft test, actually run (2026-07-29 ~22:20) — and the real lesson

The operator asked whether to push the Prithvi (agent harness) workload to CPU to free VRAM. **We did not.** The 22 GB
tenant was the *voice test model* (`qwen3:30b-a3b`, pinned that morning for the voice
experiment) — stateless and re-summonable — so it was released instead and re-pinned
afterwards. The live agent workload was never demoted. (Recommended pattern for any future bench that needs
headroom: release the replaceable tenant, never the self.)

With ~30 GB free, all four configurations on the identical chain/prompt/budget:

| decode path | draft | tok/s | worker time / wall |
|---|---|---|---|
| speculative (unary) | CPU | 4.99 | 2.0 s / 19.2 s |
| speculative (unary) | **GPU** | **12.20** | 2.2 s / 7.9 s |
| async pipelined | CPU | 0.10 | 5.3 s / 946 s |
| async pipelined | **GPU** | **6.60** | 7.9 s / 14.6 s |
| **plain streaming** | — | **51–53** | 1.8 s / 1.9 s |

**The GPU draft is worth 2.4× to speculation (4.99 → 12.20) and 66× to pipelining
(0.10 → 6.60) — and neither comes close to plain streaming.** So the CPU draft was never the
whole story; it was masking the real finding:

**The unary RPC path is the bottleneck, not the algorithm.** Both speculative and pipelined
decode ride `Forward` unary calls (that is where `all_logits`/`keep_kv`/`start_pos` live);
plain decode rides the persistent streaming channel. Per token the streaming path costs ~5–11 ms
per stage; the unary path pays setup on every one of its 44–128 calls. Speculation's whole
premise — amortise the expensive step over K tokens — is defeated when the *transport* per call
costs more than the compute it is amortising.

**Standing recommendation (unchanged, now fully evidenced): plain streaming for chain serving,
`--speculative` OFF, `NKS_ASYNC_PIPELINE` OFF.** The genuinely promising direction is not a
better draft but **speculative decode ON the streaming transport** — i.e. teach the streaming
path to carry K-token verify batches. Until that exists, spec-decode's measured 2.7× on a
single model does not survive the trip onto this chain.
