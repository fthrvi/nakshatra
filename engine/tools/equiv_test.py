#!/usr/bin/env python3
"""equiv_test.py — is a split model the same model?  Whole-model (solo) vs an N-stage chain of slices.

Talks the real worker-daemon wire protocol (examples/nakshatra-spike/worker_daemon.cpp), so it exercises the
code that production uses, not a test-only path. For each prompt it runs a prefill plus --steps greedy decode
steps. The SOLO argmax drives both runs (teacher forcing), so one early disagreement cannot cascade and hide
later drift. It reports, per prompt: top-1 agreement at every step and the max |logit| difference.

    # phase 1, whole model — saves its logits
    equiv_test.py solo  --daemon D --model whole.gguf --save ref.npz --prompts-file p.json
    # phase 2, the chain — compares against them
    equiv_test.py split --daemon D --slices a.gguf b.gguf [c.gguf ...] --ref ref.npz --prompts-file p.json

The phases are separate processes on purpose: the whole model and its slices never sit in RAM together.
Prompts are JSON lists of token-id lists (see `llama-tokenize --ids`).
"""
import argparse
import json
import struct
import subprocess
import sys

import numpy as np

TOKEN_DECODE, EMBD_DECODE, INFO = 1, 2, 3
KEEP_KV, RETURN_LOGITS = 0x1, 0x10


class Daemon:
    def __init__(self, exe, gguf, mode, n_ctx, n_threads):
        self.p = subprocess.Popen(["nice", "-n", "19", exe, gguf, mode, str(n_ctx), str(n_threads), "0"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.mode = mode

    def call(self, cmd, n_tokens, start_pos, flags, payload=b""):
        self.p.stdin.write(struct.pack("<5I", cmd, n_tokens, start_pos, flags, len(payload)) + payload)
        self.p.stdin.flush()
        hdr = self.p.stdout.read(8)
        if len(hdr) < 8:
            raise RuntimeError("daemon died: " + self.p.stderr.read().decode(errors="replace")[-2000:])
        status, n = struct.unpack("<2I", hdr)
        body = self.p.stdout.read(n) if n else b""
        if status != 0:
            raise RuntimeError(f"daemon status {status} for cmd {cmd}")
        return body

    def info(self):
        return struct.unpack("<6i", self.call(INFO, 0, 0, 0))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def tok_payload(ids):
    return np.asarray(ids, dtype="<i4").tobytes()


def run_solo(d, ids, start, keep):
    body = d.call(TOKEN_DECODE, len(ids), start, (KEEP_KV if keep else 0) | RETURN_LOGITS, tok_payload(ids))
    assert struct.unpack("<I", body[:4])[0] == 5
    return np.frombuffer(body[4:], dtype="<f4").copy()


def run_chain(ds, ids, start, keep):
    flags = KEEP_KV if keep else 0
    body = ds[0].call(TOKEN_DECODE, len(ids), start, flags, tok_payload(ids))
    for d in ds[1:-1]:
        assert struct.unpack("<I", body[:4])[0] == 0
        body = d.call(EMBD_DECODE, len(ids), start, flags, body[4:])
    assert struct.unpack("<I", body[:4])[0] == 0
    hidden_bytes = len(body) - 4
    body = ds[-1].call(EMBD_DECODE, len(ids), start, flags | RETURN_LOGITS, body[4:])
    assert struct.unpack("<I", body[:4])[0] == 5
    return np.frombuffer(body[4:], dtype="<f4").copy(), hidden_bytes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["solo", "split"])
    ap.add_argument("--daemon", required=True)
    ap.add_argument("--model")
    ap.add_argument("--slices", nargs="+")
    ap.add_argument("--save")
    ap.add_argument("--ref")
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--n-ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    prompts = json.load(open(args.prompts_file))

    if args.phase == "solo":
        ds = [Daemon(args.daemon, args.model, "solo", args.n_ctx, args.threads)]
    else:
        modes = ["first"] + ["middle"] * (len(args.slices) - 2) + ["last"]
        ds = [Daemon(args.daemon, g, m, args.n_ctx, args.threads) for g, m in zip(args.slices, modes)]
    for d in ds:
        print("INFO", d.mode, d.info(), flush=True)

    ref = np.load(args.ref) if args.phase == "split" else None
    saved, worst, all_agree = {}, 0.0, True
    for pi, ids in enumerate(prompts):
        ref_logits = ref[f"p{pi}"] if ref is not None else None
        ref_toks = ref[f"t{pi}"] if ref is not None else None
        seq_logits, seq_toks, diffs = [], [], []
        pos, cur, agree, mx = 0, list(ids), 0, 0.0
        for step in range(args.steps + 1):
            keep = step > 0
            if args.phase == "solo":
                lg = run_solo(ds[0], cur, pos, keep)
                hb = None
            else:
                lg, hb = run_chain(ds, cur, pos, keep)
            top = int(np.argmax(lg))
            if args.phase == "solo":
                seq_logits.append(lg)
                seq_toks.append(top)
                nxt = top
            else:
                diff = float(np.max(np.abs(lg - ref_logits[step])))
                mx = max(mx, diff)
                diffs.append(diff)
                agree += int(top == int(ref_toks[step]))
                nxt = int(ref_toks[step])          # teacher-force the solo token
            pos += len(cur)
            cur = [nxt]
        if args.phase == "solo":
            saved[f"p{pi}"] = np.stack(seq_logits)
            saved[f"t{pi}"] = np.array(seq_toks)
            print(f"prompt {pi}: {len(ids)} tokens, solo continuation {seq_toks[:12]}...", flush=True)
        else:
            n = args.steps + 1
            worst = max(worst, mx)
            all_agree &= agree == n
            print(f"prompt {pi}: top-1 agree {agree}/{n}  max|dlogit| {mx:.3e}  "
                  f"(hidden crossing {hb} B for the last call)", flush=True)
            print("   per-step max|dlogit|:", " ".join(f"{x:.1e}" for x in diffs), flush=True)
    for d in ds:
        d.close()
    if args.phase == "solo":
        np.savez(args.save, **saved)
        print("saved", args.save)
    else:
        print(f"RESULT agree_all={all_agree} max_abs_logit_diff={worst:.3e}")
        sys.exit(0 if all_agree else 1)


if __name__ == "__main__":
    main()
