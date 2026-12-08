#!/usr/bin/env python3
"""equiv_test.py — is a split model the same model?  Whole-model (solo) vs an N-stage chain of slices.

Talks the real worker-daemon wire protocol (examples/nakshatra-spike/worker_daemon.cpp), so it exercises the
code that production uses, not a test-only path. Per prompt it runs:

  main      prefill + --steps greedy single-token decode steps (SOLO argmax drives both runs, so one early
            disagreement cannot cascade and hide later drift)
  chunk     prefill, then ONE multi-token keep_kv call of 4 tokens
  rollback  prefill, decode 5 tokens, then re-send from position n+2 (a keep_kv call whose start_pos is
            behind the cache: the daemon must roll the cache back). The result must equal the main run's
            logits at the same point. A daemon that CANNOT roll back must refuse (status 1) and stay
            alive; that is reported as REFUSED and is only a pass when solo and split agree on it.

    equiv_test.py solo  --daemon D --model whole.gguf --save ref.npz --prompts-file p.json
    equiv_test.py split --daemon D --slices a.gguf b.gguf [c.gguf ...] --ref ref.npz --prompts-file p.json

Gate (exit 0 only if all hold): top-1 identical at every step, max |dlogit| <= --tol, no NaN/Inf anywhere,
rollback consistent. The phases are separate processes on purpose: the whole model and its slices never
sit in RAM together. Daemon stderr goes to files (a full pipe would hang a daemon), tail shown on failure.
Prompts are JSON lists of token-id lists.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

TOKEN_DECODE, EMBD_DECODE, INFO = 1, 2, 3
KEEP_KV, RETURN_LOGITS = 0x1, 0x10


class DaemonStatus(RuntimeError):
    def __init__(self, status, cmd):
        super().__init__(f"daemon status {status} for cmd {cmd}")
        self.status = status


class Daemon:
    def __init__(self, exe, gguf, mode, n_ctx, n_threads, errdir):
        self.errpath = os.path.join(errdir, f"{mode}-{os.path.basename(gguf)}.err")
        self.err = open(self.errpath, "wb")
        self.p = subprocess.Popen(["nice", "-n", "19", exe, gguf, mode, str(n_ctx), str(n_threads), "0"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err)
        self.mode = mode

    def tail(self):
        try:
            return open(self.errpath, "rb").read()[-1500:].decode(errors="replace")
        except OSError:
            return ""

    def call(self, cmd, n_tokens, start_pos, flags, payload=b""):
        self.p.stdin.write(struct.pack("<5I", cmd, n_tokens, start_pos, flags, len(payload)) + payload)
        self.p.stdin.flush()
        hdr = self.p.stdout.read(8)
        if len(hdr) < 8:
            raise RuntimeError("daemon died: " + self.tail())
        status, n = struct.unpack("<2I", hdr)
        body = self.p.stdout.read(n) if n else b""
        if status != 0:
            raise DaemonStatus(status, cmd)
        return body

    def info(self):
        return struct.unpack("<6i", self.call(INFO, 0, 0, 0))

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()
        self.err.close()


def tok_payload(ids):
    return np.asarray(ids, dtype="<i4").tobytes()


def make_runner(ds, solo):
    """run(ids, pos, keep) -> (logits, hidden_bytes_crossing_or_None)"""
    def run(ids, start, keep):
        flags = KEEP_KV if keep else 0
        if solo:
            body = ds[0].call(TOKEN_DECODE, len(ids), start, flags | RETURN_LOGITS, tok_payload(ids))
            assert struct.unpack("<I", body[:4])[0] == 5
            return np.frombuffer(body[4:], dtype="<f4").copy(), None
        body = ds[0].call(TOKEN_DECODE, len(ids), start, flags, tok_payload(ids))
        for d in ds[1:-1]:
            assert struct.unpack("<I", body[:4])[0] == 0
            body = d.call(EMBD_DECODE, len(ids), start, flags, body[4:])
        assert struct.unpack("<I", body[:4])[0] == 0
        hb = len(body) - 4
        body = ds[-1].call(EMBD_DECODE, len(ids), start, flags | RETURN_LOGITS, body[4:])
        assert struct.unpack("<I", body[:4])[0] == 5
        return np.frombuffer(body[4:], dtype="<f4").copy(), hb
    return run


def finite(x):
    return bool(np.all(np.isfinite(x)))


def scenarios(run, ids, toks):
    """chunk + rollback logits for one prompt. toks = the solo continuation. Returns dict."""
    n = len(ids)
    out = {}
    run(ids, 0, False)
    out["chunk"], _ = run(toks[0:4], n, True)
    run(ids, 0, False)
    for k in range(5):
        run([toks[k]], n + k, True)
    try:
        out["rollback"], _ = run(toks[2:4], n + 2, True)     # cache is at n+5; go back to n+2
        out["refused"] = False
    except DaemonStatus as e:
        assert e.status == 1, f"rollback refused with unexpected status {e.status}"
        out["rollback"] = np.full(1, np.nan, dtype="<f4")
        out["refused"] = True
        run(ids, 0, False)                                  # the daemon must still be alive and usable
    return out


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
    ap.add_argument("--tol", type=float, default=1e-3, help="max |dlogit| allowed")
    args = ap.parse_args()
    assert args.steps >= 6, "the chunk/rollback cases need at least 6 solo tokens"
    prompts = json.load(open(args.prompts_file))
    errdir = tempfile.mkdtemp(prefix="equiv-err-")

    solo = args.phase == "solo"
    if solo:
        ds = [Daemon(args.daemon, args.model, "solo", args.n_ctx, args.threads, errdir)]
    else:
        modes = ["first"] + ["middle"] * (len(args.slices) - 2) + ["last"]
        ds = [Daemon(args.daemon, g, m, args.n_ctx, args.threads, errdir) for g, m in zip(args.slices, modes)]
    run = make_runner(ds, solo)
    ok = True
    try:
        for d in ds:
            print("INFO", d.mode, d.info(), flush=True)
        ref = None if solo else np.load(args.ref)
        saved, worst = {}, 0.0
        for pi, ids in enumerate(prompts):
            seq_logits, seq_toks, diffs = [], [], []
            pos, cur, agree = 0, list(ids), 0
            hb = None
            for step in range(args.steps + 1):
                lg, hb = run(cur, pos, step > 0)
                if not finite(lg):
                    ok = False
                    print(f"  FAIL prompt {pi} step {step}: NaN/Inf in logits", flush=True)
                top = int(np.argmax(lg))
                if solo:
                    seq_logits.append(lg)
                    seq_toks.append(top)
                    nxt = top
                else:
                    diffs.append(float(np.max(np.abs(lg - ref[f"p{pi}"][step]))))
                    agree += int(top == int(ref[f"t{pi}"][step]))
                    nxt = int(ref[f"t{pi}"][step])          # teacher-force the solo token
                pos += len(cur)
                cur = [nxt]
            toks = seq_toks if solo else [int(t) for t in ref[f"t{pi}"]]
            sc = scenarios(run, ids, toks)
            if not finite(sc["chunk"]) or (not sc["refused"] and not finite(sc["rollback"])):
                ok = False
                print(f"  FAIL prompt {pi}: NaN/Inf in chunk/rollback logits", flush=True)
            if solo:
                saved[f"p{pi}"], saved[f"t{pi}"] = np.stack(seq_logits), np.array(seq_toks)
                saved[f"c{pi}"], saved[f"r{pi}"] = sc["chunk"], sc["rollback"]
                saved[f"x{pi}"] = np.array(sc["refused"])
                # rollback must reproduce the main run at the same point (after feeding t3 = index 4)
                if sc["refused"]:
                    rb = "REFUSED (clean, status 1)"
                else:
                    d_rb = float(np.max(np.abs(sc["rollback"] - seq_logits[4])))
                    rb = f"max|d vs main| {d_rb:.2e}"
                    if d_rb > args.tol:
                        ok = False
                        print("  FAIL rollback does not reproduce the main run", flush=True)
                print(f"prompt {pi}: {len(ids)} tokens, continuation {seq_toks[:8]}...  rollback: {rb}", flush=True)
            else:
                mx = max(diffs)
                dc = float(np.max(np.abs(sc["chunk"] - ref[f"c{pi}"])))
                refused_ref = bool(ref[f"x{pi}"])
                if sc["refused"] != refused_ref:
                    ok = False
                    print(f"  FAIL rollback refusal differs: split={sc['refused']} solo={refused_ref}", flush=True)
                dr = 0.0 if sc["refused"] else float(np.max(np.abs(sc["rollback"] - ref[f"r{pi}"])))
                worst = max(worst, mx, dc, dr)
                n = args.steps + 1
                print(f"prompt {pi}: top-1 agree {agree}/{n}  max|dlogit| main {mx:.3e} chunk {dc:.3e} "
                      f"rollback {'REFUSED' if sc['refused'] else format(dr, '.3e')}  "
                      f"(crossing {hb} B/token)", flush=True)
                if agree != n or max(mx, dc, dr) > args.tol:
                    ok = False
    except Exception:
        for d in ds:
            print(f"--- stderr tail [{d.mode}] {d.errpath}\n{d.tail()}", file=sys.stderr)
        raise
    finally:
        for d in ds:
            d.close()
    if solo:
        np.savez(args.save, **saved)
        print("saved", args.save)
        sys.exit(0 if ok else 1)
    print(f"RESULT pass={ok} max_abs_logit_diff={worst:.3e} tol={args.tol}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
