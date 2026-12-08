#!/usr/bin/env python3
"""slice_gguf.py — cut one worker's slice out of a (possibly split) GGUF for the Nakshatra engine.

    slice_gguf.py SRC.gguf DST.gguf --start S --end E        # layers [S, E) of the trunk

SRC may be the first file of a split model (`-00001-of-0000N.gguf`); its siblings are found and read as one.
The slice carries every KV of the source (minus the `split.*` bookkeeping) plus

    nakshatra.layer_range_start / _end / has_token_embd / has_lm_head

which the patched loader (src/llama-model.cpp load_tensors) reads to build only that range.

What a slice keeps is decided per ARCHITECTURE, because the top-level tensors are not the same everywhere:

  token_embd.weight            first slice (and the last slice when the head is tied to it, as its head only:
                               has_token_embd=false there, only the slice starting at layer 0 takes tokens)
  output.weight, output_norm   last slice
  output_hc_*                  last slice            (qwen4exp: the final hyper-connection mixer IS its output norm)
  per_layer_token_embd.weight  the slice that owns a PLE layer  (qwen4exp: layer 1, so always the first slice;
                               it is the 11.5 GB n-gram table, which is why it must not ride on every slice)
  rope_freqs.weight            first slice
  blk.N.*                      N in [start, end); anything past the trunk (the MTP block of qwen4exp) is dropped

An unknown top-level tensor is an ERROR, not a guess: dropping one silently is how a worker ends up
"loading" a model that is missing a piece of it.

Tensor data is memory-mapped and streamed; RAM use is the page cache, not the slice.
gguf-py must be importable (PYTHONPATH=<llama.cpp>/gguf-py, the one next to the engine you build).
"""
import argparse
import glob
import re
import sys
from pathlib import Path

from gguf import GGUFReader, GGUFWriter, GGUFValueType

SKIP_KV = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count", "general.architecture",
           "split.no", "split.count", "split.tensors.count"}


def split_files(first: Path):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    stem, _, total = m.groups()
    files = [first.with_name(f"{stem}-{i:05d}-of-{total}.gguf") for i in range(1, int(total) + 1)]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"split model is missing {missing}")
    return files


def top_level_role(name: str):
    """Which kind of piece a non-block tensor is: 'embd' | 'head' | 'ple' | 'rope', or None if unknown.
    The ONE place the per-arch top-level layout is decided: the slicer below and the package tooling
    (scripts/packaging/package_gguf.py) both ask it, so a cut and a package can never disagree."""
    if name == "token_embd.weight":
        return "embd"
    if name in ("output.weight", "output_norm.weight") or name.startswith("output_hc_"):
        return "head"
    if name == "per_layer_token_embd.weight":
        return "ple"
    if name == "rope_freqs.weight":
        return "rope"
    return None


def kv(r, name, default=None):
    f = r.fields.get(name)
    return default if f is None else f.contents()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None, help="one past the last trunk layer (default: all of them)")
    args = ap.parse_args()

    files = split_files(args.src)
    readers = [GGUFReader(str(f)) for f in files]
    r0 = readers[0]
    arch = kv(r0, "general.architecture")
    block_count = int(kv(r0, f"{arch}.block_count"))
    n_nextn = int(kv(r0, f"{arch}.nextn_predict_layers", 0) or 0)
    n_layer = block_count - n_nextn          # the trunk; MTP blocks are never sliced
    start = args.start
    end = args.end if args.end is not None else n_layer
    if not (0 <= start < end <= n_layer):
        sys.exit(f"invalid range [{start}, {end}) for a {n_layer}-layer trunk")

    tensors = [(rd, t) for rd in readers for t in rd.tensors]
    names = {t.name for _, t in tensors}
    tied = "output.weight" not in names      # the head reuses token_embd, so the last slice must carry it
    has_lm = end == n_layer
    # two different questions: does the slice CARRY token_embd (first slice; the last one too when the
    # head is tied to it), and does it TAKE TOKENS (only the slice that starts at layer 0). The KV
    # nakshatra.has_token_embd answers the second; a tied last slice carries the tensor as its head only.
    takes_tokens = start == 0
    carries_embd = takes_tokens or (tied and has_lm)
    ple_layers = kv(r0, f"{arch}.ple.layers", []) or []
    owns_ple = any(start <= int(i) < end for i in ple_layers)

    def keep(name: str) -> bool:
        m = re.match(r"^blk\.(\d+)\.", name)
        if m:
            return start <= int(m.group(1)) < end
        role = top_level_role(name)
        if role == "embd":
            return carries_embd
        if role == "head":
            return has_lm
        if role == "ple":
            return owns_ple
        if role == "rope":
            return start == 0
        sys.exit(f"unknown top-level tensor {name!r} for arch {arch}: decide where it belongs in slice_gguf.py")

    kept = [(rd, t) for rd, t in tensors if keep(t.name)]
    dropped = len(tensors) - len(kept)
    nbytes = sum(t.n_bytes for _, t in kept)
    print(f"[slice] {arch}: trunk {n_layer} layers (+{n_nextn} MTP), keeping [{start},{end})  "
          f"takes_tokens={takes_tokens} carries_embd={carries_embd} lm_head={has_lm} ple={owns_ple}")
    print(f"[slice] tensors: keep {len(kept)}  drop {dropped}  -> {nbytes / 1e9:.2f} GB")

    w = GGUFWriter(str(args.dst), arch=arch)
    for name, f in r0.fields.items():
        if name in SKIP_KV or not f.types:
            continue
        main_type = f.types[0]
        val = f.contents()
        if main_type == GGUFValueType.ARRAY:
            w.add_key_value(name, val, GGUFValueType.ARRAY, sub_type=f.types[-1])
        else:
            w.add_key_value(name, val, main_type)
    w.add_uint32("nakshatra.layer_range_start", start)
    w.add_uint32("nakshatra.layer_range_end", end)
    w.add_bool("nakshatra.has_token_embd", takes_tokens)
    w.add_bool("nakshatra.has_lm_head", has_lm)

    for _, t in kept:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)   # t.data is a memmap view: streamed on write
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    print(f"[slice] wrote {args.dst} ({args.dst.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
