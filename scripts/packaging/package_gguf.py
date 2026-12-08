#!/usr/bin/env python3
"""package_gguf.py — fragment a full GGUF into a content-addressed layer package.

This is the v1.0 §5 packager. It splits a source GGUF into:

    package.json            (the NakshatraPackage manifest, optionally signed)
    shared/metadata.gguf    (all model KVs, no tensors — every worker needs it)
    shared/embeddings.gguf  (token_embd + rope_freqs etc.; first worker only)
    shared/output.gguf      (output.weight + output_norm.weight; last worker only)
    layers/layer-000.gguf   (blk.0.* tensors)
    layers/layer-001.gguf   ...

Each fragment's SHA-256 + byte-size is recorded in the manifest; the revision is
content-derived (immutable). A worker assigned layers [s,e) later fetches exactly
metadata + (embeddings iff s==0) + (head iff e==n) + layers[s,e), verifies each
hash fail-closed, and reassembles a loader-ready sub-GGUF (see fetch_package.py).

Tensor → fragment classification mirrors partial_gguf.py:
    blk.N.*                       → layers/layer-N
    output.weight, output_norm.*  → shared/output  (head)
    everything else top-level     → shared/embeddings (token_embd, rope_freqs, …)

Usage:
    python -m packaging.package_gguf SRC.gguf OUT_DIR [--model-id ID]
                                     [--sign-key NAME | --sign-worker-key]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGUFWriter

# Support both `python -m packaging.package_gguf` and direct execution.
if __package__:
    from ._gguf_kv import copy_kvs, field_value, read_arch_and_block_count
    from .nakshatra_package import (Artifact, new_package, KIND_SHARED, KIND_LAYER,
                                    ROLE_METADATA, ROLE_EMBEDDINGS, ROLE_HEAD)
else:  # pragma: no cover - direct-run convenience
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from packaging._gguf_kv import copy_kvs, field_value, read_arch_and_block_count
    from packaging.nakshatra_package import (Artifact, new_package, KIND_SHARED, KIND_LAYER,
                                            ROLE_METADATA, ROLE_EMBEDDINGS, ROLE_HEAD)

# Archs whose top-level layout is decided by engine/tools/slice_gguf.py (unknown tensors are an error there).
RULE_ARCHS = {"qwen4exp"}
HEAD_TENSORS = {"output.weight", "output_norm.weight"}


def _load_slice_rules():
    """engine/tools/slice_gguf.py is the ONE statement of which top-level tensor belongs where (the cut
    the daemon is proven against); the packager asks it instead of keeping a second copy. It lives
    outside the scripts/ tree, so it is loaded by path; None if this checkout has no engine/."""
    import importlib.util
    p = Path(__file__).resolve().parents[2] / "engine" / "tools" / "slice_gguf.py"
    if not p.exists():
        return None
    spec = importlib.util.spec_from_file_location("nks_slice_gguf", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _split_siblings(src: Path) -> list[Path]:
    """`X-00001-of-0000N.gguf` -> all N files (read as one model); any other name -> [src]."""
    import re
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", src.name)
    if not m:
        return [src]
    files = [src.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(3)}.gguf") for i in range(1, int(m.group(3)) + 1)]
    missing = [f for f in files if not f.exists()]
    if missing:
        sys.exit(f"split model is missing {missing}")
    return files


def _layer_index(name: str) -> int | None:
    if not name.startswith("blk."):
        return None
    try:
        return int(name.split(".")[1])
    except (IndexError, ValueError):
        return None


def _write_fragment(path: Path, arch: str, tensors: list, *, with_kvs_from=None) -> tuple[str, int]:
    """Write a GGUF fragment with the given tensors (and, if a reader is passed,
    all of its model KVs). Returns (sha256_hex, size_bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch=arch)
    if with_kvs_from is not None:
        copy_kvs(with_kvs_from, w)
    for t in tensors:
        w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)   # memmap view: streamed, not copied
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def package_gguf(src: Path, out_dir: Path, model_id: str,
                 sign_priv: bytes | None = None) -> Path:
    print(f"[package] reading {src}", flush=True)
    readers = [GGUFReader(str(f)) for f in _split_siblings(src)]
    r = readers[0]
    all_tensors = [t for rd in readers for t in rd.tensors]
    arch, block_count = read_arch_and_block_count(r)
    if block_count is None:
        sys.exit("could not read block_count from source GGUF metadata")
    # The TRUNK is what gets sliced: trailing MTP / next-token-prediction blocks (qwen4exp: blk.40)
    # are never run by a worker and are dropped, so n_layers is the trunk and `end == n_layers` still
    # means "this worker owns the head".
    nf = r.fields.get(f"{arch}.nextn_predict_layers")
    n_nextn = int(field_value(nf)) if nf is not None else 0
    block_count -= n_nextn
    print(f"[package] arch={arch} n_layers={block_count} (+{n_nextn} MTP dropped) tensors={len(all_tensors)}", flush=True)
    rules = _load_slice_rules() if arch in RULE_ARCHS else None
    if arch in RULE_ARCHS and rules is None:
        sys.exit(f"arch {arch} is packaged by engine/tools/slice_gguf.py rules, which this checkout lacks")
    pf = r.fields.get(f"{arch}.ple.layers")
    ple_layers = [int(x) for x in (field_value(pf) if pf is not None else [])]
    if len(ple_layers) > 1:
        sys.exit(f"PLE on several layers {ple_layers}: one table cannot ride in several fragments; "
                 "extend the packager before packaging this model")

    # Classify tensors into prelude / head / per-layer buckets.
    prelude, head = [], []
    layers: dict[int, list] = {i: [] for i in range(block_count)}
    for t in all_tensors:
        li = _layer_index(t.name)
        if li is not None:
            if 0 <= li < block_count:
                layers[li].append(t)
            elif n_nextn and block_count <= li < block_count + n_nextn:
                pass                                    # MTP block: dropped on purpose
            else:
                print(f"[package] WARN tensor {t.name} has out-of-range layer {li}; skipping", flush=True)
        elif rules is not None:
            role = rules.top_level_role(t.name)
            if role == "head":
                head.append(t)
            elif role == "ple":
                # The PLE table (11.5 GB on qwen4exp) belongs to the slice that owns its layer, NOT to
                # the first slice by position and not to every slice: ride in that layer's fragment, so
                # only the worker that runs layer 1 ever fetches it.
                if not ple_layers:
                    sys.exit("per_layer_token_embd.weight without a <arch>.ple.layers KV")
                layers[ple_layers[0]].append(t)
            elif role in ("embd", "rope"):
                prelude.append(t)
            else:
                sys.exit(f"unknown top-level tensor {t.name!r} for arch {arch}: decide where it belongs "
                         "in engine/tools/slice_gguf.py")
        elif t.name in HEAD_TENSORS:
            head.append(t)
        else:
            prelude.append(t)

    missing = [i for i in range(block_count) if not layers[i]]
    if missing:
        sys.exit(f"source GGUF is missing tensors for layers {missing[:8]} — not a full model")

    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[Artifact] = []

    # shared/metadata.gguf — all KVs, no tensors
    print("[package] writing shared/metadata.gguf (KVs)", flush=True)
    sha, size = _write_fragment(out_dir / "shared" / "metadata.gguf", arch, [], with_kvs_from=r)
    artifacts.append(Artifact("shared/metadata.gguf", sha, size, KIND_SHARED, role=ROLE_METADATA))

    # shared/embeddings.gguf — prelude tensors (token_embd, rope_freqs, …)
    print(f"[package] writing shared/embeddings.gguf ({len(prelude)} tensors)", flush=True)
    sha, size = _write_fragment(out_dir / "shared" / "embeddings.gguf", arch, prelude)
    artifacts.append(Artifact("shared/embeddings.gguf", sha, size, KIND_SHARED, role=ROLE_EMBEDDINGS))

    # shared/output.gguf — head tensors
    print(f"[package] writing shared/output.gguf ({len(head)} tensors)", flush=True)
    sha, size = _write_fragment(out_dir / "shared" / "output.gguf", arch, head)
    artifacts.append(Artifact("shared/output.gguf", sha, size, KIND_SHARED, role=ROLE_HEAD))

    # layers/layer-NNN.gguf — one per block
    for i in range(block_count):
        rel = f"layers/layer-{i:03d}.gguf"
        sha, size = _write_fragment(out_dir / rel, arch, layers[i])
        artifacts.append(Artifact(rel, sha, size, KIND_LAYER, layer_idx=i))
        if i < 2 or i == block_count - 1:
            print(f"[package] wrote {rel} ({len(layers[i])} tensors, {size/1e6:.1f} MB, sha={sha[:12]})", flush=True)

    # Weight tying: a model with no separate output.weight ties its output
    # projection to token_embd. The last worker then needs the embeddings
    # fragment too (the daemon falls back to token_embd for the tied output).
    tied = not any(t.name == "output.weight" for t in all_tensors)
    if tied:
        print("[package] weight-tied model (no output.weight) — last worker will "
              "also fetch the embeddings fragment for the tied output projection", flush=True)
    pkg = new_package(model_id, arch, block_count, artifacts, tied_embeddings=tied)
    pkg.created_unix = int(time.time())
    if sign_priv is not None:
        pkg.sign(sign_priv)
        print(f"[package] signed by {pkg.signer_pubkey_hex[:16]}…", flush=True)
    pkg.recompute_revision() if sign_priv is None else None
    pkg.validate()

    manifest_path = out_dir / "package.json"
    manifest_path.write_text(pkg.to_json())
    print(f"[package] revision {pkg.revision[:16]} → {manifest_path}", flush=True)
    print(f"[package] {len(artifacts)} artifacts, "
          f"{sum(a.size for a in artifacts)/1e9:.2f} GB total", flush=True)
    return manifest_path


def _load_sign_key(args) -> bytes | None:
    if args.sign_worker_key:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from nakshatra_auth import load_or_create_worker_key
        priv, pub = load_or_create_worker_key()
        print(f"[package] signing with worker key {pub[:16]}…", flush=True)
        return priv
    if args.sign_key:
        key_path = Path.home() / ".nakshatra" / "keys" / f"{args.sign_key}.ed25519"
        if not key_path.exists():
            sys.exit(f"sign key not found: {key_path}")
        priv = key_path.read_bytes()
        if len(priv) != 32:
            sys.exit(f"sign key malformed (expected 32 bytes): {key_path}")
        return priv
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Fragment a GGUF into a Nakshatra layer package.")
    ap.add_argument("src", type=Path, help="source full-model GGUF")
    ap.add_argument("out_dir", type=Path, help="output package directory")
    ap.add_argument("--model-id", default=None, help="model id (default: source filename stem)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--sign-key", default=None, help="sign manifest with ~/.nakshatra/keys/NAME.ed25519")
    g.add_argument("--sign-worker-key", action="store_true", help="sign with the worker's Ed25519 key")
    args = ap.parse_args()

    model_id = args.model_id or args.src.stem
    sign_priv = _load_sign_key(args)
    package_gguf(args.src, args.out_dir, model_id, sign_priv)


if __name__ == "__main__":
    main()
