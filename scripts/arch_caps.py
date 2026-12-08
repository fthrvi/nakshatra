"""arch_caps — what a model ARCHITECTURE lets a worker promise.

The daemon's INFO says how wide a hidden state is, but not whether the model can rewind. Speculative
decoding, EAGLE and verify-all-logits all need to roll the KV back to an earlier position; an arch whose
memory is recurrent (qwen4exp: linear-attention state that cannot be rewound) cannot, and the daemon
refuses the rollback (status 1) and the EAGLE scratch call (status 3). So the worker must not ADVERTISE
those capabilities for such an arch: the client already degrades to plain decode when one is missing,
but only if the worker never claimed it.

The arch is read from the slice GGUF's own header (`general.architecture`), with no gguf library, so it
works on a worker that has only the stdlib.
"""
import struct

# Architectures whose recurrent state cannot be rolled back. Everything else keeps the legacy behaviour.
NO_ROLLBACK_ARCHS = frozenset({"qwen4exp"})

# Capability tokens (worker.py InfoResponse.protocol_capabilities) that need a KV rollback to be honest.
ROLLBACK_CAPS = frozenset({"speculative", "eagle_hidden", "stream_spec"})

_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}   # GGUF value type -> bytes
_STRING, _ARRAY = 8, 9


def can_rollback(arch):
    """True unless `arch` is known to be unable to rewind its KV / recurrent state."""
    return (arch or "") not in NO_ROLLBACK_ARCHS


def filter_capabilities(caps, arch):
    """The capability list a worker running `arch` may advertise."""
    if can_rollback(arch):
        return list(caps)
    return [c for c in caps if c not in ROLLBACK_CAPS]


def _skip_value(f, vtype):
    if vtype in _SCALAR:
        f.seek(_SCALAR[vtype], 1)
    elif vtype == _STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        f.seek(n, 1)
    elif vtype == _ARRAY:
        sub, n = struct.unpack("<IQ", f.read(12))
        if sub in _SCALAR:
            f.seek(_SCALAR[sub] * n, 1)
        else:
            for _ in range(n):
                _skip_value(f, sub)
    else:
        raise ValueError(f"unknown GGUF value type {vtype}")


def read_gguf_arch(path):
    """`general.architecture` of a GGUF file, or None if it is not a readable GGUF / has none.
    Walks the KV header only (the first KVs; the key is written near the top), never the tensors."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            _ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
            for _ in range(n_kv):
                (klen,) = struct.unpack("<Q", f.read(8))
                key = f.read(klen).decode("utf-8", "replace")
                (vtype,) = struct.unpack("<I", f.read(4))
                if key == "general.architecture":
                    if vtype != _STRING:
                        return None
                    (n,) = struct.unpack("<Q", f.read(8))
                    return f.read(n).decode("utf-8", "replace")
                _skip_value(f, vtype)
    except (OSError, ValueError, struct.error):
        return None
    return None
