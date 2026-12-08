"""qwen4exp through the layer-package road: package -> verified fetch -> assemble must give the SAME slice
engine/tools/slice_gguf.py cuts (that cut is what the daemon is proven against). Tiny synthetic split GGUF:
trunk of 4 + 1 MTP block, PLE table on layer 1, hc head tensors, uint64 array KVs. Self-contained, no model,
no network, tmp dirs only."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "scripts"))

from gguf import GGUFReader, GGUFValueType, GGUFWriter  # noqa: E402
from packaging.fetch_package import fetch_and_assemble  # noqa: E402
from packaging.package_gguf import package_gguf  # noqa: E402

SLICER = _REPO / "engine" / "tools" / "slice_gguf.py"
TRUNK = 4
BIG = [23703573157769, 20109073645365]          # > int32: add_array() would mangle these


def _write_split_source(d: Path) -> Path:
    """Two-file split `src-0000{1,2}-of-00002.gguf`; the tensors are spread over both files."""
    def tensors(i):
        t = [("token_embd.weight", np.arange(64, dtype=np.float32).reshape(8, 8)),
             ("rope_freqs.weight", np.arange(4, dtype=np.float32)),
             ("per_layer_token_embd.weight", np.arange(32, dtype=np.float32).reshape(4, 8) + 7),
             ("output.weight", np.arange(64, dtype=np.float32).reshape(8, 8) + 100),
             ("output_hc_norm.weight", np.ones(8, dtype=np.float32)),
             ("output_hc_up.weight", np.full(8, 3, dtype=np.float32))]
        for b in range(TRUNK + 1):               # blk.4 is the MTP block
            t.append((f"blk.{b}.attn_norm.weight", np.full(8, b + 1, dtype=np.float32)))
        return t[0::2] if i == 0 else t[1::2]
    for i in range(2):
        w = GGUFWriter(str(d / f"src-0000{i + 1}-of-00002.gguf"), arch="qwen4exp")
        w.add_uint32("qwen4exp.block_count", TRUNK + 1)
        w.add_uint32("qwen4exp.nextn_predict_layers", 1)
        w.add_key_value("qwen4exp.ple.layers", [1], GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT32)
        w.add_key_value("qwen4exp.ple.layer_multipliers", BIG, GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT64)
        w.add_uint16("split.no", i)
        w.add_uint16("split.count", 2)
        w.add_int32("split.tensors.count", 12)
        for name, arr in tensors(i):
            w.add_tensor(name, arr.copy())
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return d / "src-00001-of-00002.gguf"


def _tensors(path) -> dict:
    return {t.name: bytes(t.data.tobytes()) for t in GGUFReader(str(path)).tensors}


def _kvs(path) -> dict:
    return {f.name: f.contents() for f in GGUFReader(str(path)).fields.values()
            if f.name.startswith(("nakshatra.", "qwen4exp.", "split."))}


@pytest.fixture
def src_and_pkg(tmp_path):
    src = _write_split_source(tmp_path)
    out = tmp_path / "pkg"
    package_gguf(src, out, "qwen4-tiny")
    return src, out


@pytest.mark.parametrize("start,end", [(0, 2), (2, 4), (1, 3), (0, 4)])
def test_assembled_slice_equals_slice_gguf_cut(src_and_pkg, tmp_path, start, end):
    src, pkg = src_and_pkg
    mine = tmp_path / f"asm-{start}-{end}.gguf"
    fetch_and_assemble(str(pkg), start, end, str(mine))
    ref = tmp_path / f"ref-{start}-{end}.gguf"
    subprocess.run([sys.executable, str(SLICER), str(src), str(ref), "--start", str(start), "--end", str(end)],
                   check=True, capture_output=True)
    assert _tensors(mine) == _tensors(ref)          # same tensors, byte for byte
    assert not any(n.startswith("blk.4.") for n in _tensors(mine))   # MTP dropped
    assert _kvs(mine) == _kvs(ref)                  # incl. nakshatra.* range KVs and no split.*


def test_ple_rides_only_with_layer_1_and_head_only_last(src_and_pkg, tmp_path):
    _, pkg = src_and_pkg
    for (s, e), has_ple, has_head, has_embd in [((0, 2), True, False, True), ((2, 4), False, True, False),
                                                ((1, 2), True, False, False)]:
        d = tmp_path / f"s{s}{e}.gguf"
        fetch_and_assemble(str(pkg), s, e, str(d))
        names = set(_tensors(d))
        assert ("per_layer_token_embd.weight" in names) is has_ple
        assert ({"output.weight", "output_hc_up.weight", "output_hc_norm.weight"} <= names) is has_head
        assert ("token_embd.weight" in names) is has_embd


def test_uint64_array_kv_survives(src_and_pkg, tmp_path):
    _, pkg = src_and_pkg
    d = tmp_path / "x.gguf"
    fetch_and_assemble(str(pkg), 0, 2, str(d))
    f = GGUFReader(str(d)).fields["qwen4exp.ple.layer_multipliers"]
    assert f.types[-1] == GGUFValueType.UINT64 and [int(x) for x in f.contents()] == BIG


def test_trunk_is_the_package_layer_count(src_and_pkg):
    _, pkg = src_and_pkg
    import json
    m = json.loads((pkg / "package.json").read_text())
    assert m["n_layers"] == TRUNK
    assert not (pkg / "layers" / f"layer-{TRUNK:03d}.gguf").exists()
