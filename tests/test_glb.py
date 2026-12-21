import json
import struct

import pytest

from pipeline_installer.runtime.glb import GlbError, parse_glb


def make_glb(positions, indices=None, index_type=5123, stride=12):
    pos = b"".join(struct.pack("<fff", *p) + b"\0" * (stride - 12) for p in positions)
    views = [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}]
    if stride != 12:
        views[0]["byteStride"] = stride
    accessors = [{"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3"}]
    prim = {"attributes": {"POSITION": 0}}
    binary = pos
    if indices is not None:
        fmt = {5121: "B", 5123: "H", 5125: "I"}[index_type]
        idx = struct.pack(f"<{len(indices)}{fmt}", *indices)
        idx += b"\0" * (-len(idx) % 4)
        views.append({"buffer": 0, "byteOffset": len(binary), "byteLength": len(idx)})
        accessors.append({"bufferView": 1, "componentType": index_type, "count": len(indices), "type": "SCALAR"})
        prim["indices"] = 1
        binary += idx
    doc = json.dumps({"asset": {"version": "2.0"}, "meshes": [{"primitives": [prim]}],
                      "bufferViews": views, "accessors": accessors}).encode()
    doc += b" " * (-len(doc) % 4)
    total = 12 + 8 + len(doc) + 8 + len(binary)
    return (b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(doc), 0x4E4F534A) + doc
            + struct.pack("<II", len(binary), 0x004E4942) + binary)


TRI = [(0, 0, 0), (1, 0, 0), (0, 2, 0)]


def test_indexed_mesh_and_computed_bounds():
    mesh = parse_glb(make_glb(TRI, [0, 1, 2]))
    assert mesh.triangles == 1
    assert mesh.bounds_min == (0, 0, 0) and mesh.bounds_max == (1, 2, 0)
    prim = mesh.primitives[0]
    assert prim.index_size == 2 and len(prim.positions) == 36


def test_uint_indices_and_byte_indices_widened():
    assert parse_glb(make_glb(TRI, [0, 1, 2], 5125)).primitives[0].index_size == 4
    prim = parse_glb(make_glb(TRI, [0, 1, 2], 5121)).primitives[0]
    assert prim.index_size == 2 and len(prim.indices) == 6


def test_non_indexed_and_strided_positions():
    mesh = parse_glb(make_glb(TRI, stride=16))
    assert mesh.primitives[0].indices is None and mesh.triangles == 1
    assert len(mesh.primitives[0].positions) == 36


def test_rejects_bad_files():
    with pytest.raises(GlbError):
        parse_glb(b"not a glb file at all, nope")
    with pytest.raises(GlbError):
        parse_glb(make_glb(TRI, [0, 1, 2]).replace(b"glTF", b"glTX"))
    with pytest.raises(GlbError):
        parse_glb(make_glb([], None))
