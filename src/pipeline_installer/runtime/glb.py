"""Minimal GLB reader: triangle geometry only, enough to preview a generated model."""
from __future__ import annotations

import json
import struct
from array import array
from dataclasses import dataclass
from pathlib import Path

FLOAT = 5126
INDEX_SIZES = {5121: 1, 5123: 2, 5125: 4}  # unsigned byte / short / int
TRIANGLES = 4


class GlbError(RuntimeError):
    pass


@dataclass
class Primitive:
    positions: bytes  # tightly packed float32 xyz
    indices: bytes | None  # tightly packed uint16 or uint32, or None to draw the vertices in order
    index_size: int  # 2 or 4
    count: int  # number of indices (or vertices when there are no indices)


@dataclass
class Mesh:
    primitives: list[Primitive]
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]

    @property
    def triangles(self) -> int:
        return sum(p.count for p in self.primitives) // 3


def _read_chunks(data: bytes) -> tuple[dict, bytes]:
    if len(data) < 20 or data[:4] != b"glTF":
        raise GlbError("This is not a GLB file.")
    version, length = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise GlbError(f"Unsupported GLB version {version}.")
    doc: dict | None = None
    binary = b""
    pos = 12
    end = min(length, len(data))
    while pos + 8 <= end:
        size, kind = struct.unpack_from("<II", data, pos)
        body = data[pos + 8:pos + 8 + size]
        if kind == 0x4E4F534A:  # JSON
            doc = json.loads(body.decode("utf-8"))
        elif kind == 0x004E4942 and not binary:  # BIN
            binary = body
        pos += 8 + size + (-size % 4)
    if doc is None:
        raise GlbError("The GLB file has no scene description.")
    return doc, binary


def _accessor(doc: dict, binary: bytes, index: int, elem_size: int) -> tuple[bytes, dict]:
    acc = doc["accessors"][index]
    if "bufferView" not in acc or "sparse" in acc:
        raise GlbError("Unsupported GLB data layout.")
    view = doc["bufferViews"][acc["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise GlbError("External buffers are not supported.")
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = view.get("byteStride") or elem_size
    count = acc["count"]
    last = start + (count - 1) * stride + elem_size if count else start
    if last > len(binary):
        raise GlbError("The GLB file is truncated.")
    if stride == elem_size:
        return binary[start:start + count * elem_size], acc
    return b"".join(binary[start + i * stride:start + i * stride + elem_size] for i in range(count)), acc


def _bounds(positions: bytes, acc: dict) -> tuple[list[float], list[float]]:
    if "min" in acc and "max" in acc:
        return list(acc["min"]), list(acc["max"])
    values = array("f")
    values.frombytes(positions)
    lo = [min(values[axis::3]) for axis in range(3)]
    hi = [max(values[axis::3]) for axis in range(3)]
    return lo, hi


def parse_glb(data: bytes) -> Mesh:
    doc, binary = _read_chunks(data)
    prims: list[Primitive] = []
    lo = [float("inf")] * 3
    hi = [float("-inf")] * 3
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            if prim.get("mode", TRIANGLES) != TRIANGLES or "POSITION" not in prim.get("attributes", {}):
                continue
            positions, pacc = _accessor(doc, binary, prim["attributes"]["POSITION"], 12)
            if pacc.get("componentType") != FLOAT or pacc.get("type") != "VEC3":
                raise GlbError("Compressed or quantized geometry is not supported.")
            if not pacc["count"]:
                continue
            if "indices" in prim:
                iacc = doc["accessors"][prim["indices"]]
                size = INDEX_SIZES.get(iacc.get("componentType"))
                if size is None:
                    raise GlbError("Unsupported index type.")
                raw, _ = _accessor(doc, binary, prim["indices"], size)
                if size == 1:  # GL has no byte indices on every path; widen
                    raw, size = array("H", list(raw)).tobytes(), 2
                p = Primitive(positions, raw, size, iacc["count"])
            else:
                p = Primitive(positions, None, 4, pacc["count"])
            p.count -= p.count % 3
            if not p.count:
                continue
            plo, phi = _bounds(positions, pacc)
            lo = [min(a, b) for a, b in zip(lo, plo)]
            hi = [max(a, b) for a, b in zip(hi, phi)]
            prims.append(p)
    if not prims:
        raise GlbError("The model has no triangles to show.")
    return Mesh(prims, tuple(lo), tuple(hi))


def load_glb(path: Path) -> Mesh:
    try:
        return parse_glb(Path(path).read_bytes())
    except OSError as exc:
        raise GlbError(f"Could not read the model file: {exc}") from exc
    except (KeyError, IndexError, ValueError, struct.error) as exc:
        raise GlbError("The model file is damaged or unsupported.") from exc
