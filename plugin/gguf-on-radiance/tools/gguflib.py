"""A small GGUF reader and writer (stdlib only), enough for the skeleton and the tests.

Reads a header from any bytes-like object, so the same code serves local files and HTTP range
fetches. Tensor type 42 is Q2_0, as llama.cpp defines it."""
import mmap
import os
import re
import struct

# id: (name, values per block, bytes per block)
TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 30: ("bf16", 1, 2), 27: ("i64", 1, 8), 26: ("i32", 1, 4),
    2: ("q4_0", 32, 18), 8: ("q8_0", 32, 34), 12: ("q4_K", 256, 144), 13: ("q5_K", 256, 176),
    14: ("q6_K", 256, 210), 18: ("iq3_xxs", 256, 98), 20: ("iq4_nl", 32, 18),
    21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82), 23: ("iq4_xs", 256, 136),
    42: ("q2_0", 64, 18),
    6: ("q5_0", 32, 22), 11: ("q3_K", 256, 110), 16: ("iq2_xxs", 256, 66), 17: ("iq2_xs", 256, 74),
    29: ("iq1_m", 256, 56),
}
FLOAT_TYPES = {0: "F32", 1: "F16", 30: "BF16"}
SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
           10: "<Q", 11: "<q", 12: "<d"}
STRING, ARRAY = 8, 9


class Truncated(Exception):
    """The buffer ends inside the header (fetch more of it)."""


class _Cursor:
    def __init__(self, buf):
        self.buf, self.pos = buf, 0

    def take(self, n):
        if self.pos + n > len(self.buf):
            raise Truncated()
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def scalar(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        return bytes(self.take(self.scalar("<Q"))).decode("utf-8", "surrogateescape")

    def value(self, kind):
        if kind == STRING:
            return self.string()
        if kind == ARRAY:
            elem = self.scalar("<I")
            return [self.value(elem) for _ in range(self.scalar("<Q"))]
        return self.scalar(SCALARS[kind])


class Tensor:
    def __init__(self, name, ne, ttype, offset):
        self.name, self.ne, self.type, self.offset = name, list(ne), ttype, offset
        self.path = None

    @property
    def count(self):
        n = 1
        for d in self.ne:
            n *= d
        return n

    @property
    def nbytes(self):
        if self.type not in TYPES:
            raise ValueError(f"{self.name}: GGUF type {self.type} is not handled")
        _, block, size = TYPES[self.type]
        return self.count // block * size

    @property
    def shape(self):
        """The shape in row-major (safetensors) order."""
        return self.ne[::-1]


class Header:
    def __init__(self, buf):
        c = _Cursor(buf)
        if bytes(c.take(4)) != b"GGUF":
            raise ValueError("not a GGUF file")
        self.version = c.scalar("<I")
        n_tensors, n_kv = c.scalar("<Q"), c.scalar("<Q")
        self.kv = {}         # key -> (type, value)
        self.kv_raw = []     # the encoded KV records, for rewriting
        for _ in range(n_kv):
            start = c.pos
            key = c.string()
            kind = c.scalar("<I")
            self.kv[key] = (kind, c.value(kind))
            self.kv_raw.append(bytes(buf[start:c.pos]))
        self.tensors = {}
        for _ in range(n_tensors):
            name = c.string()
            ne = [c.scalar("<Q") for _ in range(c.scalar("<I"))]
            ttype = c.scalar("<I")
            if name in self.tensors:
                raise ValueError(f"duplicate GGUF tensor: {name}")
            self.tensors[name] = Tensor(name, ne, ttype, c.scalar("<Q"))
        self.alignment = self.get("general.alignment", 32)
        self.data_start = (c.pos + self.alignment - 1) // self.alignment * self.alignment

    def get(self, key, default=None):
        return self.kv[key][1] if key in self.kv else default


def shard_paths(path):
    m = re.search(r"-00001-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(1))
    return [f"{path[:m.start()]}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


class GGUF:
    """A local GGUF, single or split."""

    def __init__(self, path):
        self.tensors, self.kv, self._maps = {}, {}, {}
        for p in shard_paths(path):
            fd = os.open(p, os.O_RDONLY | getattr(os, "O_BINARY", 0))
            try:
                m = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            finally:
                os.close(fd)
            h = Header(m)
            for k, v in h.kv.items():
                self.kv.setdefault(k, v)
            for t in h.tensors.values():
                t.path, t.offset = p, h.data_start + t.offset
                if t.name in self.tensors:
                    raise ValueError(f"duplicate GGUF tensor: {t.name}")
                if (not 1 <= len(t.ne) <= 4 or not all(t.ne) or t.type not in TYPES
                        or t.ne[0] % TYPES[t.type][1] or t.offset + t.nbytes > len(m)):
                    raise ValueError(f"{t.name}: unsupported or incomplete GGUF tensor")
                self.tensors[t.name] = t
            self._maps[p] = m

    def get(self, key, default=None):
        return self.kv[key][1] if key in self.kv else default

    def data(self, name):
        t = self.tensors[name]
        out = self._maps[t.path][t.offset:t.offset + t.nbytes]
        if len(out) != t.nbytes:
            raise ValueError(f"{name}: the file is short")
        return out


def kv_record(key, kind, value, elem=None):
    def string(s):
        b = s.encode("utf-8", "surrogateescape")
        return struct.pack("<Q", len(b)) + b

    out = string(key) + struct.pack("<I", kind)
    if kind == STRING:
        return out + string(value)
    if kind == ARRAY:
        out += struct.pack("<IQ", elem, len(value))
        return out + b"".join(string(v) if elem == STRING else struct.pack(SCALARS[elem], v)
                              for v in value)
    return out + struct.pack(SCALARS[kind], value)


def write(path, kv_records, tensors, alignment=32):
    """tensors: iterable of (name, ne, type, data): bytes, a callable returning bytes, or None
    for a tensor left as a hole in a sparse file (reads back as zeros)."""
    tensors = list(tensors)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv_records)) + b"".join(kv_records)
    offset = 0
    for name, ne, ttype, _ in tensors:
        b = name.encode()
        head += struct.pack("<Q", len(b)) + b + struct.pack("<I", len(ne))
        head += struct.pack(f"<{len(ne)}Q", *ne) + struct.pack("<IQ", ttype, offset)
        size = Tensor(name, ne, ttype, 0).nbytes
        offset += (size + alignment - 1) // alignment * alignment
    with open(path, "xb") as f:
        f.write(head)
        f.write(b"\0" * (-len(head) % alignment))
        for name, ne, ttype, data in tensors:
            if data is None:
                size = Tensor(name, ne, ttype, 0).nbytes
                f.seek(size + (-size % alignment), os.SEEK_CUR)
                continue
            blob = data() if callable(data) else data
            if len(blob) != Tensor(name, ne, ttype, 0).nbytes:
                raise ValueError(f"{name}: wrong data size")
            f.write(blob)
            f.write(b"\0" * (-len(blob) % alignment))
        f.truncate(f.tell())
