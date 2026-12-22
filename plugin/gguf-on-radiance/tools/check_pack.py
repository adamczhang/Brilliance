#!/usr/bin/env python3
"""Check that no weight of a pack is empty.

  python3 tools/check_pack.py PACK.list PACK.rad      PACK.list: `rad-info -v PACK.rad`

A weight copied out of a sparse donor's hole is all zeros. The server loads such a pack and writes gibberish, so
tools/pack.sh runs this last. Each weight is read until a byte that isn't zero: plain ones for up to 16 MiB, quantised ones for 64 KiB."""
import re
import sys

ENTRY = re.compile(r"^\s+(\S+)\s+(\S+)\s+(\d+(?:x\d+)*)\s+[\d.]+ (?:[KMGT]i)?B\s+@(\d+)\s")
PLAIN = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4, "i64": 8}
CHUNK = 64 << 10
MOST = 16 << 20


def empty(f, offset, size):
    f.seek(offset)
    while size > 0:
        data = f.read(min(CHUNK, size))
        if not data:
            return True                 # past the end of the file
        if any(data):
            return False
        size -= len(data)
    return True


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    weights = {}
    with open(sys.argv[1]) as listing:
        for line in listing:
            m = ENTRY.match(line)
            if m:
                name, encoding, shape, offset = m.groups()
                size = PLAIN.get(encoding, 0)
                for d in shape.split("x"):
                    size *= int(d)
                weights[name] = (int(offset), min(size, MOST) or CHUNK)
    if not weights:
        sys.exit(f"{sys.argv[1]}: no weights listed (it wants rad-info -v)")
    with open(sys.argv[2], "rb", buffering=0) as f:
        order = sorted(weights.items(), key=lambda w: w[1])     # in file order, for a hard disk
        bad = [name for name, (offset, size) in order if empty(f, offset, size)]
    if bad:
        sys.exit(f"{sys.argv[2]}: {len(bad)} of {len(weights)} weights are all zeros, such as {', '.join(bad[:5])}")
    print(f"{len(weights)} weights, none of them empty")


if __name__ == "__main__":
    main()
