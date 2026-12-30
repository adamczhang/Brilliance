#!/usr/bin/env python3
"""Regression protection for stand-alone KTQ bundle port failures (host-only, static).

Two failures seen while porting keptn42's radiance-ktq into a stand-alone package:
  - The OOT tree vendors libr4d's PPC mailbox headers at plugin/ktq/common/r4d/. When those copies
    drift from libr4d/r4d_mbsec.h and libr4d/r4d_brt_mailbox.h (or r4d_ppc_section.h guards the
    include with an __has_include of ../../../../libr4d/... that is false in a stand-alone
    package), KTQ_PPC_SECTIONS silently turns off on Windows.
  - A gfx12 build that did not actually compile the PPC section path still loads, but its
    libr4d_nemochonk.dll and libr4d_museglimmer.dll lack the rad_ppc_open_gates export the engine
    calls when a job aborts. TP2 then hangs instead of recovering.

This test reads headers and PE export tables statically with the standard library: no HIP, no
device setup and no DLL loading. On a host-only build the DLL stage is skipped; on a HIP gfx12
build CMake passes both target DLLs with --dll and both must export rad_ppc_open_gates.
"""
import argparse
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DLLS = []
VENDOR_DIR = Path('plugin/ktq/common/r4d')
ORIGINAL_DIR = Path('libr4d')
MAILBOX_HEADERS = ('r4d_mbsec.h', 'r4d_brt_mailbox.h')
REQUIRED_EXPORTS = ('libr4d_nemochonk.dll', 'libr4d_museglimmer.dll')
EXPORT_SYMBOL = 'rad_ppc_open_gates'


def vendored_header_errors(root):
    """Return errors for vendored mailbox headers that drifted or were half-vendored."""
    errors = []
    vendor = root / VENDOR_DIR
    original = root / ORIGINAL_DIR
    present = [name for name in MAILBOX_HEADERS if (vendor / name).is_file()]
    if not present:
        return errors
    if len(present) != len(MAILBOX_HEADERS):
        missing = [name for name in MAILBOX_HEADERS if name not in present]
        errors.append('half-vendored mailbox headers under %s: missing %s'
                      % (vendor.as_posix(), ', '.join(missing)))
    for name in present:
        src = original / name
        dst = vendor / name
        if not src.is_file():
            errors.append('no libr4d original for vendored %s (expected %s)'
                          % (dst.as_posix(), src.as_posix()))
        elif src.read_bytes() != dst.read_bytes():
            errors.append('vendored %s differs from %s' % (dst.as_posix(), src.as_posix()))
    section = vendor / 'r4d_ppc_section.h'
    if section.is_file():
        text = section.read_text(encoding='utf-8')
        if '__has_include' in text and 'libr4d/r4d_mbsec.h' in text:
            errors.append('%s still uses an __has_include fallback to ../libr4d/r4d_mbsec.h, '
                          'which is false in a stand-alone package' % section.as_posix())
        if '#include "r4d_mbsec.h"' not in text:
            errors.append('%s does not include the vendored r4d_mbsec.h' % section.as_posix())
    return errors


def parse_pe_exports(data, label='<bytes>'):
    """Return {name: (function_rva, export_rva, export_size)} from PE image bytes."""
    def bad(msg):
        raise ValueError('%s: %s' % (label, msg))

    if len(data) < 0x40 or data[:2] != b'MZ':
        bad('not a PE file (missing MZ)')
    pe_off, = struct.unpack_from('<I', data, 0x3C)
    if pe_off + 24 > len(data) or data[pe_off:pe_off + 4] != b'PE\0\0':
        bad('missing PE signature')
    coff = pe_off + 4
    nsec, = struct.unpack_from('<H', data, coff + 2)
    size_opt, = struct.unpack_from('<H', data, coff + 16)
    opt = coff + 20
    if opt + size_opt > len(data):
        bad('truncated optional header')
    magic, = struct.unpack_from('<H', data, opt)
    if magic == 0x20B:
        nrva_off, dd_off = opt + 108, opt + 112
    elif magic == 0x10B:
        nrva_off, dd_off = opt + 92, opt + 96
    else:
        bad('unknown optional header magic 0x%x' % magic)
    nrva, = struct.unpack_from('<I', data, nrva_off)
    if nrva == 0 or dd_off + 8 > opt + size_opt:
        bad('no export data directory')
    exp_rva, exp_size = struct.unpack_from('<II', data, dd_off)
    if not exp_rva:
        bad('empty export directory RVA')
    sec_off = opt + size_opt
    if sec_off + 40 * nsec > len(data):
        bad('truncated section table')
    sections = []
    for i in range(nsec):
        s = sec_off + 40 * i
        vsize, va, rawsize, rawptr = struct.unpack_from('<IIII', data, s + 8)
        sections.append((va, max(vsize, rawsize), rawsize, rawptr))

    def rva_to_off(rva, need=1):
        for va, span, rawsize, rawptr in sections:
            if va <= rva < va + span:
                delta = rva - va
                if delta + need > rawsize:
                    bad('RVA 0x%x is outside raw section data' % rva)
                return rawptr + delta
        bad('RVA 0x%x is not in any section' % rva)

    exp = rva_to_off(exp_rva, 40)
    nfuncs, nnames, funcs_rva, names_rva, ords_rva = struct.unpack_from('<IIIII', data, exp + 20)
    funcs = [struct.unpack_from('<I', data, rva_to_off(funcs_rva + 4 * i, 4))[0]
             for i in range(nfuncs)]
    exports = {}
    for i in range(nnames):
        name_rva, = struct.unpack_from('<I', data, rva_to_off(names_rva + 4 * i, 4))
        ordinal, = struct.unpack_from('<H', data, rva_to_off(ords_rva + 2 * i, 2))
        noff = rva_to_off(name_rva)
        end = data.find(b'\0', noff)
        if end < 0:
            bad('unterminated export name at 0x%x' % name_rva)
        name = data[noff:end].decode('ascii', errors='replace')
        exports[name] = (funcs[ordinal] if ordinal < len(funcs) else 0, exp_rva, exp_size)
    return exports


def pe_exports(path):
    """Read a PE file and return its export directory entries."""
    return parse_pe_exports(Path(path).read_bytes(), str(path))


def dll_export_errors(dlls):
    """Check that both named KTQ kernels really export rad_ppc_open_gates."""
    errors = []
    by_name = {Path(p).name.lower(): Path(p) for p in dlls}
    missing = [name for name in REQUIRED_EXPORTS if name.lower() not in by_name]
    if missing:
        errors.append('missing gfx12 KTQ DLL argument(s): %s' % ', '.join(missing))
    for name in REQUIRED_EXPORTS:
        path = by_name.get(name.lower())
        if path is None:
            continue
        if not path.is_file():
            errors.append('%s does not exist' % path.as_posix())
            continue
        try:
            exports = pe_exports(path)
        except (OSError, ValueError, struct.error) as e:
            errors.append('cannot read PE exports of %s: %s' % (path.as_posix(), e))
            continue
        entry = exports.get(EXPORT_SYMBOL)
        if entry is None:
            errors.append('%s does not export %s' % (path.as_posix(), EXPORT_SYMBOL))
        elif entry[0] == 0:
            errors.append('%s exports %s with a null function RVA' % (path.as_posix(), EXPORT_SYMBOL))
        elif entry[1] <= entry[0] < entry[1] + entry[2]:
            errors.append('%s forwards %s instead of defining it' % (path.as_posix(), EXPORT_SYMBOL))
    return errors


def make_fixture_pe(names):
    """Minimal PE32+ with one .edata section exporting names (for parser self-tests)."""
    hdr = bytearray(0x400)
    hdr[0:2] = b'MZ'
    struct.pack_into('<I', hdr, 0x3C, 0x80)
    hdr[0x80:0x84] = b'PE\0\0'
    struct.pack_into('<HHIIIHH', hdr, 0x84, 0x8664, 1, 0, 0, 0, 0xF0, 0x2022)
    opt = 0x98
    struct.pack_into('<H', hdr, opt, 0x20B)
    struct.pack_into('<I', hdr, opt + 108, 16)
    struct.pack_into('<II', hdr, opt + 112, 0x1000, 0x100)
    sec = opt + 0xF0
    hdr[sec:sec + 8] = b'.edata\0\0'
    struct.pack_into('<IIII', hdr, sec + 8, 0x100, 0x1000, 0x200, 0x400)
    body = bytearray(0x200)
    strings = bytearray()
    name_rvas = []
    str_off = 40 + 4 * len(names) + 4 * len(names) + 2 * len(names)
    for name in names:
        name_rvas.append(0x1000 + str_off + len(strings))
        strings += name.encode('ascii') + b'\0'
    struct.pack_into('<IIIII', body, 20, len(names), len(names),
                     0x1000 + 40, 0x1000 + 40 + 4 * len(names),
                     0x1000 + 40 + 8 * len(names))
    for i, rva in enumerate(name_rvas):
        struct.pack_into('<I', body, 40 + 4 * i, 0x2000 + 4 * i)
        struct.pack_into('<I', body, 40 + 4 * len(names) + 4 * i, rva)
        struct.pack_into('<H', body, 40 + 8 * len(names) + 2 * i, i)
    body[str_off:str_off + len(strings)] = strings
    return bytes(hdr + body)


class BundlePortTest(unittest.TestCase):
    def test_hy4_fused_cache_store_uses_windows_schema(self):
        folder = ROOT / "plugin/ktq/plugins/hyv4flash_ktq"
        for stem in ("attn", "dfly"):
            source = (folder / f"hyv4flash_{stem}.h").read_text(encoding="utf-8")
            calls = source.split('mk_opt(b, "mla_row_norm_rope_store",')[1:]
            self.assertEqual(len(calls), 2, stem)
            for call in calls:
                params = call.split("},", 1)[0]
                self.assertIn('RAD_STR("dtype", "bf16")', params)
                self.assertNotIn('"kv_dtype"', params)

    def test_pe_parser_reads_real_export_entries(self):
        with self.subTest('with symbol'):
            pe = make_fixture_pe(('other_export', EXPORT_SYMBOL))
            exports = parse_pe_exports(pe)
            self.assertIn(EXPORT_SYMBOL, exports)
            self.assertEqual(exports[EXPORT_SYMBOL][0], 0x2004)
        with self.subTest('without symbol'):
            pe = make_fixture_pe(('only_this_export',))
            self.assertNotIn(EXPORT_SYMBOL, parse_pe_exports(pe))
        with self.subTest('not a PE'):
            with self.assertRaises(ValueError):
                parse_pe_exports(b'MZ' + b'\0' * 100)

    def test_vendored_mailbox_headers_match_libr4d(self):
        errors = vendored_header_errors(ROOT)
        self.assertEqual(errors, [], '\n'.join(errors))

    def test_dll_export_check_detects_missing_symbol(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            good = folder / REQUIRED_EXPORTS[0]
            bad = folder / REQUIRED_EXPORTS[1]
            good.write_bytes(make_fixture_pe((EXPORT_SYMBOL,)))
            bad.write_bytes(make_fixture_pe(('unrelated_export',)))
            errors = dll_export_errors((good, bad))
            self.assertEqual(len(errors), 1)
            self.assertIn('does not export %s' % EXPORT_SYMBOL, errors[0])
            self.assertIn(bad.name, errors[0])
            bad.write_bytes(make_fixture_pe((EXPORT_SYMBOL,)))
            self.assertEqual(dll_export_errors((good, bad)), [])

    def test_dll_exports_if_passed(self):
        if not DLLS:
            self.skipTest('no gfx12 KTQ DLLs passed (host-only build)')
        errors = dll_export_errors(DLLS)
        self.assertEqual(errors, [], '\n'.join(errors))


def main(argv=None):
    global ROOT, DLLS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', default=str(ROOT),
                        help='source tree root (default: this test\'s tree)')
    parser.add_argument('--dll', action='append', default=[],
                        help='gfx12 KTQ kernel DLL to check; repeat for both kernels')
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    ROOT = Path(args.root)
    DLLS = args.dll
    result = unittest.main(argv=[sys.argv[0]], verbosity=2, exit=False).result
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
