"""Audit the Windows delta against its embedded Radiance pin, offline."""

import argparse
import ast
from collections import Counter
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llp64_sweep import sweep


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'win/cmake'))
from private_overlay import VERSION_PATH, check_peers, overlay_map, review_id


MERGES = ('9a6bb337e4ab7472030345dd62f022392780e55e', '1b2d430c931c18fc7fdf8c7d72267f6f7409c24b',
          'c0f7fc79d24e379517f448a548a452af8999ade3', 'b447030afab4476d4b5c15f74e0b05b09a0b32eb')
CLASSES = ('exact sweep', 'portable carry', 'native seam', 'project adaptation', 'generated input', 'product')
# Assignments for the files the public snapshot leaves out (win/investigations/release/make-snapshot.py's
# EXCLUDE): private like them, so the shipped ledger names none (win/tests/public_tree_test.py).
INTERNAL_PATHS = 'win/investigations/upstream-paths-internal.tsv'
SOURCES = {'radiance', 'brilliance', 'third-party', 'hy4flash', 'generated', 'ktq', 'ernie55', 'qwen4',
           'looper', 'pp2xtp2', 'opencast', 'nemochonk', 'pearcenator', 'radiance-mesh'}


def git(*args, data=None):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=ROOT, input=data,
                                   env=dict(os.environ, GIT_NO_LAZY_FETCH='1', GIT_ALLOW_PROTOCOL=''))


def catalog(ref):
    rows = git('ls-tree', '-rz', ref).decode().split('\0')
    return {path: tuple(meta.split()) for meta, path in (row.split('\t', 1) for row in rows if row)}


def index_catalog():
    result = {}
    for row in git('ls-files', '--stage', '-z').decode().split('\0'):
        if row:
            meta, path = row.split('\t', 1)
            mode, oid, stage = meta.split()
            if stage != '0':
                raise ValueError(f'unmerged index: {path}')
            result[path] = (mode, 'commit' if mode == '160000' else 'blob', oid)
    return result


def blobs(ids):
    ids = sorted(set(ids))
    raw = git('cat-file', '--batch', data=''.join(key + '\n' for key in ids).encode())
    result = {}
    pos = 0
    for key in ids:
        end = raw.index(b'\n', pos)
        blob, kind, size = raw[pos:end].decode().split()
        if blob != key or kind != 'blob':
            raise ValueError(f'expected blob {key}')
        pos = end + 1
        result[key] = raw[pos:pos + int(size)]
        pos += int(size) + 1
    return result


def differences(before, after):
    return {path: 'D' if path not in after else 'A' if path not in before else 'M'
            for path in sorted(before.keys() | after.keys()) if before.get(path) != after.get(path)}


def exact_sweeps(before, after, changed):
    paths = [path for path, state in changed.items() if state == 'M' and before[path][:2] == after[path][:2]
             and re.fullmatch(r'(lib[^/]*|kernelcommon)/.*\.(cpp|c|cc|cxx|h|hpp|hip|inl|hh|cuh)', path)]
    content = blobs(tree[path][2] for path in paths for tree in (before, after))
    return {path for path in paths if sweep(content[before[path][2]].decode()).encode() == content[after[path][2]]}


def history():
    result = {}
    for merge in MERGES:
        base = git('merge-base', merge + '^1', merge + '^2').decode().strip()
        local, incoming = (set(git('diff', '--no-renames', '--no-ext-diff', '--no-textconv', '--name-only',
                                   '-z', base, merge + parent).decode().split('\0')) - {''} for parent in ('^1', '^2'))
        result[merge] = dict(base=base, incoming=len(incoming), both=sorted(local & incoming))
    return result


def records(after, name, fields, *private):
    """One ledger's rows by key: win/upstream/upstream-NAME.tsv, which ships, then any private ledgers."""
    result = {}
    for ledger in (f'win/upstream/upstream-{name}.tsv', *private):
        stream = io.StringIO(git('cat-file', 'blob', after[ledger][2]).decode())
        rows = csv.DictReader(stream, delimiter='\t', quoting=csv.QUOTE_NONE)
        if rows.fieldnames != fields.split():
            raise ValueError(f'{ledger}: expected columns {fields}')
        for row in rows:
            key = row.pop(rows.fieldnames[0])
            if not key or key in result or None in row or not all(value and value.strip() for value in row.values()):
                raise ValueError(f'{ledger}:{rows.line_num}: duplicate key or missing field: {key}')
            result[key] = row
    return result


def classify(changed, mechanical, rules, paths, errors):
    used = set()
    if mechanical and 'sweep' not in rules:
        errors.append('missing exact sweep rule')
    for path, state in changed.items():
        if path in mechanical:
            used.add('sweep')
        elif path not in paths:
            errors.append(f'unclassified {state}: {path}')
        else:
            entry = paths[path]
            used.add(entry['rule'])
            if (entry['rule'] not in rules or entry['rule'] == 'sweep' or entry['state'] != state
                    or set(entry['source'].split('+')) - SOURCES):
                errors.append(f'invalid assignment for {state}: {path}')
    for path in sorted(paths.keys() - (changed.keys() - mechanical)):
        errors.append(f'stale exception: {path}')
    for name, rule in rules.items():
        if name not in used or rule['class'] not in CLASSES or (rule['class'] == 'exact sweep') != (name == 'sweep'):
            errors.append(f'stale or invalid rule: {name}')
        peers = rule['review_with'].split()
        if not peers or len(set(peers)) != len(peers) or name in peers or set(peers) - rules.keys():
            errors.append(f'invalid review dependencies: {name}: {peers}')


def check_pairs(before, after, pairs, errors):
    for path, record in pairs.items():
        if path not in after:
            errors.append(f'missing pair: {path} ({record["review"]})')
            continue
        head = after[path][2]
        if path == VERSION_PATH:
            head = review_id(path, git('cat-file', 'blob', head))
        if record['head'] != head or record['base'] != (before[path][2] if path in before else '-'):
            errors.append(f'changed paired input: {path}; review {record["review"]}')


def collective_entries(text):
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    text = re.sub(r'RAD_AR_FN\((\w+)\)', r'r4d_\1', text).replace('RAD_AR_AR8SET_T', 'R4DAr8Settings')
    text = text.replace('__attribute__((visibility("default")))', '')
    definitions = re.findall(r'extern "C"\s+(long\s+long|\w+)\s+(r4d_\w+)\s*\(([^;{}]*)\)\s*\{', text)
    return {name: (result, re.findall(r'\w+|\S', args)) for result, name, args in definitions}


def check_transport(text, errors):
    common = collective_entries(text('kernelcommon/rad_ar_entry.h'))
    windows = collective_entries(text('libr4d/r4d_ar_entry.hip'))
    # Windows retains mailbox allocations for the lifetime of a group.
    # The optional 2.14 park/restore hooks belong to the upstream backend.
    windowed = {'r4d_ar_park', 'r4d_ar_parked_bytes', 'r4d_ar_restore',
                'r4d_ar_init_windows', 'r4d_ar_instance_whole', 'r4d_ar_row_decl_ok',
                'r4d_rad_ar_win_init', 'r4d_rad_ar_win_host_init', 'r4d_rad_ar_ln_win_init',
                'r4d_rad_ar_ln_win_host_init', 'r4d_rad_ar_hc_wide_win_init', 'r4d_rad_ar_hc_wide_win_host_init',
                # ABI 51 uses a windowed init for this Linux-only fused collective.
                # Windows keeps the unfused native transport and quantization rows.
                'r4d_rad_ar_rmsnorm_had_quant_i8g_4rank',
                # Radiance 2.12.0's post-norm sandwich forms write peers on the wide transport; Windows
                # fences their kernels and rows and keeps the host-mailbox exchange.
                'r4d_rad_ar_rmsnorm_post_had_quant_i8g_2rank', 'r4d_rad_ar_rmsnorm_post_had_quant_i8g_4rank'}
    if len(common.keys() & windows.keys()) != 40 or common.keys() - windows.keys() != windowed:
        errors.append('collective entry coverage changed: review common definitions and Windows windowed exceptions')
    for name in sorted(common.keys() & windows.keys()):
        if common[name] != windows[name]:
            errors.append(f'collective entry mismatch: {name}')

    def ordered(path, *steps):
        source = re.sub(r'/\*.*?\*/|//[^\n]*', '', text(path), flags=re.S)
        rest = ''.join(source.split())
        for step in steps:
            _, match, rest = rest.partition(''.join(step.split()))
            if not match:
                errors.append(f'ranged copy drift: {path}: expected {step}')
                break

    ordered('core/device/device.h', 'struct RadCopyRange { int64_t src; int64_t dst; int64_t bytes; };',
            'int rad_memcpy_ranges_async(', 'const RadCopyRange* ranges, int n, RadStream s)')
    ordered('core/device/dispatch.cpp', 'dev() { return brl::brt::device().ops; }',
            'int rad_memcpy_ranges_async(', 'return dev()->memcpy_ranges_async(dst, src, prefix, ranges, n, s);')
    ordered('core/device/host.cpp', 'case Task::Ranges:', 'std::memcpy(t.dst, t.src, (size_t)t.a);',
            't.dst + r[i].dst', 't.src + r[i].src', '(size_t)r[i].bytes', 'int h_memcpy_ranges_async(',
            'prefix & 15', 't.kind = Task::Ranges;', 't.a = prefix;', 't.b = n;', 't.aux = ranges;',
            'return stream_push((HostStream*)st, t);')
    ordered('win/brt/hip_device.cpp', 'int n_memcpy_ranges_async(', 'prefix & 15', '!host_readable(ranges)',
            '(r.src | r.dst | r.bytes) & 3', 'vm_backed(d + ranges[i].dst', 'vm_backed(f + ranges[i].src',
            'hipStream_t hs = (hipStream_t)s;', 'bool kernel = copy_kernels();',
            'kd = kernel_addr(d, 0, s, dvm);', 'ks = kd ? kernel_addr(f, 0, s, svm) : nullptr;',
            'kernel_addr(ranges, (int64_t)n * (int64_t)sizeof(RadCopyRange), s)', 'if (kernel)',
            'brl_hip_copy_ranges(const_cast<void*>(kd), ks, (uint64_t)part_prefix, on_card, count, s)',
            'return RAD_OK;',
            'hipMemcpyAsync(d, f, (size_t)prefix, hipMemcpyDefault, hs)', 'cs + cb == r.src && cd + cb == r.dst',
            'hipMemcpyAsync(d + cd, f + cs, (size_t)cb, hipMemcpyDefault, hs)',
            'ops.memcpy_ranges_async = n_memcpy_ranges_async;')
    ordered('win/device/hip_copy.hip', 'void brl_copy_ranges(', 'if (blockIdx.x < prefix_blocks)',
            'r[blockIdx.x - prefix_blocks]', 'src16 + g.src', 'dst16 + g.dst', 'g.bytes / 4',
            'int brl_hip_copy_ranges(', 'prefix / 16', 'OnStreamCard on((void*)stream);',
            'hipLaunchKernelGGL(brl_copy_ranges,', '(hipStream_t)stream,', 'n16, (unsigned)pb, ranges);')


def project_map(script):
    return {node.targets[0].id: ast.literal_eval(node.value) for node in ast.parse(script).body
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ('IN_PLACE', 'OVERRIDES', 'BASE')}


def check_projects(before, after, paths, pairs, errors):
    projects = {path.split('/')[1] for path in after if re.fullmatch(r'plugin/[^/]+/UPSTREAM\.md', path)}
    overlays = ('ernie55', 'qwen4')
    inputs = ['win/investigations/UPSTREAMS.md', *(f'plugin/{project}/UPSTREAM.md' for project in projects),
              *(f'plugin/{project}/{name}' for project in overlays for name in ('merge_upstream.py', 'overlay.tsv'))]
    content = blobs(after[path][2] for path in inputs)

    def text(path):
        return content[after[path][2]].decode()

    watch = text(inputs[0])
    recorded = set(re.findall(r'\(\.\./\.\./plugin/([^/]+)/UPSTREAM\.md\)', watch))
    for project in sorted(projects ^ recorded):
        errors.append(f'watch list and project records disagree: {project}')
    def plugin_roots(tree):
        return {path.split('/')[1] for path in tree if re.match(r'plugin/[^/]+/', path)}

    for project in sorted(plugin_roots(after) - plugin_roots(before) - projects):
        errors.append(f'missing project record for plugin/{project}')
    for project in sorted(projects):
        record = f'plugin/{project}/UPSTREAM.md'
        url = re.search(r'https://(?:(?:github\.com|codeberg\.org|(?:git\.radiance\.stilldeadco\.de|git\.stilldeadco\.de)|huggingface\.co)/[\w.-]+/[\w.-]+|api-docs\.deepseek\.com/guides/computer_use)', text(record))
        if not url or not re.search(r'(?m)^\| [^|]+\| ' + re.escape(url[0]) + r'(?=/|\s)', watch):
            errors.append(f'project missing from watch list: {record}')

    required = {'kernelcommon/rad_ar_entry.h', 'libr4d/r4d_ar_entry.hip', 'core/device/aql_blit.hip',
                'win/device/hip_copy.hip', 'libr4d/r4d_rows.cpp', 'libr4d/r4d_keyed.hip'}
    required.update(path for path in after if re.fullmatch(r'(libr4d|kernelcommon)/[^/]+\.(h|inc)', path))
    transport = {'kernelcommon/rad_ar_entry.h', 'libr4d/r4d_ar_entry.hip', 'core/device/device.h',
                 'core/device/dispatch.cpp', 'core/device/host.cpp', 'win/brt/hip_device.cpp', 'win/device/hip_copy.hip'}
    if transport <= after.keys():
        content.update(blobs(after[path][2] for path in transport))
        check_transport(text, errors)
    else:
        errors.append(f'missing transport inputs: {sorted(transport - after.keys())}')
    for project in overlays:
        home = f'plugin/{project}/'
        script = home + 'merge_upstream.py'
        declarations = project_map(text(script))
        if declarations['BASE'] not in text(home + 'UPSTREAM.md'):
            errors.append(f'{script}: base does not match project record')
        in_place = {path for path, entry in paths.items() if project in entry['source'].split('+')
                    and not path.startswith(home)}
        for path in sorted(in_place ^ set(declarations['IN_PLACE'])):
            errors.append(f'{project}: in-place mapping mismatch: {path}')
        for path in sorted(in_place - after.keys()):
            errors.append(f'{project}: missing in-place file: {path}')
        overrides = {home + 'libr4d/' + name for name in declarations['OVERRIDES']}
        for path in sorted(overrides ^ {path for path in after if path.startswith(home + 'libr4d/')}):
            errors.append(f'{project}: override mapping mismatch: {path}')
        mapped, _, private = overlay_map(project, text(home + 'overlay.tsv'))
        check_peers(private, set(declarations['OVERRIDES']), after.__contains__)
        generator = home + 'make_rows.py'
        if (project == 'qwen4' or generator in after) and generator not in mapped:
            errors.append(f'{project}: missing overlay generator')
        required.update(mapped)
    for path in sorted(required ^ pairs.keys()):
        errors.append(f'missing or stale pair record: {path}')


def audit(after, head, measure=False, history_requested=False):
    cmake = git('cat-file', 'blob', after['win/cmake/RadWindows.cmake'][2]).decode()
    pins = re.findall(r'(?m)^\s*set\(BRILLIANCE_UPSTREAM\s+"(\S+) ([0-9a-f]{40})"', cmake)
    if len(pins) != 1:
        raise ValueError('expected one BRILLIANCE_UPSTREAM pin')
    version, base = pins[0]
    if git('merge-base', base, head).decode().strip() != base:
        raise ValueError(f'{base} is not an ancestor of {head}')
    before = catalog(base)
    changed = differences(before, after)
    mechanical = exact_sweeps(before, after, changed)
    counts = Counter(changed.values())
    counts['='] = len(after) - counts['A'] - counts['M']
    report = dict(base=base, version=version, head=head, counts=counts, changed=changed, sweeps=sorted(mechanical))
    if history_requested:
        report['history'] = history()
    if not measure:
        errors = []
        rules = records(after, 'rules', 'rule class subsystem reason test review_with')
        paths = records(after, 'paths', 'path state rule source', INTERNAL_PATHS)
        pairs = records(after, 'pairs', 'path base head review')
        classify(changed, mechanical, rules, paths, errors)
        check_pairs(before, after, pairs, errors)
        check_projects(before, after, paths, pairs, errors)
        report.update(rules=rules, assignments=paths, pairs=pairs, errors=errors)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--measure', metavar='REF', help='measure a historical commit without enforcing current rules')
    source.add_argument('--index', action='store_true', help='check staged files instead of HEAD')
    parser.add_argument('--history', action='store_true', help='also compute the four historic merge intersections')
    parser.add_argument('--json', type=Path, help='write the complete inventory to this file')
    args = parser.parse_args()
    head = git('rev-parse', '--verify', '--end-of-options', (args.measure or 'HEAD') + '^{commit}').decode().strip()
    report = audit(index_catalog() if args.index else catalog(head), head, bool(args.measure), args.history)
    counts = report['counts']
    if args.index:
        report['head'] = f'index over {head}'
    print(f'{report["version"]} {report["base"]} -> {report["head"]}: {counts["="]} identical, '
          f'{counts["M"]} modified, {counts["D"]} deleted, {counts["A"]} new; {len(report["sweeps"])} exact sweeps')
    for merge, row in report.get('history', {}).items():
        print(f'{merge[:9]}: {row["incoming"]} incoming, {len(row["both"])} both')
    if args.json:
        args.json.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    for error in report.get('errors', []):
        print(error, file=sys.stderr)
    return int(bool(report.get('errors')))


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f'upstream inventory: {error}')
