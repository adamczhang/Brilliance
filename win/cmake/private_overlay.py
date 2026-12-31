"""Validate a private libr4d map against the reviewed Git blobs, then stage it without Git."""

import csv
import hashlib
from pathlib import Path
import re
import subprocess
import sys

VERSION_PATH = 'win/cmake/RadWindows.cmake'


def blob_id(data):
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()


def review_id(path, data):
    if path != VERSION_PATH:
        return blob_id(data)
    normalized, count = re.subn(rb'(?m)^(set\(BRILLIANCE_VERSION ")(?:\d{4}\.\d{2}\.\d{2}|2026\.12\.(?:18|30)-r2)(" CACHE INTERNAL )',
                                rb'\g<1>YYYY.MM.DD\g<2>', data)
    if count != 1:
        raise ValueError(f'expected one release date in {path}')
    return 'date-normalized:' + blob_id(normalized)


def overlay_map(project, text):
    home = f'plugin/{project}/'
    lines = text.splitlines()
    if not lines or lines[0] != 'role\tpath\treason':
        raise ValueError('expected overlay columns: role, path, reason')
    inputs = {home + 'overlay.tsv'}
    staged = {}
    private = {}
    for line in lines[1:]:
        role, path, reason = line.split('\t')
        if not reason.strip() or not re.fullmatch(r'[\w.-]+(?:/[\w.-]+)*', path, re.ASCII) or any(
                part in ('.', '..') or part.endswith('.') for part in path.split('/')):
            raise ValueError(f'invalid path or missing reason: {line}')
        if path in inputs:
            raise ValueError(f'duplicate input: {path}')
        inputs.add(path)
        name = path.split('/')[-1]
        if role == 'dependency':
            if not path.startswith(('abi/', 'kernelcommon/', 'cmake/', 'win/cmake/', 'win/compat/')) and path not in (
                    'CMakeLists.txt', 'libr4d/r4d_rows.cpp', home + 'make_rows.py', home + f'libr4d_{project}/CMakeLists.txt'):
                raise ValueError(f'invalid dependency: {path}')
            continue
        if role == 'base':
            expected = f'libr4d/{name}'
        elif role in ('override', 'private'):
            expected = home + 'libr4d/' + name
            private[name] = role
            if role == 'override':
                if f'libr4d/{name}' in inputs:
                    raise ValueError(f'duplicate stock peer: {name}')
                inputs.add(f'libr4d/{name}')
        elif role == 'rows':
            expected = home + f'libr4d_{project}/r4d_{project}_rows.cpp'
        else:
            raise ValueError(f'unknown role: {role}')
        if path != expected or name.casefold() in staged:
            raise ValueError(f'unmapped or duplicate output: {path}')
        staged[name.casefold()] = path
    if len({path.casefold() for path in inputs}) != len(inputs):
        raise ValueError('case-insensitive duplicate input')
    rows = f'r4d_{project}_rows.cpp'
    if staged.get(rows) != home + f'libr4d_{project}/{rows}' or 'libr4d/r4d_rows.cpp' not in inputs:
        raise ValueError('missing rows or their stock input')
    return inputs, staged, private


def check_peers(private, actual, exists):
    if actual != private.keys():
        raise ValueError(f'unmapped or missing overrides: {sorted(actual ^ private.keys())}')
    for name, role in private.items():
        peer = f'libr4d/{name}'
        if exists(peer) != (role == 'override'):
            raise ValueError(f'orphan override or unexplained replacement: {name}')


def prepare(root, project):
    home = root / 'plugin' / project
    inputs, staged, private = overlay_map(project, (home / 'overlay.tsv').read_text(encoding='utf-8'))
    actual = {item.name for item in (home / 'libr4d').iterdir()}
    check_peers(private, actual, lambda path: (root / path).exists())
    pairs = root / 'win/upstream/upstream-pairs.tsv'
    with pairs.open(encoding='utf-8', newline='') as stream:
        pins = {}
        for row in csv.DictReader(stream, delimiter='\t', quoting=csv.QUOTE_NONE):
            if row['path'] in pins:
                raise ValueError(f'duplicate pair: {row["path"]}')
            pins[row['path']] = row['head']
    payload = {}
    for path in sorted(inputs):
        source = root / path
        if not source.is_file() or source.resolve() != source:
            raise ValueError(f'missing or redirected input: {path}')
        data = source.read_bytes()
        if pins.get(path) != review_id(path, data):
            raise ValueError(f'{project}: review changed or unpinned input {path} in {pairs}')
        if staged.get(source.name.casefold()) == path:
            payload[source.name] = data
    generator = home / 'make_rows.py'
    if generator.exists():
        if generator.relative_to(root).as_posix() not in inputs:
            raise ValueError('unmapped rows generator')
        subprocess.run([sys.executable, '-I', '-B', generator, '--check'], check=True, stdout=sys.stderr)
    return inputs, payload


def stage(root, project, build):
    if not re.fullmatch('[a-z0-9_]+', project):
        raise ValueError('invalid overlay project')
    relative = Path('plugin') / project / f'libr4d_{project}' / 'libr4d'
    destination = build / relative
    # The build root may be reached through a drive mapping (subst) or a junction, so judge it by
    # its real location; nothing below it may redirect the output.
    real = build.resolve()
    if (root in (build, real) or root / 'plugin' in (*build.parents, *real.parents)
            or root / 'plugin' in (build, real) or not (build / 'CMakeFiles').is_dir()
            or destination.resolve() != real / relative):
        raise ValueError(f'unsafe private output: {destination}')
    inputs, payload = prepare(root, project)
    destination.mkdir(parents=True, exist_ok=True)
    existing = list(destination.iterdir())
    for entry in existing:
        if not entry.is_file() or entry.is_symlink() or entry.stat().st_nlink != 1:
            raise ValueError(f'unsafe private entry: {entry}')
    for entry in existing:
        if entry.name not in payload:
            entry.unlink()
    for name, data in payload.items():
        target = destination / name
        if not target.exists() or target.read_bytes() != data:
            target.write_bytes(data)
    return inputs


if __name__ == '__main__':
    try:
        root = Path(__file__).resolve().parents[2]
        inputs = stage(root, sys.argv[1], Path(sys.argv[2]))
        print(';'.join(sorted(inputs)))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'private overlay: {error}')
