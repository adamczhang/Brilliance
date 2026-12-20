"""The build, its tests and its tools must not read what the public source snapshot leaves out.

A release is built from a snapshot of this tree without the EXCLUDE entries of
win/investigations/release/make-snapshot.py. A configure step, build rule or test that reads one of
them passes here and fails only in the release's public build (2026.12.14: the private overlay review
read win/investigations/upstream-pairs.tsv). Five checks, private tree only:

1. Every kept CMake file and script (CMakeLists.txt, .cmake, .py, .ps1, .sh, .cmd, .js ...) is
   searched for each excluded entry's name; a mention must be listed in ALLOW with the reason it is
   not reached from a public tree (guarded by an existence check, a comment, a detection pattern).
2. The overlay review that configure runs (win/cmake/private_overlay.py, every plugin with an
   overlay.tsv) runs in this process under an audit hook; any file it opens or lists under an
   excluded entry fails the test, however the path was built.
3. The shipped assignment ledger (win/upstream/upstream-paths.tsv) names no excluded file, and the
   private one (win/investigations/upstream-paths-internal.tsv) names only excluded files.
4. No kept Markdown file links to an excluded file: an inline link or a link definition whose
   relative target resolves to an excluded entry would be a dead link in the public tree
   (2026.12.14: plugin/qwen4/UPSTREAM.md linked win/UPSTREAM-UPDATE.md).
5. CMake paths built from variables: every argument of every kept CMake file that uses ${...} is
   expanded with the variables the tree sets (set, file(REAL_PATH), get_filename_component,
   cmake_path(SET)) and CMake's source-directory variables; a result under an excluded entry fails
   unless check 1 already names it. A value that depends on a variable the tree does not set (a
   function argument, the build directory, the environment) is not judged.
6. No kept text file (prose, comments, help text, messages, profiles) cites what a reader of the
   public tree cannot see: an excluded file named outside a script (1 covers scripts), a source
   under artifacts/ (an output folder a script writes is fine), the working plan (PLAN.md, "PLAN
   §1.2"), a private branch (pm/<key>), a decision credited to the owner or the manager instead of
   stated, a private build named by its commit ("Brilliance 4ce884aa"), or the test machine's
   bus-32 limit stated as if every machine had one ("the 30.5 GiB bus-32 limit"); in Markdown and
   profiles also a private run key ("ppcdraft-041"). A remaining citation must be listed in
   CITE_ALLOW with its reason.

The release also builds from a drive mapping (subst R:, 2026.12.14: the overlay review compared
Path.resolve(), the real C: path, with the mapped build root and refused every configure):

6. Every Python script a kept CMake file names is read for a comparison of a resolved path
   (.resolve(), os.path.realpath, or a name assigned from one) with a path that was not resolved; each
   must be listed in RESOLVE_ALLOW with the reason it holds through a mapping.
7. The overlay review stages every overlay project into a build root reached through a directory
   junction (the same kind of redirection as subst for Path.resolve()), and a junction below the build
   root is still refused. Windows only.

Not covered: compiled code that reads files at run time, child processes of the overlay review
(make_rows.py, checked by 1 as text), reads that need Git history, and a real subst drive (the
release-shaped main check, win/investigations/release/main-check.ps1, builds through one); the
release's public build and host suite remain the full check.
"""

import ast
import os
from pathlib import Path
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / 'win/investigations/release/make-snapshot.py'
SELF = 'win/tests/public_tree_test.py'  # names every entry; not scanned
sys.path.insert(0, str(ROOT / 'win/cmake'))
import private_overlay  # noqa: E402

SCRIPT = re.compile(r'(^|/)CMakeLists\.txt$|\.(cmake|cmake\.in|py|ps1|psm1|sh|cmd|bat|js|mjs)$', re.I)
# (kept file, excluded entry) -> why the mention is not a read from a public tree.
ALLOW = {
    ('win/tests/CMakeLists.txt', 'win/tools/ab_bench.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/ab_bench_test.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/speedcard.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/CMakeLists.txt', 'win/tools/speedcard_test.py'): 'registered only if(EXISTS) beside the harness',
    ('win/tests/serve_sandbox_test.ps1', 'win/profiles/red/'): 'Test-Path first; the public branch asserts the refusal',
    ('win/serve.ps1', 'win/profiles/red/'): 'run-time fallback after Test-Path; never at build or test',
    ('win/tools/serve-pipe.ps1', 'win/profiles/red/'): 'run-time fallback after Test-Path; never at build or test',
    ('win/tools/upstream_inventory.py', 'win/investigations/'): 'the private audit (UPSTREAMS.md, the private '
        'ledger); upstream_inventory_test skips it in the public snapshot, whose history lacks the pin',
    ('win/tools/docs_check.py', 'win/investigations/'): 'a pattern that refuses internal citations',
    ('win/tools/docs_check.py', 'win/UPSTREAM-UPDATE.md'): 'a pattern that refuses internal citations',
    ('win/tools/docs_check.py', 'PLAN.md'): 'a pattern that refuses internal citations',
    ('win/tests/upstream_inventory_test.py', 'win/investigations/'): 'tells the private tree from the snapshot',
    ('plugin/looper/arch/qwen4exp_fp8/loop/tests/loop_tests.cmake', 'win/investigations/'):
        'if(IS_DIRECTORY) tells the private tree from the snapshot',
}
INTERNAL_PATHS = 'win/investigations/upstream-paths-internal.tsv'
# Check 5. Output folders under artifacts/ that a kept script writes or reads its own output from.
OUTPUT_DIRS = ('ffmpeg', 'release', 'lan-matrix', 'm6', 'dpi')
CITES = [
    ('artifacts', re.compile(r'(?<![A-Za-z_])artifacts[\\/]+(?!(?:%s)(?![\w-]))[A-Za-z0-9][^\s`"\')\]]*'
                             % '|'.join(map(re.escape, OUTPUT_DIRS)))),
    ('plan', re.compile(r'\bPLAN(?:\s?§|,? (?:section|decision) \d| [DM]\d| WP\d| \d+\.\d)')),  # PLAN.md: 'excluded'
    ('branch', re.compile(r'(?<![\w/.-])pm/[a-z0-9][a-z0-9.-]*')),
    # (each pattern starts with a literal, which keeps it fast on large sources)
    ('owner', re.compile(r"\(the (?:owner|manager)[,;)]")),
    ('owner', re.compile(r"the (?:owner's (?:decisions?|rule|word|choice|card|trimmed)\b|manager's (?:word|note)\b|"
                         r"manager (?:approves|records)\b)")),
    ('owner', re.compile(r"left (?:running )?for the manager\b")),
    ('owner', re.compile(r"manager approv")),
    ('build-id', re.compile(r'\b(?:Brilliance|build) (?=[0-9]*[a-f])[0-9a-f]{7,12}\b')),
    ('bus', re.compile(r'\bbus-32 limit\b|the fourth card \(bus 32\)')),
]
# Only in Markdown and profiles: a run or stage key of the private release kits ("ppcdraft-041", "r040").
# Code comments still carry many (the PPC port's stage names among them) and are not checked.
RUN_KEY = re.compile(r'(?<![#\w/.-])(?:[a-z][a-z0-9]*(?:-[a-z0-9]+)*-0[34][0-9][a-z]?|r0[34][0-9])(?![\w-])')
USER_DOC = re.compile(r'\.md$|^win/profiles/.*\.yaml$')
# (kept file, class) -> why the citation stays. 'excluded' is check 5's class for an excluded file
# named in a kept file that is not a script.
CITE_ALLOW = {
    ('libr4d/r4d_ar_entry.hip', 'artifacts'): 'a pinned input of the private overlay reviews (upstream-pairs.tsv); '
        'reworded with its pin',
    ('libr4d/r4d_ar_entry.hip', 'owner'): 'a pinned input of the private overlay reviews; reworded with its pin',
    ('libr4d/r4d_moe_iqr.hip', 'artifacts'): 'a pinned input of the private overlay reviews; reworded with its pin',
    ('libr4d/r4d_rows.cpp', 'owner'): 'a pinned input of the overlay reviews; make_rows.py copies the comment',
    ('plugin/qwen4/libr4d_qwen4/r4d_qwen4_rows.cpp', 'owner'): "generated from libr4d/r4d_rows.cpp by make_rows.py",
    ('plugin/ernie55/libr4d_ernie55/r4d_ernie55_rows.cpp', 'owner'): 'the ERNIE fork\'s copy of libr4d/r4d_rows.cpp',
    ('libr4d/r4d_ds41_gg_mr_forms.h', 'artifacts'): 'generated by tools/gg_mr_forms.py, which lists its bench inputs',
    ('arch/hyv4flash/hyv4flash.cpp', 'plan'): "the line upstream Radiance's main carries too (PLAN D6)",
    ('arch/hyv4flash/hyv4flash_moe.h', 'plan'): "the line upstream Radiance's main carries too (PLAN D10)",
    ('win/dashboard/benchmarks.js', 'owner'): 'the Dashboard benchmark runner states of the private scheduler it '
        'submits to; its wording is the owner\'s to decide',
    ('win/dashboard/benchmarks.py', 'owner'): 'parses the private scheduler\'s own output line',
    ('win/tests/dashboard_benchmarks_test.py', 'owner'): 'a fixture of the private scheduler\'s output',
    ('win/tests/dashboard_races_extras.mjs', 'owner'): 'waits for the state text win/dashboard/benchmarks.js shows',
    ('win/tools/fixtures/opencode-disk-after-tool.json', 'excluded'): 'a third-party agent\'s prompt, recorded as sent',
}
# A Markdown inline link's target, or a link definition's ([name]: target).
LINK = re.compile(r'\]\(\s*<?([^()\s<>]+)>?(?:\s+"[^"]*")?\s*\)|^ {0,3}\[[^\]]+\]:\s*<?([^\s<>]+)>?', re.M)
CMAKE = re.compile(r'(^|/)CMakeLists\.txt$|\.cmake(\.in)?$', re.I)
# CMake's own variables for the source tree; a .cmake file's list directory is its own folder.
SOURCE_DIRS = ('CMAKE_SOURCE_DIR', 'PROJECT_SOURCE_DIR', 'CMAKE_HOME_DIRECTORY', 'Brilliance_SOURCE_DIR',
               'radiance_SOURCE_DIR')
LIST_DIRS = ('CMAKE_CURRENT_SOURCE_DIR', 'CMAKE_CURRENT_LIST_DIR', 'CMAKE_CURRENT_FUNCTION_LIST_DIR')
# (script, comparison as written) -> why it holds when the tree or the build root is reached through a
# drive mapping or a junction.
RESOLVE_ALLOW = {
    ('win/cmake/private_overlay.py', 'source.resolve() != source'):
        'root is resolved by the caller (Path(__file__).resolve()), so this refuses only an input that is '
        'itself a link',
    ('win/cmake/private_overlay.py', 'root in (build, real)'):
        'root is resolved by the caller and compared with both the mapped and the real build root',
    ('win/cmake/private_overlay.py', "root / 'plugin' in (*build.parents, *real.parents)"):
        'root is resolved by the caller and compared with both the mapped and the real build root',
    ('win/cmake/private_overlay.py', "root / 'plugin' in (build, real)"):
        'root is resolved by the caller and compared with both the mapped and the real build root',
    ('win/tests/public_tree_test.py', 'mapped.resolve() == mapped'):
        'the check that the junction redirects at all, so the mapped-root check proves something',
}


def exclude():
    tree = ast.parse(SNAPSHOT.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], 'id', None) == 'EXCLUDE':
            return [entry for entry, _ in ast.literal_eval(node.value)]
    raise AssertionError(f'no EXCLUDE list in {SNAPSHOT}')


def excluded(path, entries):
    return next((e for e in entries if path == e or (e.endswith('/') and path.startswith(e))), None)


def mention(entry):
    """How a script names the entry: a file by its name, a folder by its path below the top level,
    with either separator, absolute or relative."""
    parts = entry.rstrip('/').split('/')
    if not entry.endswith('/'):
        return re.compile(r'(?<![\w.-])' + re.escape(parts[-1]) + r'(?![\w-])', re.I)
    tail = parts[1:] if len(parts) > 1 else parts
    return re.compile(r'[/\\]+'.join(map(re.escape, tail)) + r'[/\\]', re.I)


def static_check(entries, errors):
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    patterns = {entry: mention(entry) for entry in entries}
    for probe, entry in (('root / "win/investigations/upstream-pairs.tsv"', 'win/investigations/'),
                         (r"Join-Path $PSScriptRoot '..\profiles\red\x.yaml'", 'win/profiles/red/'),
                         ('import speedcard.py', 'win/tools/speedcard.py')):
        assert patterns[entry].search(probe), f'mention pattern misses {probe!r}'
    used = set()
    for path in files:
        if not path or path == SELF or excluded(path, entries) or not SCRIPT.search(path):
            continue
        source = ROOT / path
        if not source.is_file():
            continue
        text = source.read_text(encoding='utf-8', errors='replace')
        for entry, pattern in patterns.items():
            match = pattern.search(text)
            if not match:
                continue
            if (path, entry) in ALLOW:
                used.add((path, entry))
                continue
            line = text.count('\n', 0, match.start()) + 1
            errors.append(f'{path}:{line}: names {entry!r}, which the public snapshot leaves out; move the '
                          f'file to a shipped path, guard the read for the public tree, or list it in ALLOW')
    for key in sorted(ALLOW.keys() - used):
        errors.append(f'stale ALLOW entry: {key}')


def link_targets(path, text):
    """(line, repository path) for each relative link in the Markdown file PATH; URLs, anchors in
    the same file and targets outside the repository are left out."""
    out = []
    for match in LINK.finditer(text):
        target = unquote((match.group(1) or match.group(2)).split('#', 1)[0]).replace('\\', '/')
        if not target or target.startswith('/') or re.match(r'[A-Za-z][A-Za-z0-9+.-]*:', target):
            continue
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        if rel != '..' and not rel.startswith('../'):
            out.append((text.count('\n', 0, match.start()) + 1, rel))
    return out


def link_check(entries, errors):
    # The check itself first: each probe (a kept file, its text) must find exactly these excluded targets.
    for path, text, want in (
            ('plugin/qwen4/UPSTREAM.md', 'per [the procedure](../../win/UPSTREAM-UPDATE.md#0).',
             ['win/UPSTREAM-UPDATE.md']),
            ('win/SUPPORT.md', 'see [the notes][n].\n\n[n]: <investigations/a%20b.md> "t"\n',
             ['win/investigations/a b.md']),
            ('docs/X.md', r'[t](..\win\profiles\red\q.yaml)', ['win/profiles/red/q.yaml']),
            ('README.md', '[a](https://example.com/AGENTS.md) [b](#agents-md) [c](mailto:x) '
                          '[d](../AGENTS.md) [e](win/SUPPORT.md)', []),
            ('README.md', '[f](AGENTS.md#rules)', ['AGENTS.md'])):
        found = [rel for _, rel in link_targets(path, text) if excluded(rel, entries)]
        assert found == want, f'link check on {text!r}: found {found}, expected {want}'
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    count = 0
    for path in files:
        if not path.lower().endswith('.md') or excluded(path, entries) or not (ROOT / path).is_file():
            continue
        count += 1
        text = (ROOT / path).read_text(encoding='utf-8', errors='replace')
        for line, rel in link_targets(path, text):
            entry = excluded(rel, entries) or excluded(rel + '/', entries)
            if entry:
                errors.append(f'{path}:{line}: links to {rel}, which the public snapshot leaves out ({entry}); '
                              f'state what the reader needs in place, or link a file that ships')
    print(f'Markdown links checked in {count} kept files')



# A word each class's matches contain (lower case): a file without it is not searched, which keeps the
# check fast on the large sources.
CITE_NEEDLES = {'artifacts': ('artifacts',), 'plan': ('plan',), 'branch': ('pm/',), 'owner': ('owner', 'manager'),
                'build-id': ('brilliance ', 'build '), 'bus': ('bus',)}


def needle(entry):
    return entry.rstrip('/').rsplit('/', 1)[-1].lower()


def citations(path, text, patterns, script):
    """(line, class, matched text) for each citation check 5 finds in the kept file PATH."""
    out, lower = [], text.lower()
    if not script:
        for entry, pattern in patterns.items():
            if needle(entry) in lower:
                for match in pattern.finditer(text):
                    out.append((text.count('\n', 0, match.start()) + 1, 'excluded', match.group(0)))
    for cls, pattern in CITES:
        if any(word in lower for word in CITE_NEEDLES[cls]):
            for match in pattern.finditer(text):
                out.append((text.count('\n', 0, match.start()) + 1, cls, match.group(0)))
    if USER_DOC.search(path):
        for match in RUN_KEY.finditer(text):
            out.append((text.count('\n', 0, match.start()) + 1, 'run-key', match.group(0)))
    return out


def citation_check(entries, errors):
    patterns = {entry: mention(entry) for entry in entries}
    # The check itself first: each probe (a kept file, its text) must find exactly these classes.
    for path, text, want in (
            ('core/ppc/life.h', ' * the last resort (artifacts/pm/r034/ppc1/PPC-AUDIT.md, section 9).', ['artifacts']),
            ('win/ffmpeg/README.md', r'- the package and zip: `artifacts\ffmpeg`.', []),
            ('win/MEMORY-MANAGEMENT.md', 'Brilliance 2 deferred it (PLAN.md, decision 10)', ['excluded']),
            ('arch/x/x.cpp', ' * THE GRAPH (PLAN §1.2); ranks (PLAN D5)', ['plan', 'plan']),
            ('plugin/ktq/UPSTREAM.md', 'taken 2026-12-13 on pm/ktq-main: 11 commits', ['branch']),
            ('core/ppc/life.h', ' * THE LAST RESORT (the owner\'s decision, 2026-11-30; AGENTS.md "PPC-1")',
             ['excluded', 'owner']),
            ('win/tools/pipe_proxy.py', "(the manager's word, 2026-12-07)", ['owner']),
            ('win/profiles/x.yaml', '# Windows speed card (2026-12-07, Brilliance 4ce884aa): 98.9 tok/s', ['build-id']),
            ('win/profiles/y.yaml', '# 0.97 GiB arena; under the 30.5 GiB bus-32 limit), fits the fourth card (bus 32).',
             ['bus', 'bus']),
            ('win/SUPPORT.md', '10 of 10; ppcdraft-041, 2026-12-06; the r040 golden set; '
                               '[x](SUPPORT.md#profiles-removed-in-041)', ['run-key', 'run-key']),
            ('core/x.cpp', '/* measured by ernie-fixab-034 */', []),
            ('win/profiles/z.yaml', '# the owner of a shard; Brilliance 0.4.2; build 26100; commit a9d03cbe; '
                                    'rpm/x; PLAN-experts.md; on the test machine\'s fourth card', [])):
        found = sorted(cls for _, cls, _ in citations(path, text, patterns, SCRIPT.search(path)))
        assert found == sorted(want), f'citation check on {text!r}: found {found}, expected {sorted(want)}'
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    used, count = set(), 0
    for path in files:
        if not path or path == SELF or excluded(path, entries) or path.startswith(('vendor/', 'third_party/')):
            continue
        source = ROOT / path
        if not source.is_file():
            continue
        data = source.read_bytes()
        if b'\0' in data[:8000]:
            continue
        try:
            text = data.decode('utf-8')
        except UnicodeDecodeError:
            continue
        count += 1
        for line, cls, found in citations(path, text, patterns, SCRIPT.search(path)):
            if (path, cls) in CITE_ALLOW:
                used.add((path, cls))
                continue
            errors.append(f'{path}:{line}: cites {found!r} ({cls}), which a reader of the public tree cannot see; '
                          f'state the fact or rule itself, or list it in CITE_ALLOW with the reason')
    for key in sorted(CITE_ALLOW.keys() - used):
        errors.append(f'stale CITE_ALLOW entry: {key}')
    print(f'citations checked in {count} kept text files')

def dynamic_check(entries, errors):
    seen, active = [], [False]

    def hook(event, args):
        if active[0] and event in ('open', 'os.listdir', 'os.scandir') and args and \
                isinstance(args[0], (str, bytes, os.PathLike)):
            seen.append(os.fsdecode(args[0]))
    sys.addaudithook(hook)

    def reads(action):
        seen.clear()
        active[0] = True
        failure = None
        try:
            action()
        except Exception as error:  # a review that fails still shows what it read
            failure = error
        finally:
            active[0] = False
        found = set()
        for name in seen:
            path = (ROOT / name).resolve() if not os.path.isabs(name) else Path(name).resolve()
            if ROOT in path.parents:
                rel = path.relative_to(ROOT).as_posix()
                if excluded(rel, entries) or excluded(rel + '/', entries):
                    found.add(rel)
        return found, failure

    if SNAPSHOT.relative_to(ROOT).as_posix() not in reads(SNAPSHOT.read_bytes)[0]:
        raise AssertionError('the audit hook missed a read of an excluded file')
    projects = sorted(path.parent.name for path in (ROOT / 'plugin').glob('*/overlay.tsv'))
    if not projects:
        errors.append('no overlay projects found')
    for project in projects:
        found, failure = reads(lambda: private_overlay.prepare(ROOT, project))
        for rel in sorted(found):
            errors.append(f'the {project} overlay review (configure) reads {rel}, which the public snapshot leaves out')
        if failure:
            errors.append(f'the {project} overlay review failed: {failure}')
    print(f'overlay reviews checked: {", ".join(projects)}')


def ledger_check(entries, errors):
    def keys(rel):
        lines = (ROOT / rel).read_text(encoding='utf-8').splitlines()
        if not lines or lines[0] != 'path\tstate\trule\tsource':
            raise AssertionError(f'{rel}: unexpected columns')
        return [line.split('\t', 1)[0] for line in lines[1:]]
    for path in keys('win/upstream/upstream-paths.tsv'):
        if excluded(path, entries):
            errors.append(f'win/upstream/upstream-paths.tsv ships but names {path}; assign it in {INTERNAL_PATHS}')
    for path in keys(INTERNAL_PATHS):
        if not excluded(path, entries):
            errors.append(f'{INTERNAL_PATHS} is private but assigns {path}, which ships; '
                          f'assign it in win/upstream/upstream-paths.tsv')


def cmake_commands(text):
    """(name, [arguments], line) for each command of a CMake file: quoted and unquoted arguments,
    comments dropped. Enough of the grammar for paths; not a CMake parser."""
    out, i, n, line = [], 0, len(text), 1
    head = re.compile(r'[A-Za-z_][A-Za-z0-9_]*[ \t]*\(')
    while i < n:
        c = text[i]
        if c == '\n':
            line += 1
            i += 1
        elif c == '#':
            m = re.compile(r'#\[(=*)\[').match(text, i)
            end = text.find(']' + m.group(1) + ']', i) if m else text.find('\n', i)
            end = n if end < 0 else end
            line += text.count('\n', i, end)
            i = end
        elif c.isalpha() or c == '_':
            m = head.match(text, i)
            if not m:
                i += 1
                while i < n and (text[i].isalnum() or text[i] == '_'):
                    i += 1
                continue
            name, start, i, depth, args, cur = m.group(0).split('(')[0].strip().lower(), line, m.end(), 1, [], None
            while i < n and depth:
                c = text[i]
                if c == '"':
                    j, buf = i + 1, []
                    while j < n and text[j] != '"':
                        if text[j] == '\\' and j + 1 < n:
                            buf.append(text[j:j + 2])
                            j += 2
                            continue
                        buf.append(text[j])
                        j += 1
                    piece = ''.join(buf)
                    line += piece.count('\n')
                    cur = (cur or '') + piece
                    i = j + 1
                elif c == '#' and cur is None:
                    end = text.find('\n', i)
                    i = n if end < 0 else end
                elif c in ' \t\r\n':
                    if c == '\n':
                        line += 1
                    if cur is not None:
                        args.append(cur)
                        cur = None
                    i += 1
                elif c == '(':
                    depth += 1
                    cur = (cur or '') + c
                    i += 1
                elif c == ')':
                    depth -= 1
                    if depth:
                        cur = (cur or '') + c
                    i += 1
                else:
                    cur = (cur or '') + c
                    i += 1
            if cur is not None:
                args.append(cur)
            out.append((name, args, start))
        else:
            i += 1
    return out


def cmake_definitions(commands_by_file):
    """{variable: [(value, defining file)]} from set(), file(REAL_PATH), get_filename_component() and
    cmake_path(SET) across the tree."""
    defs = {}
    for rel, commands in commands_by_file.items():
        for name, args, _ in commands:
            var = value = None
            if name == 'set' and args:
                values = []
                for a in args[1:]:
                    if a in ('CACHE', 'PARENT_SCOPE', 'FORCE'):
                        break
                    values.append(a)
                var, value = args[0], ';'.join(values)
            elif name == 'file' and len(args) >= 3 and args[0] == 'REAL_PATH':
                var, value = args[2], args[1]
            elif name == 'get_filename_component' and len(args) >= 3:
                var, value = args[0], args[1] + ('/..' if args[2] in ('DIRECTORY', 'PATH') else '')
            elif name == 'cmake_path' and len(args) >= 3 and args[0] == 'SET':
                var, value = args[1], args[2]
            if var and re.fullmatch(r'[A-Za-z0-9_]+', var):
                defs.setdefault(var, []).append((value, rel))
    return defs


def cmake_expand(value, rel, defs, memo=None, busy=()):
    """Every way the value can expand (at most 32), as rooted paths ('/' is the tree root); a
    candidate that needs a variable the tree does not set is dropped. A variable's own values are
    expanded once and kept (memo), at most 8 of them."""
    memo = {} if memo is None else memo
    if re.search(r'\$ENV\{|\$<', value):
        return []
    here = posixpath.dirname(rel)
    results = ['']
    pos = 0
    for m in re.finditer(r'\$\{([A-Za-z0-9_]+)\}', value):
        var = m.group(1)
        if var in SOURCE_DIRS:
            options = ['/']
        elif var in LIST_DIRS:
            options = ['/' + here if here else '/']
        elif var in busy:
            return []
        else:
            if var not in memo:
                found = []
                for raw, where in defs.get(var, []):
                    for v in cmake_expand(raw, where, defs, memo, busy + (var,)):
                        if v not in found:
                            found.append(v)
                memo[var] = found[:8]
            options = memo[var]
        if not options:
            return []
        literal = value[pos:m.start()]
        results = [r + literal + o for r in results for o in options][:32]
        pos = m.end()
    if '${' in value[pos:]:
        return []
    return [r + value[pos:] for r in results]


def cmake_relative(piece):
    """A path from cmake_expand as a tree path, or None when it is not under the root."""
    piece = piece.replace('\\', '/').strip()
    if not piece.startswith('/'):
        return None
    norm = posixpath.normpath(piece)
    if norm in ('/', '//'):
        return ''
    return None if norm.startswith('/..') else norm.lstrip('/')


def cmake_variable_hits(texts, entries):
    """(file, line, argument, tree path, entry) for each argument that reaches an excluded entry only
    through variables."""
    commands = {rel: cmake_commands(text) for rel, text in texts.items()}
    defs = cmake_definitions(commands)
    patterns = {entry: mention(entry) for entry in entries}
    memo = {}
    hits = []
    for rel, cmds in commands.items():
        for _, args, line in cmds:
            for arg in args:
                if '${' not in arg:
                    continue
                for value in cmake_expand(arg, rel, defs, memo):
                    for piece in value.split(';'):
                        path = cmake_relative(piece)
                        if path is None:
                            continue
                        entry = excluded(path, entries) or excluded(path + '/', entries)
                        if entry and not patterns[entry].search(arg):
                            hits.append((rel, line, arg, path, entry))
    return hits


def cmake_variable_check(entries, errors):
    probe = {'win/cmake/Probe.cmake': 'set(_tree "${CMAKE_CURRENT_LIST_DIR}/..")  # win\n'
                                       'set(_notes investigations)\n'
                                       'file(READ "${_tree}/${_notes}/upstream-pairs.tsv" _pairs)\n'
                                       'file(READ "${_unset}/investigations-free.txt" _x)\n'}
    found = [(h[0], h[3]) for h in cmake_variable_hits(probe, entries)]
    assert found == [('win/cmake/Probe.cmake', 'win/investigations/upstream-pairs.tsv')], \
        f'the CMake variable expansion missed its probe: {found}'
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    texts = {}
    for path in files:
        if path and CMAKE.search(path) and not excluded(path, entries) and (ROOT / path).is_file():
            texts[path] = (ROOT / path).read_text(encoding='utf-8', errors='replace')
    seen = set()
    for rel, line, arg, path, entry in cmake_variable_hits(texts, entries):
        if (rel, entry) in ALLOW or (rel, line, path) in seen:
            continue
        seen.add((rel, line, path))
        errors.append(f'{rel}:{line}: {arg!r} expands to {path}, which the public snapshot leaves out')
    print(f'CMake variable paths checked in {len(texts)} kept CMake files')


def resolved_compares(source):
    """(line, text) of each ==, !=, in or not in that compares a resolved path with one that is not.
    A name counts as resolved in a function (or at module level, for the whole module unless the
    function assigns it otherwise) when it is assigned from .resolve() or os.path.realpath() (through
    .parent, .parents[...] or an if-else of two such calls); comparisons of strings made with
    relative_to() or as_posix() are left alone."""
    tree = ast.parse(source)
    scopes = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)

    def resolving(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ('resolve', 'realpath'))

    def direct(v):
        while True:
            if isinstance(v, ast.Subscript):
                v = v.value
            elif isinstance(v, ast.Attribute) and v.attr in ('parent', 'parents'):
                v = v.value
            elif isinstance(v, ast.IfExp):
                return direct(v.body) and direct(v.orelse)
            else:
                return resolving(v)

    def own(scope):
        """The nodes of a scope, not of the functions inside it."""
        stack = list(ast.iter_child_nodes(scope))
        while stack:
            node = stack.pop()
            yield node
            if not isinstance(node, scopes):
                stack.extend(ast.iter_child_nodes(node))

    def assigned(scope):
        yes, no = set(), set()
        for node in own(scope):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        (yes if direct(node.value) else no).add(target.id)
            elif isinstance(node, (ast.For, ast.comprehension)) and isinstance(node.target, ast.Name):
                no.add(node.target.id)
        return yes, no

    module_yes, _ = assigned(tree)
    out = []

    def visit(scope, names):
        def resolved(node):
            return any(resolving(x) or (isinstance(x, ast.Name) and x.id in names) for x in ast.walk(node))

        def stringly(node):
            return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute)
                       and x.func.attr in ('relative_to', 'as_posix') for x in ast.walk(node))

        for node in own(scope):
            if isinstance(node, scopes):
                yes, no = assigned(node)
                args = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
                visit(node, (names - no - args) | yes)
            elif isinstance(node, ast.Compare) and all(
                    isinstance(op, (ast.Eq, ast.NotEq, ast.In, ast.NotIn)) for op in node.ops):
                sides = [node.left, *node.comparators]
                if any(stringly(s) for s in sides):
                    continue
                flags = [resolved(s) for s in sides]
                if any(flags) and not all(flags):
                    out.append((node.lineno, ast.get_source_segment(source, node)))

    visit(tree, module_yes)
    return sorted(out)


def resolved_path_check(entries, errors):
    old = ('def stage(root, project, build):\n'
           '    destination = build / "plugin" / project\n'
           '    if destination.resolve() != destination:\n'
           '        raise ValueError(destination)\n')
    assert [t for _, t in resolved_compares(old)] == ['destination.resolve() != destination'], \
        'the resolved-path scan missed the 2026.12.14 overlay comparison'
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode('utf-8').split('\0')
    named = set()
    for path in files:
        if path and CMAKE.search(path) and (ROOT / path).is_file():
            text = (ROOT / path).read_text(encoding='utf-8', errors='replace')
            named.update(m.group(0).rsplit('/', 1)[-1] for m in re.finditer(r'[\w./${}-]+\.py\b', text))
    scripts = [p for p in files if p.endswith('.py') and p.rsplit('/', 1)[-1] in named
               and not excluded(p, entries) and (ROOT / p).is_file()]
    used = set()
    for path in scripts:
        try:
            found = resolved_compares((ROOT / path).read_text(encoding='utf-8'))
        except SyntaxError as error:
            errors.append(f'{path}: does not parse: {error}')
            continue
        for line, text in found:
            if (path, text) in RESOLVE_ALLOW:
                used.add((path, text))
                continue
            errors.append(f'{path}:{line}: {text!r} compares a resolved path with one that is not; through a '
                          f'drive mapping (subst R:) or a junction the two differ. Resolve both sides, or list '
                          f'it in RESOLVE_ALLOW with the reason it holds')
    for key in sorted(RESOLVE_ALLOW.keys() - used):
        errors.append(f'stale RESOLVE_ALLOW entry: {key}')
    print(f'resolved-path comparisons checked in {len(scripts)} scripts that CMake names')


def mapped_build_check(errors):
    if os.name != 'nt':
        print('mapped build root: not Windows, not checked')
        return
    import _winapi
    projects = sorted(path.parent.name for path in (ROOT / 'plugin').glob('*/overlay.tsv'))
    base = Path(tempfile.mkdtemp(prefix='public-tree-', dir=os.environ.get('RAD_TEST_TMPDIR') or None))
    links = []
    try:
        real, other = base / 'real-build', base / 'elsewhere'
        (real / 'CMakeFiles').mkdir(parents=True)
        other.mkdir()
        mapped = base / 'mapped-build'
        _winapi.CreateJunction(str(real), str(mapped))
        links.append(mapped)
        if mapped.resolve() == mapped:
            errors.append(f'the junction {mapped} resolves to itself; the mapped-root check proves nothing')
            return
        for project in projects:
            try:
                private_overlay.stage(ROOT, project, mapped)
            except Exception as error:
                errors.append(f'the {project} overlay review refused a build root reached through a junction '
                              f'(as through subst R:): {error}')
                continue
            staged = real / 'plugin' / project / f'libr4d_{project}' / 'libr4d'
            if not staged.is_dir() or not any(staged.iterdir()):
                errors.append(f'the {project} overlay review staged nothing under {staged}')
        # A redirection below the build root is still refused.
        trap = base / 'trap-build'
        (trap / 'CMakeFiles').mkdir(parents=True)
        _winapi.CreateJunction(str(other), str(trap / 'plugin'))
        links.append(trap / 'plugin')
        trapped = base / 'mapped-trap'
        _winapi.CreateJunction(str(trap), str(trapped))
        links.append(trapped)
        for project in projects:
            try:
                private_overlay.stage(ROOT, project, trapped)
                errors.append(f'the {project} overlay review accepted an output redirected below the build root')
            except ValueError as error:
                if 'unsafe private output' not in str(error):
                    errors.append(f'the {project} overlay review refused the redirection for another reason: {error}')
        if any(other.iterdir()):
            errors.append(f'the overlay review wrote through a junction below the build root into {other}')
        print(f"overlay reviews checked through a junctioned build root: {', '.join(projects)}")
    finally:
        for link in reversed(links):
            try:
                os.rmdir(link)  # removes the junction only, never its target
            except OSError:
                pass
        shutil.rmtree(base, ignore_errors=True)


def main():
    if not SNAPSHOT.is_file():
        if (ROOT / 'BRILLIANCE-CHANGES.txt').is_file():
            print('skipped: this is the public source snapshot, which carries no exclusion list to check against')
            return 77
        sys.exit(f'{SNAPSHOT} is missing from the private tree')
    entries = exclude()
    errors = []
    static_check(entries, errors)
    dynamic_check(entries, errors)
    ledger_check(entries, errors)
    link_check(entries, errors)
    cmake_variable_check(entries, errors)
    resolved_path_check(entries, errors)
    mapped_build_check(errors)
    citation_check(entries, errors)
    if errors:
        sys.exit('\n'.join(errors))
    print(f'{len(entries)} excluded entries: no unexplained reads from kept build, test or tool files, '
          f'no kept Markdown link to one, no unexplained citation of what the public tree lacks')
    return 0


if __name__ == '__main__':
    sys.exit(main())
