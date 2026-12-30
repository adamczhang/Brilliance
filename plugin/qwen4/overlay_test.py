"""Exercise private staging with a tiny source tree, without HIP or a Git checkout."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'win/cmake'))
import private_overlay as overlay


class HyperConnectionTest(unittest.TestCase):
    def test_stock_split_and_private_monolith(self):
        # ERNIE's stock entry points call into a second unit. Qwen4 owns both halves.
        for project, expected in (
            ('ernie55', {'libr4d/r4d_hc_bf16.hip', 'libr4d/r4d_hc_bf16_common.h',
                         'libr4d/r4d_hc_bf16_tiled.hip'}),
            ('qwen4', {'plugin/qwen4/libr4d/r4d_hc_bf16.hip'}),
        ):
            with self.subTest(project=project):
                home = ROOT / 'plugin' / project
                manifest = (home / 'overlay.tsv').read_text(encoding='utf-8')
                inputs, staged, _ = overlay.overlay_map(project, manifest)
                self.assertIn('libr4d/r4d_hc_bf16.hip', inputs)
                self.assertEqual({path for name, path in staged.items()
                                  if name.startswith('r4d_hc_bf16')}, expected)


class OverlayTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name).resolve()
        self.home = self.root / 'plugin/demo'
        self.build = self.root / 'build'
        self.output = Path('plugin/demo/libr4d_demo/libr4d')
        self.files = {
            'libr4d/key.h': 'base',
            'libr4d/kernel.hip': 'stock',
            'libr4d/r4d_rows.cpp': 'all',
            'kernelcommon/transitive.h': 'contract',
            'plugin/demo/libr4d/kernel.hip': 'variant',
            'plugin/demo/libr4d_demo/r4d_demo_rows.cpp': 'rows',
        }
        self.mapping = ('role\tpath\treason\n'
                        'base\tlibr4d/key.h\tinclude\n'
                        'dependency\tkernelcommon/transitive.h\tindirect\n'
                        'dependency\tlibr4d/r4d_rows.cpp\tgenerate\n'
                        'override\tplugin/demo/libr4d/kernel.hip\tchanged launcher\n'
                        'rows\tplugin/demo/libr4d_demo/r4d_demo_rows.cpp\tsubset\n')
        self.write_fixture()

    def write_fixture(self):
        self.files['plugin/demo/overlay.tsv'] = self.mapping
        pins = ['path\tbase\thead\treview']
        for name, content in self.files.items():
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode())
            pins.append(f'{name}\t-\t{overlay.review_id(name, path.read_bytes())}\tdemo')
        pairs = self.root / 'win/upstream/upstream-pairs.tsv'
        pairs.parent.mkdir(parents=True, exist_ok=True)
        pairs.write_bytes('\n'.join(pins).encode())

    def snapshot(self, build):
        (build / 'CMakeFiles').mkdir(parents=True, exist_ok=True)
        overlay.stage(self.root, 'demo', build)
        return {path.name: path.read_bytes() for path in (build / self.output).iterdir()}

    def test_incremental(self):
        outside = self.build / 'plugin/other/libr4d_other/libr4d/key.h'
        outside.parent.mkdir(parents=True)
        outside.write_bytes(b'other')
        initial = self.snapshot(self.build)
        self.assertEqual(initial, {'kernel.hip': b'variant', 'key.h': b'base', 'r4d_demo_rows.cpp': b'rows'})
        new = 'plugin/demo/libr4d/new.h'
        extra = f'private\t{new}\tnew header\n'
        self.files[new] = 'first'
        self.mapping += extra
        self.write_fixture()
        self.assertEqual(self.snapshot(self.build), self.snapshot(self.root / 'clean-add'))
        self.files[new] = 'second'
        self.write_fixture()
        self.assertEqual(self.snapshot(self.build), self.snapshot(self.root / 'clean-change'))
        del self.files[new]
        (self.root / new).unlink()
        self.mapping = self.mapping.replace(extra, '')
        self.write_fixture()
        self.assertEqual(self.snapshot(self.build), self.snapshot(self.root / 'clean-remove'))
        self.assertEqual(self.snapshot(self.build), initial)
        self.assertEqual(outside.read_bytes(), b'other')
        self.assertEqual((self.root / 'libr4d/kernel.hip').read_bytes(), b'stock')

    def test_release_date(self):
        name = overlay.VERSION_PATH
        self.mapping += f'dependency\t{name}\tflags\n'
        self.files[name] = 'set(BRILLIANCE_VERSION "2026.12.14" CACHE INTERNAL "release")\nset(FLAGS -O2)\n'
        self.write_fixture()
        baseline = self.snapshot(self.build)
        redated = self.files[name].replace('2026.12.14', '2027.01.25')
        (self.root / name).write_bytes(redated.encode())
        self.assertEqual(self.snapshot(self.build), baseline)
        (self.root / name).write_bytes(redated.replace('-O2', '-O3').encode())
        with self.assertRaisesRegex(ValueError, 'review changed'):
            self.snapshot(self.build)

    def test_review(self):
        self.snapshot(self.build)
        for path in self.files:
            with self.subTest(path=path):
                (self.root / path).write_bytes((self.files[path].rstrip('\n') + ' ').encode())
                with self.assertRaisesRegex(ValueError, 'review'):
                    self.snapshot(self.build)
                self.write_fixture()
        (self.home / 'libr4d/extra.h').touch()
        with self.assertRaisesRegex(ValueError, 'unmapped'):
            self.snapshot(self.build)

    def test_invalid_maps(self):
        for change in ('base\tlibr4d/key.h\tagain', 'base\tlibr4d/KERNEL.hip\tshadow',
                       'dependency\tkernelcommon/TRANSITIVE.h\talias',
                       'override\tplugin/demo/libr4d/r4d_rows.cpp\tshadow generator input',
                       'base\tlibr4d/x.h\t ', 'override\tplugin/other/libr4d/x.h\tforeign',
                       'base\tlibr4d/../x.h\tescape'):
            with self.subTest(change=change), self.assertRaises(ValueError):
                overlay.overlay_map('demo', self.mapping + change)
        self.mapping = self.mapping.replace('override\t', 'private\t')
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'unexplained'):
            self.snapshot(self.build)
        self.mapping = self.mapping.replace('private\t', 'override\t')
        self.write_fixture()
        (self.root / 'libr4d/kernel.hip').unlink()
        with self.assertRaisesRegex(ValueError, 'orphan'):
            self.snapshot(self.build)

    def test_dependency_is_not_an_override(self):
        name = 'plugin/demo/libr4d/r4d_rows.cpp'
        self.files[name] = 'unexplained'
        self.mapping += f'private\t{name}\tshadow stock generator input\n'
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, 'unexplained'):
            self.snapshot(self.build)

    def test_confinement(self):
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            self.snapshot(self.root)
        self.snapshot(self.build)
        (self.build / self.output / 'nested').mkdir()
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            self.snapshot(self.build)

    def test_cmake_review(self):
        for filename in ('BrillianceOverlay.cmake', 'private_overlay.py'):
            source = ROOT / 'win/cmake' / filename
            (self.root / 'win/cmake').mkdir(exist_ok=True)
            shutil.copyfile(source, self.root / 'win/cmake' / filename)
        source = self.home / 'libr4d_demo'
        (source / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.21)\nproject(demo NONE)\n'
            'include(../../../win/cmake/BrillianceOverlay.cmake)\n'
            'brl_stage_overlay(demo output)\n')
        subprocess.run(['cmake', '-G', 'Ninja', '-S', source, '-B', self.build,
                        f'-Doverlay_python={sys.executable}'], check=True)
        rebuild = ['cmake', '--build', self.build]
        subprocess.run(rebuild, check=True)
        (self.root / 'kernelcommon/transitive.h').write_bytes(b'changed')
        failed = subprocess.run(rebuild, capture_output=True, text=True)
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn('review changed or unpinned input kernelcommon/transitive.h', failed.stdout + failed.stderr)
        self.files['kernelcommon/transitive.h'] = 'changed'
        self.write_fixture()
        subprocess.run(rebuild, check=True)
        stage = self.build / self.output
        (stage / 'stale.h').touch()
        subprocess.run(rebuild, check=True)
        self.assertFalse((stage / 'stale.h').exists())


if __name__ == '__main__':
    unittest.main()
