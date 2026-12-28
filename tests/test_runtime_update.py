"""Offline updater checks. No live stage, game data, or session lock needed."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import armgt_runtime_update as updater


class RuntimeUpdate(unittest.TestCase):
    def patched(self, context):
        self.addCleanup(context.stop)
        return context.start()

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='test stage ')
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name)
        self.runtime = self.stage / 'runtime'
        (self.runtime / 'obj').mkdir(parents=True)
        self.current = self.runtime / updater.NAME
        self.current.write_bytes(b'old')
        self.previous = self.current.with_suffix('.dylib.previous')
        self.font = self.runtime / 'obj/font_data.o'
        self.font.write_bytes(b'fonts')
        (self.runtime / 'armgt-abi.txt').write_text('1')
        (self.stage / 'armgt-game').write_bytes(b'game')
        self.archive = self.stage / 'runtime.a'
        self.archive.write_bytes(b'code')
        self.tool = self.patched(patch.object(updater, 'output', side_effect=self.output))
        self.run_tool = self.patched(patch.object(subprocess, 'run', side_effect=self.link))
        self.patched(patch.object(updater, 'FREETYPE', self.font))

    def output(self, command, flag, path):
        if command.endswith('lipo'):
            return 'arm64'
        if command.endswith('nm'):
            return '_armgt_aot_main\n'
        version = '1.0.7' if path.read_bytes() == b'new' else '0.0.0'
        return f'file:\n  {updater.INSTALL_NAME} (compatibility version 0.0.0, current version {version})\n'

    def link(self, args, **kwargs):
        if 'clang++' in args:
            self.assertIn(self.font, args)
            self.assertIn(self.archive, args)
            args[-1].write_bytes(b'new')

    def apply(self, build=7):
        return updater.update(self.stage, self.archive, build)

    def test_once_and_no_downgrade(self):
        self.assertIn('Updated', self.apply())
        self.assertEqual(self.previous.read_bytes(), b'old')
        self.assertEqual(self.current.read_bytes(), b'new')
        self.assertEqual((self.stage / 'armgt-game').read_bytes(), b'game')
        self.run_tool.reset_mock()
        for build in (7, 6):
            self.assertIn('current', self.apply(build))
        self.run_tool.assert_not_called()

    def test_failed_validation_preserves_both_files(self):
        self.previous.write_bytes(b'older')
        self.run_tool.side_effect = [None, subprocess.CalledProcessError(1, 'codesign')]
        with self.assertRaises(subprocess.CalledProcessError):
            self.apply()
        self.assertEqual(self.current.read_bytes(), b'old')
        self.assertEqual(self.previous.read_bytes(), b'older')
        self.assertFalse(list(self.runtime.glob('.armgt-update-*')))

    def test_unknown_abi_or_missing_inputs(self):
        marker = self.runtime / 'armgt-abi.txt'
        marker.write_text('2')
        self.assertIn('Skipped', self.apply())
        marker.unlink()
        self.assertIn('Skipped', self.apply())
        marker.write_text('1')
        self.font.unlink()
        self.assertIn('Skipped', self.apply())
        self.run_tool.assert_not_called()

    def test_no_symlink_writes(self):
        self.previous.symlink_to(self.stage / 'armgt-game')
        self.assertIn('Skipped', self.apply())
        self.current.unlink()
        self.current.symlink_to(self.stage / 'armgt-game')
        self.assertIn('Skipped', self.apply())
        self.run_tool.assert_not_called()


class JoinFunctions(unittest.TestCase):
    """The player's choice to join game functions. The joining itself is stubbed."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='test stage ')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.stage = root / 'stage'
        (self.stage / 'runtime').mkdir(parents=True)
        (self.stage / 'armgt-game').write_bytes(b'joined')
        tools = root / 'armGT.app/Contents/Resources/cpu'
        tools.mkdir(parents=True)
        (tools / 'fuse_stage.py').write_text('')
        here = patch.object(updater, '__file__', str(tools.parent / 'armgt_runtime_update.py'))
        here.start()
        self.addCleanup(here.stop)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cpu-arm64'))
        import fuse_stage
        self.tool = fuse_stage
        self.fuse = patch.object(fuse_stage, 'fuse', return_value=3).start()
        self.addCleanup(patch.stopall)

    def joined(self, version):
        (self.stage / self.tool.MARKER).write_text(f'{version}\n')
        (self.stage / self.tool.LIBRARY).write_bytes(b'library')
        (self.stage / 'armgt-game.unfused').write_bytes(b'original')

    def test_off_leaves_an_ordinary_stage_alone(self):
        updater.join_functions(self.stage, self.stage, False)
        self.assertEqual((self.stage / 'armgt-game').read_bytes(), b'joined')
        self.fuse.assert_not_called()

    def test_off_restores_the_original(self):
        self.joined(self.tool.VERSION)
        updater.join_functions(self.stage, self.stage, False)
        self.assertEqual((self.stage / 'armgt-game').read_bytes(), b'original')
        self.assertEqual(sorted(p.name for p in self.stage.rglob('*') if p.is_file()), ['armgt-game'])

    def test_joins_once_per_version(self):
        updater.join_functions(self.stage, self.stage, True)
        self.fuse.assert_called_once()
        self.joined(self.tool.VERSION)
        updater.join_functions(self.stage, self.stage, True)
        self.fuse.assert_called_once()
        self.joined(self.tool.VERSION - 1)
        updater.join_functions(self.stage, self.stage, True)
        self.assertEqual(self.fuse.call_count, 2)

    def test_failure_is_not_repeated_until_the_tool_changes(self):
        self.fuse.side_effect = RuntimeError('no compiler')
        updater.join_functions(self.stage, self.stage, True)
        updater.join_functions(self.stage, self.stage, True)
        self.assertEqual(self.fuse.call_count, 1)
        with patch.object(self.tool, 'VERSION', self.tool.VERSION + 1):
            updater.join_functions(self.stage, self.stage, True)
        self.assertEqual(self.fuse.call_count, 2)
        self.assertEqual((self.stage / 'armgt-game').read_bytes(), b'joined')

    def test_stopping_is_not_a_failure(self):
        self.fuse.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            updater.join_functions(self.stage, self.stage, True)
        self.assertFalse((self.stage / self.tool.FAILED).exists())



class PrepareSwitches(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix='test stage ')
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.binary = root / 'armgt-game'
        self.cache = root / 'jit/key'
        (root / 'runtime').mkdir()
        (root / 'runtime/aot_image.inc').write_text('constexpr Address executable_base = 1099511627776;\n')
        (root / 'jump_tables.py').write_text('')
        self.addCleanup(patch.stopall)
        patch.dict('os.environ', {'ARMGT_JIT_CACHE_DIR': str(self.cache), 'ARMGT_JIT_PYTHON': 'python',
                                  'ARMGT_JIT_SCRIPT': str(root / 'jit_one.py')}).start()
        self.output = b'library'
        self.code = 0
        self.run_tool = patch.object(subprocess, 'run', side_effect=self.compile).start()

    def compile(self, args, **kwargs):
        self.assertEqual(args[2:5], ['eboot.bin', '0x10000000000', 'switches'])
        self.assertEqual(args[6:], ['--stage', str(self.binary)])
        if self.output:
            Path(args[5]).write_bytes(self.output)
        return subprocess.CompletedProcess(args, self.code, 'Prepared 3 switch targets.\n', 'line\nno compiler\n')

    def prepare(self):
        updater.prepare_switches(self.binary, Path('eboot.bin'))
        updater.prepare_switches(self.binary, Path('eboot.bin'))
        self.run_tool.assert_called_once()
        return sorted(p.name for p in self.cache.iterdir())

    def test_once(self):
        self.assertEqual(self.prepare(), ['switches-2.dylib'])

    def test_complete_stage(self):
        self.output = None
        self.assertEqual(self.prepare(), ['switches-2.done'])

    def test_failure_is_not_repeated(self):
        self.output, self.code = None, 1
        self.assertEqual(self.prepare(), ['switches-2.failed'])
        self.assertIn('no compiler', (self.cache / 'switches-2.failed').read_text())

    def test_older_tools_are_left_alone(self):
        (self.binary.parent / 'jump_tables.py').unlink()
        updater.prepare_switches(self.binary, Path('eboot.bin'))
        self.run_tool.assert_not_called()

if __name__ == '__main__':
    unittest.main()
