#!/usr/bin/env python3
"""Convert synthetic PS4 executables, and keep every file the player supplied."""
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cpu-arm64"))
import game_elf

LOAD, DYNAMIC = 1, 2


def plain(text):
    """An ELF with a loaded part, a table inside that part and a version after everything."""
    code, version = text.encode() * 40, b"version!"
    headers = [(LOAD, 0x100, len(code)), (DYNAMIC, 0x110, 16), (game_elf.SCE_VERSION, 0x100 + len(code), len(version))]
    out = bytearray(b"\x7fELF" + bytes([2, 1, 1]) + bytes(9))
    out += struct.pack("<HHIQQQIHHHHHH", 0xFE10, 62, 1, 0, 64, 0, 0, 64, 56, len(headers), 0, 0, 0)
    for kind, offset, size in headers:
        out += struct.pack("<IIQQQQQQ", kind, 5, offset, 0, 0, size, size, 1)
    return bytes(out.ljust(0x100, b"\0")) + code + version


def packed(elf, flags=0x4, stored=None):
    """The same ELF as a fake-signed SELF: a digest segment, then the code."""
    size = len(elf) - 0x100 - 8
    start = 32 + 2 * 32 + 64 + 3 * 56 + 48
    parts = struct.pack("<QQQQ", 0x10000 | flags & 4, start, 32, 32) + struct.pack("<QQQQ", 0x800 | flags, start + 32, stored or size, size)
    length = start + 32 + size
    head = game_elf.SELF + bytes([0, 1, 1, 0x12]) + struct.pack("<IHHQHHI", 0x101, start, 0, length, 2, 0x22, 0)
    return (head + parts + elf[:64 + 3 * 56]).ljust(start, b"\0") + b"\xaa" * 32 + elf[0x100:]


def described(**fields):
    """A param.sfo with these text fields."""
    keys = values = rows = b""
    for key, text in fields.items():
        value = text.encode() + b"\0"
        rows += struct.pack("<HHIII", len(keys), 0x204, len(value), len(value), len(values))
        keys += key.encode() + b"\0"
        values += value
    start = 20 + len(rows)
    return struct.pack("<4sIIII", b"\0PSF", 0x101, start, start + len(keys), len(fields)) + rows + keys + values


class GameElf(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.game = Path(temporary.name) / "Game"
        self.elf = self.game / "elf"
        (self.game / "sce_module").mkdir(parents=True)
        self.write("eboot.bin", packed(plain("eboot")))
        self.write("sce_module/libc.prx", packed(plain("libc")))
        self.write("logiWheel.prx", packed(plain("wheel")))
        self.write("data.vol", b"data")

    def write(self, name, data):
        (self.game / name).write_bytes(data)

    def files(self, folder=None):
        folder = folder or self.game
        return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    def refuses(self, text):
        before = self.files()
        with self.assertRaises(ValueError) as caught:
            game_elf.prepare(self.elf)
        self.assertIn(text, str(caught.exception))
        self.assertEqual(self.files(), before)

    def test_unwrap(self):
        elf = plain("code")
        self.assertEqual(game_elf.unwrap(packed(elf), "a"), elf)
        self.assertEqual(game_elf.unwrap(elf, "a"), elf)
        for flags in (0x6, 0xC):
            with self.assertRaises(game_elf.Unusable):
                game_elf.unwrap(packed(elf, flags), "a")
        with self.assertRaises(game_elf.Unusable):
            game_elf.unwrap(b"\x12" * 200, "a")

    def test_damaged(self):
        whole = packed(plain("code"))
        for size in range(4, len(whole)):
            with self.assertRaises(ValueError, msg=size):
                game_elf.unwrap(whole[:size], "a")
        with self.assertRaises(ValueError):
            game_elf.unwrap(packed(plain("code"), stored=16), "a")

    def test_converts_once_and_keeps_the_dump(self):
        before = self.files()
        self.assertTrue(game_elf.prepare(self.elf))
        made = self.files(self.elf)
        self.assertEqual(made.pop(game_elf.MARKER)[:1], b"{")
        self.assertEqual(made, {"eboot.bin": plain("eboot"), "sce_module/libc.prx": plain("libc"), "logiWheel.prx": plain("wheel")})
        self.assertEqual({k: v for k, v in self.files().items() if not k.startswith("elf/")}, before)
        game_elf.check(self.elf)
        self.assertFalse(game_elf.prepare(self.elf))

    def test_follows_an_update(self):
        game_elf.prepare(self.elf)
        self.write("eboot.bin", packed(plain("newer eboot")))
        self.write("sce_module/extra.prx", packed(plain("extra")))
        (self.game / "logiWheel.prx").unlink()
        self.write("elf/mine.txt", b"mine")
        self.assertTrue(game_elf.prepare(self.elf))
        made = self.files(self.elf)
        self.assertEqual(made["eboot.bin"], plain("newer eboot"))
        self.assertEqual(made["sce_module/extra.prx"], plain("extra"))
        self.assertEqual(made["mine.txt"], b"mine")
        self.assertNotIn("logiWheel.prx", made)
        self.assertFalse(game_elf.prepare(self.elf))

    def test_an_interrupted_conversion_runs_again(self):
        game_elf.prepare(self.elf)
        marker = self.elf / game_elf.MARKER
        marker.write_text(json.dumps({"files": {name: None for name in json.loads(marker.read_text())["files"]}}))
        (self.elf / "sce_module/libc.prx").unlink()
        self.assertTrue(game_elf.prepare(self.elf))
        self.assertEqual((self.elf / "sce_module/libc.prx").read_bytes(), plain("libc"))

    def test_keeps_a_supplied_folder(self):
        (self.elf / "sce_module").mkdir(parents=True)
        self.write("elf/eboot.bin", plain("own"))
        self.write("elf/sce_module/libc.prx", plain("own libc"))
        before = self.files()
        self.assertFalse(game_elf.prepare(self.elf))
        self.assertEqual(self.files(), before)
        (self.elf / "eboot.bin").unlink()
        self.refuses("already has sce_module/libc.prx")

    def test_explains_what_is_wrong(self):
        self.write("sce_module/libc.prx", packed(plain("libc"), 0x6))
        self.refuses("sce_module/libc.prx is still encrypted")
        self.assertFalse(self.elf.exists())
        (self.game / "sce_module/libc.prx").unlink()
        self.refuses("no .prx files")
        (self.game / "eboot.bin").unlink()
        self.refuses("needs eboot.bin and sce_module")

    def test_optional_and_metadata_files(self):
        self.write("logiWheel.prx", b"\x12" * 64)
        self.write("sce_module/._libc.prx", b"metadata")
        self.assertTrue(game_elf.prepare(self.elf))
        self.assertEqual(set(self.files(self.elf)), {"eboot.bin", "sce_module/libc.prx", game_elf.MARKER})
        self.assertFalse(game_elf.prepare(self.elf))

    def test_marker_cannot_reach_other_files(self):
        game_elf.prepare(self.elf)
        (self.elf / game_elf.MARKER).write_text('{"files": {"../data.vol": null, "/etc/hosts": null}}')
        with self.assertRaises(ValueError):
            game_elf.prepare(self.elf)
        self.assertEqual((self.game / "data.vol").read_bytes(), b"data")

    @unittest.skipIf(os.geteuid() == 0, "root can write anywhere")
    def test_read_only_game(self):
        self.game.chmod(0o500)
        self.addCleanup(self.game.chmod, 0o700)
        self.refuses("can’t write to the game folder")

    def test_version(self):
        (self.game / "sce_sys").mkdir()
        check = lambda **fields: (self.write("sce_sys/param.sfo", described(**fields)), game_elf.check_version(self.elf))
        # An updated dump keeps 01.00 in either field.
        check(TITLE_ID="CUSA24769", APP_VER="01.00", VERSION="01.71")
        check(APP_VER="01.71", VERSION="01.00")
        for fields, text in (({"APP_VER": "01.00", "VERSION": "01.00"}, "GT7 1.00. armGT needs version 1.71"),
                             ({"APP_VER": "01.00", "VERSION": "01.73"}, "GT7 1.73. armGT only works with version 1.71")):
            with self.assertRaisesRegex(ValueError, text):
                check(**fields)
        # The executable of 1.71 decides, whether it's the game's own or supplied.
        whole, layout = game_elf.CODE, game_elf.code_layout(self.game / "eboot.bin")
        self.assertEqual(layout, (0, 200))
        self.addCleanup(setattr, game_elf, "CODE", whole)
        game_elf.CODE = layout
        check(APP_VER="01.00", VERSION="01.00")
        self.elf.mkdir()
        self.write("elf/eboot.bin", plain("another"))
        with self.assertRaises(ValueError):
            check(APP_VER="01.00", VERSION="01.00")
        # What can't be identified is let through.
        check(TITLE_ID="CUSA24769")
        check(VERSION="new")
        good = described(APP_VER="01.00")
        for data in (b"", b"\0PSF", good[:30], b"x" * 200):
            self.write("sce_sys/param.sfo", data)
            game_elf.check_version(self.elf)
        (self.game / "sce_sys/param.sfo").unlink()
        game_elf.check_version(self.elf)

    def test_command(self):
        run = lambda: subprocess.run([sys.executable, ROOT / "cpu-arm64/game_elf.py", self.elf], capture_output=True, text=True)
        self.assertEqual(run().returncode, 0)
        self.write("elf/sce_module/libc.prx", packed(plain("libc")))
        result = run()
        self.assertEqual(result.returncode, 1)
        self.assertIn("isn’t converted yet", result.stderr)


if __name__ == "__main__":
    unittest.main()
