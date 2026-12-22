"""Native launch checks that do not require a game, GPU or logged-in desktop."""

import contextlib
import io
import json
import os
from pathlib import Path
import signal
import socket
import struct
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import launch_gt7_armgt as launcher
import cache_files as package_app
from armgt_renderer_app import RendererGuest, _launch_environment
import armgt_server
from armgt_memory import MIB, MacMemory, MemoryGuard, MemoryLimit


class NativeLaunchTests(unittest.TestCase):
    def test_jit_pairs_use_explicit_cache_and_resolve_individual_links(self):
        stage = self.root / "stage"
        cache = stage / "runtime/jit-cache"
        cache.mkdir(parents=True)
        external = self.root / "other"
        external.mkdir()
        shared = self.root / "linked"
        shared.write_bytes(bytes.fromhex("cffaedfe"))
        symbol = "_armgt_guest_10000000100\n"
        for directory, name in ((cache, "one-100"), (external, "two-100")):
            (directory / (name + ".dylib")).symlink_to(shared)
            (directory / (name + ".syms")).write_text(symbol)
            (directory / "old.log").write_text("exclude")
        with patch.object(package_app, "run", return_value=symbol + "_non_guest\n"):
            self.assertEqual([p.name for p in package_app.jit_files(stage, None)],
                             ["one-100.dylib", "one-100.syms"])
            files = package_app.jit_files(stage, external)
            self.assertEqual([p.name for p in files], ["two-100.dylib", "two-100.syms"])
        target = self.root / "port/runtime/jit-cache"
        for path in files:
            package_app.copy_tree(path, target / path.name)
        shared.unlink()
        self.assertEqual((target / "two-100.dylib").read_bytes(), bytes.fromhex("cffaedfe"))
        self.assertEqual((target / "two-100.syms").read_text(), symbol)

    def test_jit_cache_rejects_missing_incomplete_invalid_and_stale_pairs(self):
        stage, cache = self.root / "stage", self.root / "jit"
        self.assertEqual(package_app.jit_files(stage, None), [])
        with self.assertRaisesRegex(ValueError, "missing JIT"):
            package_app.jit_files(stage, cache)
        cache.mkdir()
        with self.assertRaisesRegex(ValueError, "empty JIT"):
            package_app.jit_files(stage, cache)
        lib, table = cache / "test.dylib", cache / "test.syms"
        table.write_text("_armgt_guest_1\n")
        with self.assertRaisesRegex(ValueError, "incomplete JIT"):
            package_app.jit_files(stage, cache)
        lib.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "invalid JIT library"):
            package_app.jit_files(stage, cache)
        lib.write_bytes(bytes.fromhex("cffaedfe"))
        with patch.object(package_app, "run", return_value="_armgt_guest_2\n"):
            with self.assertRaisesRegex(ValueError, "do not match"):
                package_app.jit_files(stage, cache)
        table.write_text("invalid")
        with self.assertRaisesRegex(ValueError, "invalid JIT symbol"):
            package_app.jit_files(stage, cache)
        table.unlink()
        with self.assertRaisesRegex(ValueError, "incomplete JIT"):
            package_app.jit_files(stage, cache)

    def test_packaged_stage_image_survives_removing_development_stage(self):
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            source = base / "shared.bin"
            source.write_bytes(b"stage image")
            stage = base / "image-1-0.bin"
            stage.symlink_to(source.name)
            target = base / "port" / "game" / stage.name
            package_app.copy_tree(stage, target)
            source.unlink()
            self.assertFalse(target.is_symlink())
            self.assertEqual(target.read_bytes(), b"stage image")

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.game = self.root / "game"
        (self.game / "sce_sys").mkdir(parents=True)
        self.renderer = self.root / "renderer"
        for binary in (self.renderer, self.root / "armgt-game"):
            binary.touch(mode=0o700)
        self.args = ["launch", "--daemon-bin", str(self.renderer), "--stage", str(self.root),
                     "--app0", str(self.game), "--guest-data", str(self.root / "save"),
                     "--user-dir", str(self.root / "cache")]

    def run_launcher(self, at_start, *extra, guest_running=False, at_guest=None):
        self.daemon = Mock()
        self.daemon.pid = 12300
        self.daemon.poll.return_value = None
        self.commands = []
        self.environments = []
        self.errors = io.StringIO()

        def launch(command, **kwargs):
            self.commands.append(command)
            self.environments.append(kwargs["env"])
            if command[0] == str(self.renderer.resolve()):
                at_start()
                Path(command[command.index("--shm") + 1]).write_bytes(b"ready")
                return self.daemon
            if at_guest:
                at_guest(kwargs["env"])
            self.guest = Mock(pid=12301, returncode=None if guest_running else 0)
            self.guest.poll.side_effect = [None, 0] if guest_running else [0]
            return self.guest

        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", self.args + list(extra)))
            stack.enter_context(patch.object(launcher, "LAUNCH_LOCK_DIR", self.root))
            stack.enter_context(patch.object(launcher, "active_gt7_processes", return_value=[]))
            stack.enter_context(patch.object(launcher, "native_direct_memory",
                                             return_value=contextlib.nullcontext(3)))
            stack.enter_context(patch.object(launcher.subprocess, "check_output", return_value="arm64"))
            stack.enter_context(patch.object(launcher.subprocess, "Popen", side_effect=launch))
            stack.enter_context(patch.object(launcher.time, "sleep"))
            stack.enter_context(contextlib.redirect_stderr(self.errors))
            return launcher.main()

    def test_debug_settings_require_support_only_when_disabling(self):
        runtime = self.root / "runtime/libarmgt_runtime.dylib"
        runtime.parent.mkdir()
        runtime.write_bytes(b"old")
        with patch.dict(os.environ, ARMGT_DEBUG_SETTINGS="0"):
            with self.assertRaisesRegex(RuntimeError, "Debug Settings"):
                self.run_launcher(lambda: None)
            self.assertFalse(self.commands)
            runtime.write_bytes(b"ARMGT_DEBUG_SETTINGS")
            with self.assertRaisesRegex(RuntimeError, "without free cars"):
                self.run_launcher(lambda: None)
            self.assertFalse(self.commands)
            save = self.root / "save/download0/gt7save.bin"
            save.parent.mkdir(parents=True, exist_ok=True)
            save.write_bytes(b"existing")
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertEqual(save.read_bytes(), b"existing")
            save.unlink()
            runtime.write_bytes(b"ARMGT_DEBUG_SETTINGS\0[armgt-starter-fleet]")
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertEqual(self.environments[1]["ARMGT_DEBUG_SETTINGS"], "0")
        runtime.write_bytes(b"old")
        with patch.dict(os.environ, ARMGT_DEBUG_SETTINGS="1"):
            self.assertEqual(self.run_launcher(lambda: None), 0)

    def test_local_shop_is_ephemeral_and_can_be_disabled(self):
        def inspect(env):
            path = Path(env["ARMGT_LOCAL_SHOP_FILE"])
            self.assertEqual(path.parent, Path(env["TMPDIR"]))
            summary = json.loads(path.read_text())
            self.assertEqual(summary["used_car_dealer"]["online_car_shop"]["cars"], [])
            self.assertRegex(summary["brand_central_dealer"]["date"], r"^[0-9]{8}$")
        with patch.dict(os.environ, ARMGT_LOCAL_SHOP="1", ARMGT_LOCAL_SHOP_FILE="/stale"):
            self.assertEqual(self.run_launcher(lambda: None, at_guest=inspect), 0)
            self.assertNotIn("ARMGT_LOCAL_SHOP_FILE", self.environments[0])
            self.assertFalse(Path(self.environments[1]["ARMGT_LOCAL_SHOP_FILE"]).exists())
        with patch.dict(os.environ, ARMGT_LOCAL_SHOP="0", ARMGT_LOCAL_SHOP_FILE="/stale"):
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertNotIn("ARMGT_LOCAL_SHOP_FILE", self.environments[1])

    def test_keyboard_and_invite_are_session_private(self):
        invite = "127.0.0.1:7891:" + "ab"*16
        def inspect(env):
            renderer = self.environments[0]
            self.assertNotIn("ARMGT_LAN", renderer)
            self.assertNotIn("ARMGT_LAN", env)
            self.assertEqual(renderer["ARMGT_TEXT_INPUT"], env["ARMGT_TEXT_INPUT"])
            for key in ("ARMGT_TEXT_INPUT", "ARMGT_LAN_FILE"):
                path = Path(env[key])
                self.assertEqual(path.parent, Path(env["TMPDIR"]))
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(Path(env["ARMGT_TEXT_INPUT"]).read_bytes(), bytes(4096))
            self.assertEqual(Path(env["ARMGT_LAN_FILE"]).read_text(), invite)
        with patch.dict(os.environ, ARMGT_LAN=invite, ARMGT_LAN_SLOT="1"):
            self.assertEqual(self.run_launcher(lambda: None, at_guest=inspect), 0)
            for key in ("ARMGT_TEXT_INPUT", "ARMGT_LAN_FILE"):
                self.assertFalse(Path(self.environments[1][key]).exists())

    def test_controller_isolation_is_opt_in(self):
        self.assertEqual(self.run_launcher(lambda: None), 0)
        self.assertNotIn("--live-input-only", self.commands[0])
        self.assertEqual(self.run_launcher(lambda: None, "--live-input", str(self.root / "pad"),
                                           "--live-input-only"), 0)
        self.assertIn("--live-input-only", self.commands[0])
        self.assertEqual(len(self.commands), 2)

    def test_renderer_exit_during_play(self):
        for status in (0, 7, -signal.SIGBUS):
            with self.subTest(status=status):
                def setup():
                    self.daemon.poll.side_effect = [None, status, status]

                rc = self.run_launcher(setup, guest_running=True)
                self.assertEqual(rc, 128 - status if status < 0 else status)
                self.guest.terminate.assert_called_once()
                if status:
                    self.assertIn("armgt-daemon", self.errors.getvalue())

    def test_game_directory_lost_at_renderer_exit(self):
        def on_poll():
            if len(self.commands) == 1:
                return None
            if self.game.exists():
                self.game.rename(self.root / "unmounted")
            return -signal.SIGBUS

        def setup():
            self.daemon.poll.side_effect = on_poll

        self.assertEqual(self.run_launcher(setup, guest_running=True), 75)
        self.guest.terminate.assert_called_once()
        self.assertIn("game directory", self.errors.getvalue())

    def test_isolation_needs_a_command_file(self):
        with self.assertRaises(SystemExit) as failure:
            self.run_launcher(lambda: None, "--live-input-only")
        self.assertEqual(failure.exception.code, 2)
        self.assertFalse(self.commands)
        self.assertIn("requires --live-input", self.errors.getvalue())

    def test_shader_cache_can_be_disabled_without_touching_saves(self):
        self.assertEqual(self.run_launcher(lambda: None), 0)
        command = self.commands[0]
        self.assertEqual(command[command.index("--user-dir") + 1], str((self.root / "cache").resolve()))
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, "--no-shader-cache")
        self.assertFalse(self.commands)
        del self.args[-2:]
        with patch.object(launcher, "ARMGT_ROOT", self.root):
            self.assertEqual(self.run_launcher(lambda: None, "--no-shader-cache"), 0)
            self.assertNotIn("--user-dir", self.commands[0])
            self.assertFalse((self.root / "local/metal-cache-v1").exists())
            self.assertEqual(self.environments[1]["ARMGT_GUEST_DATA"], str((self.root / "save").resolve()))
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertIn("--user-dir", self.commands[0])
            self.assertTrue((self.root / "local/metal-cache-v1").is_dir())

    def test_bounded_stage_cache(self):
        for value in ("0", "-1", "16385"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--stage-cache-mib", value)
            self.assertFalse(self.commands)
        with patch.dict(os.environ):
            os.environ.pop("ARMGT_STAGE_CACHE_MIB", None)
            self.assertEqual(self.run_launcher(lambda: None, "--stage-cache-mib", "512"), 0)
            self.assertEqual(self.environments[0]["ARMGT_STAGE_CACHE_MIB"], "512")
            self.assertNotIn("ARMGT_STAGE_CACHE_MIB", self.environments[1])
        del self.args[-2:]
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, "--no-shader-cache", "--stage-cache-mib", "512")
        self.assertFalse(self.commands)

    def test_memory_limit_requires_a_positive_integer(self):
        for value in ("0", "-1", "nan"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--memory-limit-mib", value)
            self.assertFalse(self.commands)
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, "--max-swap-growth-mib", "512")
        self.assertFalse(self.commands)

    def test_disk_reserve_requires_a_positive_integer(self):
        for value in ("0", "-1", "nan"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--min-free-space-mib", value)
            self.assertFalse(self.commands)

    def test_footprint_only_requires_an_unambiguous_memory_limit(self):
        for extra in [(), ("--memory-limit-mib", "10490", "--max-swap-growth-mib", "256"),
                      ("--memory-limit-mib", "10490", "--loading-marker", str(self.root / "loading"))]:
            with self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--memory-limit-only", *extra)
        with patch.object(launcher, "MemoryGuard") as guard, contextlib.redirect_stdout(io.StringIO()):
            args = ("--memory-limit-only", "--memory-limit-mib", "10490", "--preflight")
            self.assertEqual(self.run_launcher(lambda: None, *args), 0)
            self.assertTrue(guard.call_args.kwargs["footprint_only"])
            with patch.object(launcher.shutil, "disk_usage", return_value=Mock(free=49152 * MIB)):
                self.assertEqual(self.run_launcher(lambda: None, *args, "--min-free-space-mib", "49152"), 75)
        self.assertFalse(self.commands)

    def test_loading_marker_requires_a_guard_and_a_new_file(self):
        marker = self.root / "loading"
        args = ("--loading-marker", str(marker))
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, *args)
        with patch.object(launcher, "MemoryGuard") as guard, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.run_launcher(lambda: None, *args, "--memory-limit-mib", "8500",
                                               "--preflight"), 0)
            self.assertEqual(guard.call_args.kwargs["loading_marker"], marker)
        marker.touch()
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, *args, "--memory-limit-mib", "8500")
        self.assertFalse(self.commands)

    def test_low_disk_space_prevents_launch_without_memory_guard(self):
        with patch.object(launcher.shutil, "disk_usage", return_value=Mock(free=500 * MIB)) as usage:
            self.assertEqual(self.run_launcher(lambda: None, "--min-free-space-mib", "500"), 75)
        usage.assert_called_once_with("/System/Volumes/Data")
        self.assertIn("500 MiB free", self.errors.getvalue())
        self.assertFalse(self.commands)

    def test_preflight_observes_requested_limits_without_creating_data(self):
        args = ["--preflight", "--memory-limit-mib", "7168", "--min-free-space-mib", "49152"]
        with patch.object(launcher, "MemoryGuard") as guard, \
                patch.object(launcher.shutil, "disk_usage", return_value=Mock(free=49152 * MIB)), \
                contextlib.redirect_stdout(io.StringIO()):
            guard.return_value.check.side_effect = MemoryLimit("macOS memory pressure")
            self.assertEqual(self.run_launcher(lambda: None, *args), 75)
            self.assertIn("pressure", self.errors.getvalue())
            guard.return_value.check.side_effect = None
            self.assertEqual(self.run_launcher(lambda: None, *args), 75)
            self.assertIn("startup disk reserve", self.errors.getvalue())
            self.assertEqual(self.run_launcher(lambda: None, "--preflight"), 0)
        self.assertFalse(self.commands)
        self.assertFalse((self.root / "save").exists())

    def test_server_is_hidden_silent_and_separate(self):
        control = self.root / "control"
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, "--server", str(control))
        with patch.dict(os.environ, ARMGT_LAN="127.0.0.1:7891:" + "ab" * 16):
            with self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--server", str(control), "--fullscreen")
            seen = []
            def at_guest(env):
                seen.append(armgt_server.processes(self.root))
                self.assertEqual((control / "view").read_text(), "1\n")
            self.assertEqual(self.run_launcher(lambda: None, "--server", str(control), at_guest=at_guest), 0)
        renderer, guest = self.environments
        self.assertEqual(seen, [[12300]])
        self.assertEqual(renderer["ARMGT_SERVER_VIEW_FILE"], str((control / "view").resolve()))
        self.assertEqual((guest["ARMGT_AUDIO"], guest["ARMGT_GUEST_UI_ROLE"]), ("0", "0"))
        self.assertFalse((self.root / armgt_server.RECORD).exists())
        self.assertEqual(armgt_server.processes(self.root), [])

    def test_game_can_start_next_to_a_server(self):
        (self.root / armgt_server.RECORD).write_text("[7]")
        self.assertEqual(armgt_server.processes(self.root), [])  # Left over from a crash.
        with armgt_server.Server(self.root / "control", self.root) as server:
            server.record([12300, 12301])
            self.assertEqual(armgt_server.processes(self.root), [12300, 12301])
            with self.assertRaisesRegex(RuntimeError, "server is running"):
                armgt_server.Server(self.root / "control", self.root).__enter__()
            with patch("armgt_runtime_update.update_on_play") as update, \
                    patch.object(launcher, "MemoryGuard"), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertEqual(self.run_launcher(lambda: None, "--update-runtime"), 0)
            update.assert_not_called()
            self.assertIn("updates wait", output.getvalue())
            with patch.object(armgt_server.subprocess, "run") as run:
                server.poll()
                (self.root / "control/view").write_text("2")
                server.next = 0
                server.poll()
            self.assertEqual([call.args[0][1] for call in run.call_args_list], ["-B", "-B", "-b", "-b"])
        listing = "    7 /x/armgt-game\n    8 /x/armgt-daemon\n"
        with patch.object(launcher.subprocess, "check_output", return_value=listing):
            self.assertEqual(launcher.active_gt7_processes("armgt-game", [7]), ["8 /x/armgt-daemon"])

    def test_server_opens_its_room_or_asks_for_help(self):
        for name in ("armGT1", "Sunday Cup #2", "Tom's Room!", "x" * 15):
            self.assertEqual(armgt_server.room_name(name), name)
        for name in ("", " Race", "Race ", "x" * 16, "a%s", "Café", "Race\n"):
            with self.assertRaises(ValueError):
                armgt_server.room_name(name)
        folder, keyboard = self.root / "control", self.root / "keyboard"
        keyboard.write_bytes(bytes(4096))
        with armgt_server.Server(folder, self.root) as server:
            log = self.root / "renderer.log"
            log.write_text("cut\n" + "[armgt-frame-cpu] 0 0 0 0 0 0 0 0 0 1692 0\n" * 9 + "cut")
            opener = armgt_server.RoomOpener(server, "Race 1", log, folder / "pad", keyboard)
            self.assertEqual(opener.draws(), 1692)
            with keyboard.open("r+b") as channel:
                channel.seek(4)
                channel.write(struct.pack("<I", 3))
            opener.type("Race 1")
            data = keyboard.read_bytes()
            self.assertEqual(struct.unpack_from("<II", data, 4), (3, 3))
            self.assertEqual(data[1050:1064].decode("utf-16-le"), "Race 1\0")
            with patch.object(opener, "open", side_effect=TimeoutError), patch.object(opener.stopped, "wait") as wait:
                def by_hand(seconds):
                    if seconds == 0.5:
                        self.assertEqual((folder / "state").read_text(), "help\n")
                        self.assertEqual(server.view_file.read_text(), "0\n")
                        (folder / "room").write_text("practice")
                    return False
                wait.side_effect = by_hand
                opener.run()
            self.assertEqual((folder / "state").read_text(), "open\n")
            self.assertEqual(server.view_file.read_text(), "2\n")

    def test_shared_limit_is_a_setting(self):
        with patch.object(armgt_server, "processes", return_value=[7]), \
                patch.object(launcher, "MemoryGuard") as guard:
            self.assertEqual(self.run_launcher(lambda: None, "--shared-memory-limit-mib", "11444"), 0)
            self.assertEqual(guard.return_value.shared_limit, 11444 * MIB)
            guard.reset_mock()
            self.assertEqual(self.run_launcher(lambda: None, "--shared-memory-limit-mib", "0"), 0)
            guard.assert_not_called()

    def test_server_and_game_share_13_gb(self):
        used = {7: 4000, 8: 3000, 9: 3000}
        system = Mock()
        system.pressure.return_value = 1
        system.swap.return_value = system.compilers.return_value = 0
        system.footprint.side_effect = lambda pid: used.get(pid, 0) * MIB
        with patch("armgt_memory.MacMemory", return_value=system), contextlib.redirect_stderr(io.StringIO()):
            for limit in (10490, None):
                used[8] = 3000
                guard = MemoryGuard(limit, footprint_only=True)
                guard.server = lambda: [7]
                guard.check(8, 9)
                used[8] = 5300
                guard.check(8, 9)  # 12300 MiB, above the limit for a game alone.
                used[8] = 5400
                with self.assertRaisesRegex(MemoryLimit, "combined footprint"):
                    guard.check(8, 9)
                guard.server, guard.next_scan = list, 0  # The server stopped.
                guard.check(8, 9)
                used[8] = 7600
                if limit:
                    with self.assertRaisesRegex(MemoryLimit, "combined footprint"):
                        guard.check(8, 9)
                else:
                    guard.check(8, 9)
        with patch.object(launcher, "MemoryGuard") as guard, \
                patch.object(armgt_server, "processes", return_value=[7]):
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertIsNone(guard.call_args.args[0])
            self.assertEqual(guard.return_value.server(), [7])

    def test_unavailable_disk_measurement_stops_renderer_warmup(self):
        with patch.object(launcher.shutil, "disk_usage", side_effect=[Mock(free=900 * MIB), OSError("test")]):
            self.assertEqual(self.run_launcher(lambda: None, "--min-free-space-mib", "500"), 75)
        self.assertIn("free space unavailable", self.errors.getvalue())
        self.assertEqual(len(self.commands), 1)
        self.daemon.send_signal.assert_called_once_with(signal.SIGTERM)

    def test_disk_reserve_and_memory_guard_during_play(self):
        def remaining(volume):
            self.assertEqual(volume, "/System/Volumes/Data")
            return Mock(free=(499 if len(self.commands) == 2 else 900) * MIB)
        with patch.object(launcher, "MemoryGuard") as guard, \
                patch.object(launcher.shutil, "disk_usage", side_effect=remaining):
            self.assertEqual(self.run_launcher(lambda: None, "--min-free-space-mib", "500",
                                               "--memory-limit-mib", "7168", guest_running=True), 75)
        self.assertIn("499 MiB free", self.errors.getvalue())
        guard.return_value.check.assert_called_with(self.daemon.pid, self.guest.pid)
        self.guest.terminate.assert_called_once()
        self.daemon.send_signal.assert_called_once_with(signal.SIGTERM)
        self.assertLessEqual(self.daemon.wait.call_args.kwargs["timeout"], 0.25)

    def test_disk_reserve_opt_in_and_above_threshold(self):
        with patch.object(launcher.shutil, "disk_usage", return_value=Mock(free=501 * MIB)) as usage:
            self.assertEqual(self.run_launcher(lambda: None), 0)
            usage.assert_not_called()
            self.assertEqual(self.run_launcher(lambda: None, "--min-free-space-mib", "500"), 0)
            self.assertGreaterEqual(usage.call_count, 2)

    def test_memory_limit_applies_during_renderer_startup(self):
        with patch.object(launcher, "MemoryGuard") as guard:
            guard.return_value.check.side_effect = [None, launcher.MemoryLimit("renderer warmup")]
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "512"), 75)
        self.assertIn("renderer warmup", self.errors.getvalue())
        self.assertEqual(len(self.commands), 1)
        self.daemon.send_signal.assert_called_once_with(signal.SIGTERM)

    def test_background_compilation_policy(self):
        switch = "ARMGT_METAL_ASYNC_SHADERS"
        pool = "ARMGT_METAL_ASYNC_SHADER_THREADS"
        with patch.object(launcher, "MemoryGuard"), patch.dict(os.environ):
            os.environ.pop(switch, None)
            os.environ.pop(pool, None)
            self.assertEqual(self.run_launcher(lambda: None), 0)
            renderer, game = self.environments
            self.assertEqual(renderer.get(switch), "1")
            self.assertEqual(renderer.get(pool), "4")
            self.assertNotIn(switch, game)
            self.assertNotIn(pool, game)
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "7168"), 0)
            self.assertEqual(self.environments[0].get(pool), "2")
            os.environ[switch] = "0"
            os.environ[pool] = "3"
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertEqual(self.environments[0].get(switch), "0")
            self.assertEqual(self.run_launcher(lambda: None, "--async-shaders"), 0)
            self.assertEqual(self.environments[0].get(switch), "1")
            self.assertEqual(self.environments[0].get(pool), "3")
            os.environ[switch] = "1"
            self.assertEqual(self.run_launcher(lambda: None, "--no-async-shaders"), 0)
            self.assertEqual(self.environments[0].get(switch), "0")

    def test_race_profile_is_explicit_and_specific_to_the_race_and_build(self):
        control = self.root / "phase"
        def launch(mode, name):
            self.assertEqual(self.run_launcher(
                lambda: None, "--race-prewarm", mode, "--race-profile", name,
                "--race-phase-file", str(control)), 0)
            renderer, game = self.environments
            self.assertEqual(renderer["ARMGT_RACE_PREWARM"], mode)
            self.assertEqual(renderer["ARMGT_RACE_PHASE_FILE"], str(control.resolve()))
            self.assertNotIn("ARMGT_RACE_KEY", game)
            return renderer["ARMGT_RACE_KEY"]

        with patch.dict(os.environ, {"ARMGT_RACE_PREWARM": "auto", "ARMGT_RACE_ARCHIVE_MIB": "64"}):
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertNotIn("ARMGT_RACE_PREWARM", self.environments[0])
            self.assertNotIn("ARMGT_RACE_ARCHIVE_MIB", self.environments[0])
        first = launch("record", "Spa-20-wet")
        self.assertRegex(first, r"^[0-9a-f]{64}$")
        self.assertEqual(first, launch("replay", "Spa-20-wet"))
        self.assertNotEqual(first, launch("replay", "Spa-20-dry"))
        self.renderer.write_bytes(b"other renderer")
        self.assertNotEqual(first, launch("replay", "Spa-20-wet"))
        self.renderer.write_bytes(b"")
        (self.root / "armgt-game").write_bytes(b"other stage")
        self.assertNotEqual(first, launch("replay", "Spa-20-wet"))
        self.assertFalse(control.exists())

    def test_race_prewarm_rejects_stale_control_and_missing_dependencies(self):
        control = self.root / "phase"
        opts = ("--race-prewarm", "auto", "--race-profile", "Spa-20-wet",
                "--race-phase-file", str(control))
        for args in (opts[:2], opts[:-2], opts[2:], (*opts, "--no-async-shaders")):
            with self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, *args)
            self.assertFalse(self.commands)
        control.write_text("complete\n")
        with self.assertRaises(SystemExit):
            self.run_launcher(lambda: None, *opts)
        self.assertFalse(self.commands)

    def test_native_race_archive_is_bounded_and_separate(self):
        option = "--race-archive-mib"
        var = "ARMGT_RACE_ARCHIVE_MIB"
        args = ("--race-profile", "Spa-20-wet", "--race-phase-file", str(self.root / "phase"))
        for mode, value in (("current", "40"), ("off", "1"), ("auto", "-1"), ("record", "65")):
            with self.assertRaises(SystemExit):
                self.run_launcher(lambda: None, "--race-prewarm", mode, *args, option, value)
            self.assertFalse(self.commands)
        for mode in ("replay", "record", "auto"):
            self.assertEqual(self.run_launcher(lambda: None, "--race-prewarm", mode, *args, option, "40",
                                               "--stage-cache-mib", "376", "--race-library-trace"), 0)
            renderer, game = self.environments
            self.assertEqual(renderer[var], "40")
            self.assertEqual(renderer["ARMGT_STAGE_CACHE_MIB"], "376")
            self.assertEqual(renderer["ARMGT_RACE_LIBRARY_TRACE"], "1")
            self.assertNotIn("ARMGT_RACE_LIBRARY_TRACE", game)
            self.assertNotIn(var, game)

    def test_budgeted_async_pipeline_priority(self):
        build = "ARMGT_ASYNC_COMPILE_QOS"
        reader = "ARMGT_ASYNC_READER_QOS"
        visible = "ARMGT_ASYNC_VISIBLE_PRIORITY"
        budget = ("--memory-limit-mib", "10490")
        with patch.object(launcher, "MemoryGuard"), patch.dict(os.environ):
            for key in (build, reader, visible, "ARMGT_METAL_ASYNC_SHADERS"):
                os.environ.pop(key, None)
            self.assertEqual(self.run_launcher(lambda: None, *budget), 0)
            renderer, game = self.environments
            self.assertEqual(renderer.get(build), "background")
            self.assertEqual(renderer.get(reader), "default")
            self.assertEqual(renderer.get(visible), "1")
            self.assertNotIn(visible, game)
            self.assertNotIn(build, game)
            self.assertNotIn(reader, game)
            self.assertEqual(self.run_launcher(lambda: None, *budget, "--no-async-shaders"), 0)
            self.assertNotIn(visible, self.environments[0])
            self.assertNotIn(build, self.environments[0])
            self.assertNotIn(reader, self.environments[0])
            self.assertEqual(self.run_launcher(lambda: None), 0)
            self.assertNotIn(build, self.environments[0])
            self.assertNotIn(reader, self.environments[0])
            os.environ[build] = "utility"
            self.assertEqual(self.run_launcher(lambda: None, *budget), 0)
            self.assertEqual(self.environments[0][build], "utility")
            self.assertNotIn(visible, self.environments[0])
            self.assertNotIn(reader, self.environments[0])
            os.environ[reader] = "user_initiated"
            self.assertEqual(self.run_launcher(lambda: None, *budget), 0)
            self.assertEqual(self.environments[0][reader], "user_initiated")
            del os.environ[build]
            os.environ[visible] = "0"
            self.assertEqual(self.run_launcher(lambda: None, *budget), 0)
            self.assertEqual(self.environments[0][visible], "0")

    def test_small_memory_budget_tunes_renderer_only(self):
        limited = {"ARMGT_LOW_MEMORY": "1", "ARMGT_MAX_ARCHIVE_MB": "0", "ARMGT_MSL_WARM_THREADS": "0",
                   "ARMGT_METAL_COMPILE_THREADS": "2", "ARMGT_TEX_CACHE_MB": "384"}
        with patch.object(launcher, "MemoryGuard"), patch.dict(os.environ):
            for key in limited:
                os.environ.pop(key, None)
            for args in ([], ["--memory-limit-mib", "10491"], ["--memory-limit-mib", "12288"]):
                self.assertEqual(self.run_launcher(lambda: None, *args), 0)
                self.assertTrue(limited.keys().isdisjoint(self.environments[0]))
            for value, textures, workers in (("7168", "384", "2"), ("8499", "384", "2"),
                                             ("8500", "896", "4"), ("10240", "896", "4"),
                                             ("10490", "896", "4")):
                self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", value), 0)
                renderer, game = self.environments
                self.assertEqual({key: renderer.get(key) for key in limited},
                                 {**limited, "ARMGT_TEX_CACHE_MB": textures,
                                  "ARMGT_METAL_COMPILE_THREADS": workers})
                self.assertTrue(limited.keys().isdisjoint(game))
            os.environ["ARMGT_METAL_COMPILE_THREADS"] = "1"
            os.environ["ARMGT_LOW_MEMORY"] = "0"
            os.environ["ARMGT_TEX_CACHE_MB"] = "512"
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "8500"), 0)
            self.assertEqual(self.environments[0]["ARMGT_METAL_COMPILE_THREADS"], "1")
            self.assertEqual(self.environments[0]["ARMGT_LOW_MEMORY"], "0")
            self.assertEqual(self.environments[0]["ARMGT_TEX_CACHE_MB"], "512")

    def test_combined_memory_limit_stops_both_children(self):
        order = []
        def check(renderer=None, game=None):
            if game is not None:
                self.assertEqual((renderer, game), (12300, 12301))
                self.daemon.send_signal.side_effect = lambda sig: order.append("stop renderer")
                self.guest.wait.side_effect = lambda timeout: order.append("wait guest")
                raise launcher.MemoryLimit("over budget")
        with patch.object(launcher, "MemoryGuard") as guard:
            guard.return_value.check.side_effect = check
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "1024",
                                               guest_running=True), 75)
        self.assertIn("over budget", self.errors.getvalue())
        self.guest.terminate.assert_called_once()
        self.daemon.send_signal.assert_called_once_with(signal.SIGTERM)
        self.assertEqual(order, ["stop renderer", "wait guest"])
        self.assertLessEqual(self.guest.wait.call_args.kwargs["timeout"], 0.25)
        self.assertLessEqual(self.daemon.wait.call_args.kwargs["timeout"], 0.25)

    def test_limit_forces_exit_if_graceful_stop_stalls(self):
        timeout = launcher.subprocess.TimeoutExpired("child", 0.25)
        def check(renderer=None, game=None):
            if game:
                self.guest.wait.side_effect = [timeout, None]
                self.daemon.wait.side_effect = [timeout, None]
                raise MemoryLimit("macOS memory pressure")
        with patch.object(launcher, "MemoryGuard") as guard:
            guard.return_value.check.side_effect = check
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "512",
                                               guest_running=True), 75)
        for child in (self.guest, self.daemon):
            child.kill.assert_called_once()
            self.assertEqual(child.wait.call_count, 2)

    def test_slow_kernel_teardown_keeps_memory_stop_reason(self):
        timeout = launcher.subprocess.TimeoutExpired("child", 0.25)
        def check(renderer=None, game=None):
            if game:
                self.guest.wait.side_effect = timeout
                self.daemon.wait.side_effect = timeout
                raise MemoryLimit("combined footprint limit")
        with patch.object(launcher, "MemoryGuard") as guard:
            guard.return_value.check.side_effect = check
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "512",
                                               guest_running=True), 75)
        message = self.errors.getvalue()
        self.assertIn("combined footprint limit", message)
        self.assertNotIn("startup after", message)
        for child in (self.guest, self.daemon):
            self.assertIn(str(child.pid), message)

    def test_pressure_before_launch_starts_nothing(self):
        with patch.object(launcher, "MemoryGuard") as guard:
            guard.return_value.check.side_effect = MemoryLimit("macOS memory pressure")
            self.assertEqual(self.run_launcher(lambda: None, "--memory-limit-mib", "512"), 75)
        self.assertFalse(self.commands)

    def test_drive_disappears_or_is_replaced_during_startup(self):
        for replace in (False, True):
            with self.subTest(replace=replace):
                def disconnect():
                    self.game.rename(self.root / "offline")
                    if replace:
                        (self.game / "sce_sys").mkdir(parents=True)

                with self.assertRaises(SystemExit) as failure:
                    self.run_launcher(disconnect)
                self.assertEqual(failure.exception.code, 2)
                self.assertIn("game directory changed", self.errors.getvalue())
                self.assertEqual(len(self.commands), 1)
                self.daemon.send_signal.assert_called_once_with(signal.SIGTERM)
                if not replace:
                    (self.root / "offline").rename(self.game)


class RendererGuestTests(unittest.TestCase):
    def test_renderer_flags_and_game_paths_are_independent(self):
        renderer = {"ARMGT_METAL_ASYNC_SHADERS": "1", "ARMGT_APP0": "old",
                    "ARMGT_NATIVE_DIRECT_FD": "6", "ARMGT_LAUNCH_SOCKET": "old"}
        guest = {"TMPDIR": "/path/to/temp", "ARMGT_APP0": "new", "ARMGT_SHM_PATH": "ipc",
                 "ARMGT_METAL_ASYNC_SHADERS": "0", "ARMGT_LAUNCH_SOCKET": "guest",
                 "ARMGT_STUB_UNKNOWN": "1", "ARMGT_PAUSE_BACKOFF_US": "4", "UNRELATED": "other"}
        actual = _launch_environment(renderer, "/stage/armgt-game", guest)
        self.assertEqual(actual["ARMGT_METAL_ASYNC_SHADERS"], "1")
        self.assertEqual(actual["ARMGT_APP0"], "new")
        self.assertEqual(actual["ARMGT_SHM_PATH"], "ipc")
        self.assertEqual(actual["ARMGT_PAUSE_BACKOFF_US"], "4")
        self.assertEqual(actual["ARMGT_LAUNCH_GAME"], "/stage/armgt-game")
        self.assertEqual(actual["ARMGT_LAUNCH_TMPDIR"], "/path/to/temp")
        self.assertNotIn("ARMGT_LAUNCH_SOCKET", actual)
        self.assertNotIn("ARMGT_NATIVE_DIRECT_FD", actual)
        self.assertNotIn("UNRELATED", actual)
        self.assertEqual(renderer["ARMGT_APP0"], "old")

    def test_guest_exit_status_may_arrive_in_fragments(self):
        reader, writer = socket.socketpair()
        with reader, writer:
            reader.setblocking(False)
            game = RendererGuest(reader, 2, "/stage/armgt-game")
            self.assertIsNone(game.poll())
            status = struct.pack("=i", -signal.SIGTERM)
            writer.sendall(status[:2])
            self.assertIsNone(game.poll())
            writer.sendall(status[2:])
            self.assertEqual(game.wait(1), -signal.SIGTERM)
            self.assertEqual(game.poll(), -signal.SIGTERM)

    def test_guest_disconnect_does_not_spin_on_eof(self):
        reader, writer = socket.socketpair()
        with reader, writer:
            reader.setblocking(False)
            game = RendererGuest(reader, 2, "/stage/armgt-game")
            writer.close()
            with patch("armgt_renderer_app._is_renderer", side_effect=[True, True, False]), \
                    patch("armgt_renderer_app.time.sleep") as delay:
                self.assertEqual(game.wait(1), 0)
                self.assertEqual(delay.call_count, 2)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.system = Mock()
        self.system.pressure.return_value = 1
        self.system.swap.return_value = 1500 * MIB
        self.system.compilers.return_value = 12 * MIB
        self.system.footprint.side_effect = lambda pid: {10: 80, 11: 6}.get(pid, 2) * MIB
        with patch("armgt_memory.MacMemory", return_value=self.system):
            self.guard = MemoryGuard(100, 25)
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_combined_footprint_includes_compilers(self):
        self.guard.check()
        self.guard.check(10)
        self.assertEqual(self.guard.peak, 94 * MIB)
        with self.assertRaisesRegex(MemoryLimit, "combined footprint"):
            self.guard.check(10, 11)
        self.assertEqual(self.guard.peak, 100 * MIB)

    def test_stop_on_pressure_or_missing_process_accounting(self):
        for level in (2, 4):
            self.system.pressure.return_value = level
            with self.assertRaisesRegex(MemoryLimit, "pressure"):
                self.guard.check()
        self.system.pressure.return_value = 1
        self.system.footprint.side_effect = PermissionError("test")
        with self.assertRaisesRegex(MemoryLimit, "unavailable"):
            self.guard.check(10)

    def test_footprint_only_keeps_measuring_and_stops_at_combined_limit(self):
        with patch("armgt_memory.MacMemory", return_value=self.system):
            guard = MemoryGuard(10490, footprint_only=True)
        values = {10: 5000, 11: 5475}
        self.system.footprint.side_effect = lambda pid: values.get(pid, 2) * MIB
        guard.check(10, 11)
        for level in (2, 4):
            self.system.pressure.return_value = level
            self.system.swap.return_value += 300 * MIB
            guard.check(10, 11)
        self.assertEqual(guard.peak, 10489 * MIB)
        values[11] += 1
        with self.assertRaisesRegex(MemoryLimit, "combined footprint"):
            guard.check(10, 11)
        self.assertEqual(guard.peak, 10490 * MIB)

    def test_marked_loading_warning_has_a_five_second_deadline(self):
        self.guard.loading_marker = Mock()
        self.guard.loading_marker.is_file.return_value = True
        self.system.footprint.side_effect = lambda _: 10 * MIB
        self.system.pressure.return_value = 2
        with patch("armgt_memory.time.monotonic", side_effect=[9, 10, 14.99, 15, 16, 17, 18]):
            with self.assertRaisesRegex(MemoryLimit, "pressure"):
                self.guard.check(10)
            self.guard.check(10, 11)
            self.guard.check(10, 11)
            with self.assertRaisesRegex(MemoryLimit, "pressure during loading"):
                self.guard.check(10, 11)
            self.system.pressure.return_value = 1
            self.guard.check(10, 11)
            self.system.pressure.return_value = 2
            self.guard.check(10, 11)
            self.guard.loading_marker.is_file.return_value = False
            with self.assertRaisesRegex(MemoryLimit, "pressure"):
                self.guard.check(10, 11)

    def test_marked_load_never_defers_critical_pressure_or_budgets(self):
        self.guard.loading_marker = Mock()
        self.guard.loading_marker.is_file.return_value = True
        self.system.pressure.return_value = 2
        with self.assertRaisesRegex(MemoryLimit, "combined footprint"):
            self.guard.check(10, 11)
        self.system.footprint.side_effect = lambda _: 10 * MIB
        self.guard.check(10, 11)
        self.system.pressure.return_value = 4
        with self.assertRaisesRegex(MemoryLimit, "pressure"):
            self.guard.check(10, 11)
        self.system.pressure.return_value = 2
        self.system.swap.return_value += 25 * MIB
        with self.assertRaisesRegex(MemoryLimit, "swap growth"):
            self.guard.check(10, 11)

    def test_swap_growth_measured_from_low_point(self):
        self.guard.check()
        self.system.swap.return_value = 1200 * MIB
        self.guard.check()
        self.system.swap.return_value = 1225 * MIB
        with self.assertRaisesRegex(MemoryLimit, "swap growth"):
            self.guard.check()

    @unittest.skipUnless(sys.platform == "darwin", "requires macOS")
    def test_current_process_and_system(self):
        system = MacMemory()
        self.assertGreater(system.footprint(os.getpid()), 0)
        self.assertGreaterEqual(system.compilers(), 0)
        self.assertIn(system.pressure(), (1, 2, 4))
        self.assertGreaterEqual(system.swap(), 0)


if __name__ == "__main__":
    unittest.main()
