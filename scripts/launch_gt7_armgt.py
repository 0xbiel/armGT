#!/usr/bin/env python3
"""Launch the native arm64 GT7 CPU bring-up."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, ExitStack
from pathlib import Path, PureWindowsPath

from armgt_memory import MIB, SHARED_LIMIT_MIB, MemoryGuard, MemoryLimit
import armgt_server

ARMGT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOOL = "notproton-preview-41069"
BOTTLE = "RyGT7-NotProton"
GAME = "GT7-CUSA24769-1.71-host-strchr.exe"
GAME_PROFILE = "CUSA24769.json"
VULKAN_SDK_LIB = Path("/opt/homebrew/lib")
LAUNCH_LOCK_DIR = Path.home() / "Library/Caches/armGT"
LOW_MEMORY_THRESHOLD_MIB = 10490  # 11 decimal GB, rounded down.


class DiskSpaceLimit(RuntimeError):
    """A native run would eat into the startup disk reserve."""


def same_game_directory(path, original):
    try:
        return os.path.samestat(original, path.stat()) and (path / "sce_sys").is_dir()
    except OSError:
        return False


def native_exit_code(game_rc, renderer_rc, app0, game_dir):
    # A window close is clean. A fault in either process invalidates the run,
    # including when both children have already exited on the same poll.
    if not game_rc and not renderer_rc:
        return 0
    if not same_game_directory(app0, game_dir):
        print(f"Native run failed: game directory changed or became unavailable: {app0}",
              file=sys.stderr, flush=True)
        return 75
    name, rc = ("armgt-game", game_rc) if game_rc else ("armgt-daemon", renderer_rc)
    reason = f"signal {-rc}" if rc < 0 else f"status {rc}"
    print(f"{name} exited with {reason}", file=sys.stderr, flush=True)
    return 128 - rc if rc < 0 else rc


def check_native_limits(guard, reserve_mib, renderer=None, game=None):
    if guard:
        guard.check(renderer, game)
    if reserve_mib is None:
        return
    # Metal compiler caches and swap can grow on the startup disk even
    # when both the game and --user-dir are on removable storage.
    try:
        free = shutil.disk_usage("/System/Volumes/Data").free
    except OSError as error:
        raise DiskSpaceLimit(f"startup disk free space unavailable ({error})") from error
    if free <= reserve_mib * MIB:
        raise DiskSpaceLimit(f"startup disk reserve ({free // MIB} MiB free, {reserve_mib} MiB reserved)")


def wait_for_native_exit(child, timeout, stop_deadline):
    if stop_deadline is not None:
        timeout = min(timeout, max(0, stop_deadline - time.monotonic()))
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            detail = f"PID {child.pid} is still terminating after SIGKILL"
            if stop_deadline is None:
                raise RuntimeError(detail) from error
            # Keep the original stop reason and finish stopping the
            # other process even if the kernel has not finished teardown.
            print(f"[launch] {detail}", file=sys.stderr, flush=True)


@contextmanager
def native_direct_memory():
    import _posixshmem
    import secrets

    name = "/armgt-d-" + secrets.token_hex(8)
    fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
    try:
        # The guest sizes the object to its declared PS4 direct-memory pool.
        # Both processes share the descriptor even after the name is gone.
        _posixshmem.shm_unlink(name)
        yield fd
    finally:
        os.close(fd)


def bundled_runner(tool: str) -> Path:
    support = Path.home() / "Library/Application Support"
    build_file = support / "Steam/compatibilitytools.d" / tool / "build"
    build = build_file.read_text().strip()
    runner = support / "NotProton/runners" / f"crossover-{build}" / "CrossOver/bin"
    if not (runner / "wine").is_file():
        raise FileNotFoundError(f"NotProton runner not found at {runner}")
    return runner


def active_gt7_processes(daemon_name: str, ignored=()) -> list[str]:
    listing = subprocess.check_output(["/bin/ps", "-ww", "-axo", "pid=,comm="], text=True)
    names = {daemon_name.casefold(), "armgt-daemon", GAME.casefold()}
    active = []
    for row in listing.splitlines():
        fields = row.strip().split(maxsplit=1)
        if len(fields) != 2:
            continue
        pid, command = fields
        if PureWindowsPath(command).name.casefold() in names and int(pid) not in ignored:
            active.append(f"{pid} {command}")
    return active


def preflight(args: argparse.Namespace, runtime: Path, daemon_bin: Path) -> None:
    if args.backend != "metal" or not args.metal_hud:
        raise ValueError("--preflight requires --backend metal and --metal-hud")
    if not 0 < args.capture_every < args.duration:
        raise ValueError("--preflight requires a positive --capture-every below --duration")
    if not all(0 < dimension <= 0xFFFFFFFF for dimension in (args.width, args.height)):
        raise ValueError("window dimensions must be positive 32-bit integers")

    stage = runtime / "stage"
    bottle = runtime / "bottle" / BOTTLE
    for directory in (stage, stage / "app0", bottle / "drive_c"):
        if not directory.is_dir() or not os.access(directory, os.R_OK | os.X_OK):
            raise ValueError(f"runtime directory is unavailable: {directory}")
    if (bottle / "dosdevices/z:").resolve() != Path("/"):
        raise ValueError(f"NotProton bottle must map Z: to the macOS root: {bottle}")
    for directory in (runtime / "backing", runtime / "tmp", bottle):
        if not directory.is_dir() or not os.access(directory, os.W_OK | os.X_OK):
            raise ValueError(f"runtime directory is not writable: {directory}")
    user_dir = args.user_dir.resolve() if args.user_dir else runtime / "armgt-user"
    user_parent = user_dir if user_dir.exists() else next(
        parent for parent in user_dir.parents if parent.exists()
    )
    if not user_parent.is_dir() or not os.access(user_parent, os.W_OK | os.X_OK):
        raise ValueError(f"renderer settings directory is not writable: {user_parent}")

    game = stage / GAME
    proxy = stage / "libs/libSceVideoOut.prx"
    kernel = stage / "libs/libkernel.prx"
    for path in (game, proxy, kernel, stage / "app0/sce_sys/param.sfo",
                 bottle / "cxbottle.conf", bottle / "system.reg"):
        if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size == 0:
            raise ValueError(f"runtime file is missing, unreadable or empty: {path}")
    for path in (game, proxy, kernel):
        description = subprocess.check_output(["/usr/bin/file", "-Lb", str(path)], text=True)
        if "PE32+" not in description or "x86-64" not in description:
            raise ValueError(f"runtime file must be a Windows x86-64 executable: {path}")
    if b"ARMGT_SHM_PATH\0" not in proxy.read_bytes():
        raise ValueError(f"staged VideoOut library has no armGT transport marker: {proxy}")

    subprocess.run(["/usr/bin/lipo", "-verify_arch", "arm64", str(daemon_bin)], check=True)
    runner = bundled_runner(DEFAULT_TOOL)
    for binary in (runner / "wine", runner / "wineserver"):
        if not binary.is_file() or not os.access(binary, os.X_OK):
            raise ValueError(f"bundled NotProton runner binary is not executable: {binary}")

    capture = Path(args.capture_prefix)
    outputs = [Path(args.shm), args.daemon_log, args.game_log]
    if args.native_present_trace:
        outputs.append(args.native_present_trace)
    outputs.append(capture)
    for path in outputs:
        if not path.is_absolute() or not path.parent.is_dir() or not os.access(path.parent, os.W_OK | os.X_OK):
            raise ValueError(f"output needs an absolute path with a writable parent directory: {path}")
        if path.exists() or path.is_symlink():
            raise ValueError(f"output path already exists: {path}")
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("output paths must be distinct")
    capture_pattern = re.compile(rf"{re.escape(capture.name)}_[0-9]+\.png")
    for path in (*capture.parent.iterdir(), *outputs[:-1]):
        if path.parent.resolve() == capture.parent.resolve() and capture_pattern.fullmatch(path.name):
            raise ValueError(f"capture would overwrite an existing or planned output: {path}")

    print(f"[preflight] No active GT7 session. Native arm64 daemon: {daemon_bin}")
    print(f"[preflight] GT7 Windows x86-64 image: {game}")
    print(f"[preflight] Windows x86-64 armGT proxy and kernel: {proxy}, {kernel}")
    print(f"[preflight] Isolated bottle: {bottle}")
    print(f"[preflight] Bundled NotProton runner: {runner}")
    print(f"[preflight] Metal HUD enabled at {args.width}x{args.height}. "
          f"Startup timeout {args.startup_timeout}s, game duration {args.duration}s, "
          f"framebuffer captures every {args.capture_every}s.")
    print(f"[preflight] Fresh shared memory: {args.shm}")
    print(f"[preflight] Fresh daemon and game logs: {args.daemon_log}, {args.game_log}")
    print(f"[preflight] Fresh capture prefix: {capture}")
    if args.native_present_trace:
        print(f"[preflight] Fresh native presentation trace: {args.native_present_trace}")


def launch_translated(argv) -> int:
    parser = argparse.ArgumentParser(description="Launch the translated x86-64 GT7 guest with CrossOver")
    parser.add_argument(
        "--runtime",
        type=Path,
        default=Path("local/armgt-stage"),
        help="Isolated armGT runtime root containing stage/, bottle/, backing/, tmp/",
    )
    parser.add_argument(
        "--backend",
        choices=("moltenvk", "metal", "headless"),
        default="metal",
        help="Native arm64 daemon renderer backend (default: metal)",
    )
    parser.add_argument("--daemon-bin", type=Path, default=ARMGT_ROOT / "build/daemon/armgt-daemon",
                        help="Path to the native arm64 armgt-daemon binary")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--metal-hud", action="store_true",
                        help="Show Apple's Metal Performance HUD in the native renderer")
    parser.add_argument("--metal-native-graphics", action=argparse.BooleanOptionalAction, default=None,
                        help="Translate guest graphics shaders and render with Metal (enabled by default with metal)")
    parser.add_argument("--native-present-trace", type=Path,
                        help="Save native Metal raster scanout timestamps to a new file on shutdown")
    parser.add_argument("--moltenvk-icd", type=Path, help="MoltenVK driver manifest")
    parser.add_argument("--user-dir", type=Path, help="Native renderer settings and cache directory")
    parser.add_argument("--shm", default="/tmp/armgt_gt7.shm")
    parser.add_argument("--duration", type=int, default=0, help="Auto-stop after N seconds (0=manual)")
    parser.add_argument("--startup-timeout", type=int, default=90,
                        help="Seconds to wait for the native renderer and its pipeline cache")
    parser.add_argument("--capture-every", type=int, default=0, help="Save GPU framebuffer PNG every N seconds")
    parser.add_argument("--capture-prefix", default="/tmp/armgt_capture", help="Prefix for captured PNGs")
    parser.add_argument("--live-input", type=Path, help="New command file for bounded pad input")
    parser.add_argument("--proxy-verbose", action="store_true")
    parser.add_argument("--guest-lib-override", action="append", default=[], metavar="NAME=PATH",
                        help="Use PATH as stage/libs/NAME for this session only; the original is restored on exit")
    parser.add_argument("--guest-env", action="append", default=[], metavar="KEY=VALUE",
                        help="Extra environment variable for the guest process (repeatable)")
    parser.add_argument("--daemon-log", type=Path, default=Path("/tmp/armgt_daemon.log"))
    parser.add_argument("--game-log", type=Path, default=Path("/tmp/armgt_game.log"))
    parser.add_argument("--preflight", action="store_true",
                        help="Validate a bounded Metal session without launching it")
    args = parser.parse_args(argv)

    if args.metal_native_graphics is None:
        args.metal_native_graphics = args.backend == "metal"
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    if args.metal_native_graphics and args.backend != "metal":
        parser.error("--metal-native-graphics requires --backend metal")
    driver_manifest = ARMGT_ROOT / "build/daemon/MoltenVK_icd.json"
    if args.moltenvk_icd:
        if args.backend == "metal":
            parser.error("--moltenvk-icd is unavailable with --backend metal")
        try:
            driver_manifest = args.moltenvk_icd.resolve(strict=True)
            library_name = json.loads(driver_manifest.read_text(encoding="utf-8"))["ICD"]["library_path"]
            if not isinstance(library_name, str) or not library_name:
                raise ValueError("ICD library_path must be a nonempty string")
            driver_library = driver_manifest.parent / library_name
            if driver_library.is_file():
                result = subprocess.run(["lipo", "-verify_arch", "arm64", str(driver_library)],
                                        capture_output=True, check=False)
                if result.returncode != 0:
                    parser.error(f"MoltenVK ICD library needs an arm64 slice: {driver_library}")
            elif "/" in library_name:
                raise FileNotFoundError(driver_library)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error(f"Invalid MoltenVK ICD manifest: {error}")
    if args.live_input:
        args.live_input = args.live_input.resolve()
        if args.backend == "headless" or not args.live_input.parent.is_dir():
            parser.error("--live-input requires a windowed backend and an existing parent directory")
        if args.live_input.exists() or args.live_input.with_suffix(args.live_input.suffix + ".ack").exists():
            parser.error("--live-input requires a fresh command and acknowledgement path")
    if args.native_present_trace:
        if not args.metal_native_graphics:
            parser.error("--native-present-trace requires --metal-native-graphics")
        trace = args.native_present_trace.absolute()
        if trace.exists() or trace.is_symlink() or not trace.parent.is_dir():
            parser.error("--native-present-trace requires a new file in an existing directory")
        args.native_present_trace = trace = trace.resolve()
        session_paths = [Path(args.shm), args.daemon_log, args.game_log]
        if args.live_input:
            session_paths.extend((args.live_input, Path(f"{args.live_input}.ack")))
        capture = Path(args.capture_prefix).resolve()
        capture_pattern = re.compile(rf"{re.escape(capture.name)}_[0-9]+\.png")
        if (trace in (path.resolve() for path in session_paths) or
                (trace.parent == capture.parent and capture_pattern.fullmatch(trace.name))):
            parser.error("--native-present-trace must use a distinct path")

    try:
        runtime = args.runtime.resolve(strict=True)
        daemon_bin = args.daemon_bin.resolve(strict=True)
    except OSError as error:
        parser.error(str(error))
    if not daemon_bin.is_file() or not os.access(daemon_bin, os.X_OK):
        parser.error(f"armgt daemon is not executable: {daemon_bin}")
    LAUNCH_LOCK_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (LAUNCH_LOCK_DIR / "launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("another armGT launcher is running")
        existing = active_gt7_processes(daemon_bin.name)
        if existing:
            parser.error(f"previous GT7 session is still running: {', '.join(existing)}")
        if args.preflight:
            try:
                preflight(args, runtime, daemon_bin)
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                parser.error(str(error))
            return 0
        return run_session(args, runtime, daemon_bin, driver_manifest)


def run_session(args: argparse.Namespace, runtime: Path, daemon_bin: Path,
                driver_manifest: Path) -> int:
    stage = runtime / "stage"
    game = stage / GAME
    bottle_dir = runtime / "bottle"
    bottle = bottle_dir / BOTTLE
    backing_root = runtime / "backing"
    tmp_dir = runtime / "tmp"
    user_dir = args.user_dir.resolve() if args.user_dir else runtime / "armgt-user"
    backing_root.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    user_dir.mkdir(parents=True, exist_ok=True)
    staged_profile = stage / "user/custom_configs" / GAME_PROFILE
    native_profile = user_dir / "custom_configs" / GAME_PROFILE
    if staged_profile.is_file() and not native_profile.exists():
        native_profile.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(staged_profile, native_profile)

    runner = bundled_runner(DEFAULT_TOOL)
    shm_path = Path(args.shm)
    libs_dir = stage / "libs"
    # A crashed session can leave an override in place. Restore every saved original first.
    for saved in libs_dir.glob("*.armgt-original"):
        os.replace(saved, libs_dir / saved.name.removesuffix(".armgt-original"))
        print(f"[launch] Restored stale guest library override: {saved.name}", flush=True)
    lib_overrides = []
    for entry in args.guest_lib_override:
        name, _, source = entry.partition("=")
        source_path = Path(source).resolve(strict=True)
        target = libs_dir / name
        if not name or "/" in name or not target.is_file():
            raise SystemExit(f"--guest-lib-override: {name!r} is not an existing stage library")
        lib_overrides.append((target, source_path))
    shm_path.unlink(missing_ok=True)

    # 1. Start native arm64 armgt-daemon
    daemon_env = os.environ.copy()
    daemon_env["MTL_HUD_ENABLED"] = "1" if args.metal_hud else "0"
    if args.backend != "metal":
        fallback_libraries = daemon_env.get("DYLD_FALLBACK_LIBRARY_PATH")
        daemon_env["DYLD_FALLBACK_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, (str(VULKAN_SDK_LIB), fallback_libraries))
        )
        daemon_env["VK_DRIVER_FILES"] = str(driver_manifest)
        daemon_env["RYGT7_EXPERIMENTAL_MOLTENVK"] = "1"
        daemon_env["SDL_AUDIODRIVER"] = "dummy"
        daemon_env["MVK_CONFIG_USE_RESIDENCY_SETS"] = "0"
        daemon_env.setdefault("MVK_CONFIG_SYNCHRONOUS_QUEUE_SUBMITS", "0")
        daemon_env["MVK_DEFER_CACHED_MSL"] = "1"
        daemon_env["SHADGT_GS_COMPUTE"] = "1"
        daemon_env["SHADGT_GS_HOST_ASSEMBLY"] = "1"
        daemon_env["SHADGT_GS_HOIST"] = "1"
        daemon_env["SHADGT_HOIST_UPLOADS"] = "1"
        daemon_env["SHADGT_GS_ES_PADDING_GUARD"] = "1"
        daemon_env["SHADGT_GS_SINGLE_COMPACT"] = "1"
        daemon_env["SHADGT_DISABLE_PERF"] = "59,69,167"
        daemon_env["SHADGT_LEAN"] = "1"
        daemon_env.setdefault("SHADGT_PREWARM", "0")

    daemon_cmd = [
        str(daemon_bin),
        "--backend", args.backend,
        "--shm", str(shm_path),
        "--game-dir", str(stage / "app0"),
        "--user-dir", str(user_dir),
        "--width", str(args.width),
        "--height", str(args.height),
        "--capture-prefix", args.capture_prefix,
    ]
    if args.capture_every > 0:
        daemon_cmd.extend(["--capture-every", str(args.capture_every)])
    if args.metal_native_graphics:
        daemon_cmd.append("--metal-native-graphics")
    if args.native_present_trace:
        daemon_cmd.extend(["--native-present-trace", str(args.native_present_trace)])
    if args.live_input:
        daemon_cmd.extend(["--live-input", str(args.live_input)])

    daemon_log_f = args.daemon_log.open("wb")
    game_log_f = args.game_log.open("wb")
    backing = Path(tempfile.mkdtemp(prefix="armgt-", dir=backing_root))

    daemon_proc = None
    game_proc = None
    exit_code = 0
    for target, source_path in lib_overrides:
        os.replace(target, target.with_name(target.name + ".armgt-original"))
        shutil.copyfile(source_path, target)
        print(f"[launch] Guest library override: {target.name} <- {source_path}", flush=True)
    try:
        print(f"[launch] Starting native arm64 armgt-daemon ({args.backend}) -> {args.daemon_log}", flush=True)
        daemon_proc = subprocess.Popen(
            daemon_cmd, env=daemon_env, stdout=daemon_log_f, stderr=subprocess.STDOUT
        )

        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if daemon_proc.poll() is not None:
                raise RuntimeError(f"armgt-daemon exited early ({daemon_proc.returncode}); see {args.daemon_log}")
            if shm_path.exists() and shm_path.stat().st_size > 0:
                break
            time.sleep(0.1)
        else:
            raise TimeoutError(f"armgt-daemon did not create {shm_path} in time")

        time.sleep(0.5)

        # 2. Launch GT7 under NotProton's bundled CrossOver runner
        temp_win = str(PureWindowsPath("Z:" + str(tmp_dir)))
        settings = {
            "RYGT_GAME_PROFILE": "gt7",
            "WINEMSYNC": "1",
            "APS5_PRESERVE_AVX_CONTEXT": "1",
            "RYGT_DIRECT_MEMORY_BACKING_DIR": "Z:" + str(backing),
            "ARMGT_SHM_PATH": "Z:" + str(shm_path),
            "MTL_HUD_ENABLED": "0",
            "TMP": temp_win,
            "TEMP": temp_win,
        }
        if args.live_input and args.proxy_verbose:
            settings["APS5_TRACE_PAD_CONSUMPTION"] = "1"
        if args.proxy_verbose:
            settings["ARMGT_PROXY_VERBOSE"] = "1"
        for entry in args.guest_env:
            key, _, value = entry.partition("=")
            settings[key] = value

        wine_cmd = [
            str(runner / "wine"),
            "--scope", "private",
            "--no-update",
            "--no-gui",
            "--env", shlex.join([f"{k}={v}" for k, v in settings.items()]),
            "--bottle", BOTTLE,
            "--workdir", str(stage),
            str(PureWindowsPath("Z:" + str(game))),
        ]
        wine_env = {
            "HOME": str(Path.home()),
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
            "CX_BOTTLE_PATH": str(bottle_dir),
            "TMPDIR": str(tmp_dir),
        }

        print(f"[launch] Starting GT7 via NotProton ({runner / 'wine'}) -> {args.game_log}", flush=True)
        print(f"[launch] Backing dir: {backing}", flush=True)
        game_proc = subprocess.Popen(
            wine_cmd, cwd=stage, env=wine_env, stdout=game_log_f, stderr=subprocess.STDOUT
        )

        start = time.monotonic()
        while True:
            g_rc = game_proc.poll()
            d_rc = daemon_proc.poll()
            if g_rc is not None:
                print(f"[launch] GT7 process exited with code {g_rc}", flush=True)
                exit_code = g_rc if g_rc >= 0 else 128 - g_rc
                break
            if d_rc is not None:
                print(f"[launch] armgt-daemon exited with code {d_rc}", flush=True)
                exit_code = d_rc if d_rc > 0 else 128 - d_rc if d_rc < 0 else 1
                break
            if args.duration > 0 and (time.monotonic() - start) >= args.duration:
                print(f"[launch] Reached --duration {args.duration}s; stopping cleanly", flush=True)
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        exit_code = 130
    finally:
        if game_proc and game_proc.poll() is None:
            game_proc.terminate()
            try:
                game_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                game_proc.kill()
                try:
                    game_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"[launch] GT7 process {game_proc.pid} is still terminating after SIGKILL",
                          file=sys.stderr, flush=True)
                    exit_code = exit_code or 1
        # Cleanly terminate any Wine processes belonging to this isolated bottle
        wineserver = runner / "wineserver"
        wine_cleanup_failed = False
        if game_proc and wineserver.is_file():
            try:
                subprocess.run(
                    [str(wineserver), "-k"],
                    env={"WINEPREFIX": str(bottle), "PATH": "/usr/bin:/bin"},
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                    timeout=5,
                )
            except (OSError, subprocess.TimeoutExpired) as error:
                print(f"[launch] Wine cleanup failed: {error}", file=sys.stderr, flush=True)
                exit_code = exit_code or 1
                wine_cleanup_failed = True
        if daemon_proc and daemon_proc.poll() is None:
            daemon_proc.send_signal(signal.SIGTERM)
            try:
                daemon_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                daemon_proc.kill()
                try:
                    daemon_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    print(f"[launch] armgt-daemon {daemon_proc.pid} is still terminating after SIGKILL",
                          file=sys.stderr, flush=True)
                    exit_code = exit_code or 1
        if daemon_proc and daemon_proc.returncode and exit_code == 0:
            code = daemon_proc.returncode
            exit_code = code if code > 0 else 128 - code
        daemon_log_f.close()
        game_log_f.close()
        for target, _ in lib_overrides:
            saved = target.with_name(target.name + ".armgt-original")
            if saved.exists():
                os.replace(saved, target)
                print(f"[launch] Restored guest library {target.name}", flush=True)
        remaining = active_gt7_processes(daemon_bin.name)
        if remaining:
            print(f"[launch] Kept backing files at {backing}. Still running: {', '.join(remaining)}",
                  file=sys.stderr, flush=True)
            exit_code = exit_code or 1
        elif wine_cleanup_failed:
            print(f"[launch] Kept backing files at {backing} after Wine cleanup failed",
                  file=sys.stderr, flush=True)
        else:
            for p in backing.glob("*"):
                try:
                    p.unlink()
                except OSError:
                    pass
            try:
                backing.rmdir()
            except OSError:
                pass
    return exit_code


def race_profile_key(profile: str, game: Path, renderer: Path, width: int, height: int) -> str:
    """Keep local pipeline metadata specific to this grid, stage and renderer build."""
    digest = hashlib.sha256(json.dumps(
        ["armgt-raster-v1", profile, width, height, os.uname().release],
        separators=(",", ":")).encode())
    for binary in (game, renderer):
        executable = hashlib.sha256()
        with binary.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                executable.update(block)
        digest.update(executable.digest())
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch a statically recompiled arm64 GT7 stage", allow_abbrev=False)
    parser.add_argument("--guest-cpu", choices=("native",), default="native")
    parser.add_argument("--join-functions", choices=("on", "off"),
                        help="Join the stage's busiest game functions before launch, or restore the original code")
    parser.add_argument("--server", type=Path, metavar="FOLDER",
                        help="Run a LAN Battle server without a window, picture or sound. The folder "
                             "holds its controls. A normal session can run next to it")
    parser.add_argument("--server-room", metavar="NAME", help="Open a room with this name, without anyone at the controls")
    parser.add_argument("--shared-memory-limit-mib", type=int, default=SHARED_LIMIT_MIB, metavar="MIB",
                        help="Stop the game if it and a server next to it use more than this together (0 = no limit)")
    parser.add_argument("--update-runtime", action="store_true", help="Apply the bundled runtime to a compatible stage before launch")
    parser.add_argument("--stage", type=Path, default=ARMGT_ROOT / "local/native-cpu-tools/aot-stage")
    parser.add_argument("--preflight", action="store_true",
                        help="Validate the staged executable and requested resource limits without starting GT7")
    parser.add_argument("--duration", type=float, default=30,
                        help="Maximum startup duration in seconds (0 = run until closed)")
    parser.add_argument("--app0", type=Path,
                        help="Game directory mounted at /app0 (default: recorded in the stage)")
    parser.add_argument("--fonts-dir", type=Path,
                        help="Directory containing PS4/system fonts (sets ARMGT_FONTS_DIR)")
    parser.add_argument("--sys-modules-dir", type=Path,
                        help="Directory containing PS4 system modules (sets ARMGT_SYS_MODULES_DIR)")
    parser.add_argument("--guest-data", type=Path, default=ARMGT_ROOT / "local/native-cpu-tools/guest-data",
                        help="Writable directory for /download0, /savedata0, /temp0, and /data")
    renderer = parser.add_mutually_exclusive_group()
    renderer.add_argument("--daemon-bin", type=Path,
                          help="Start native arm64 Metal daemon alongside armgt-game")
    renderer.add_argument("--daemon-app", type=Path,
                          help="Launch the armgt-daemon-app bundle via macOS Launch Services for Game Mode")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--user-dir", type=Path, default=ARMGT_ROOT / "local/metal-cache-v1",
                       help="Native renderer settings and shader cache directory")
    cache.add_argument("--no-shader-cache", dest="user_dir", action="store_const", const=None,
                       help="Skip armGT's on-disk shader caches and pipeline archives for this run")
    parser.add_argument("--stage-cache-mib", type=int,
                        help="Split 1–16384 MiB between GCN and MSL data files, skipping new warm lists, "
                             "indexes and general pipeline archives. Existing files are retained.")
    parser.add_argument("--race-prewarm", choices=("off", "record", "current", "replay", "auto"), default="off",
                        help="Opt in to recording a completed race, prioritizing current loading work, "
                             "replaying a frozen race profile, or both learning and replaying (auto)")
    parser.add_argument("--race-profile", help="Stable name identifying the track, layout, car grid and weather")
    parser.add_argument("--race-archive-mib", type=int, default=0,
                        help="Extra 1–64 MiB for one completed race's native Metal archive (default off)")
    parser.add_argument("--race-library-trace", action="store_true",
                        help="Log up to 8192 library digests and load times for offline precompilation")
    parser.add_argument("--race-phase-file", type=Path,
                        help="Fresh driver signal file for loading, countdown, racing and complete")
    parser.add_argument("--shm", type=Path, help="Shared-memory path for armgt-daemon IPC")
    parser.add_argument("--daemon-log", type=Path, help="Log path for armgt-daemon output")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--base-width", type=int, default=0,
                        help="MetalFX base/internal render width (0 = game native scanout)")
    parser.add_argument("--base-height", type=int, default=0,
                        help="MetalFX base/internal render height (0 = game native scanout)")
    parser.add_argument("--metalfx", choices=("off", "spatial", "temporal"), default="off",
                        help="MetalFX upscaling mode (off, spatial, temporal)")
    parser.add_argument("--metalfx-frame-interp", action="store_true",
                        help="Enable MetalFX Frame Interpolation (MTLFXFrameInterpolator)")
    parser.add_argument("--fullscreen", action="store_true",
                        help="Launch in aspect-ratio-preserving macOS fullscreen mode")
    parser.add_argument("--app-icon", type=Path,
                        help="Optional custom PNG/ICNS icon for armgt-daemon")
    parser.add_argument("--metal-hud", action="store_true")
    parser.add_argument("--capture-every", type=int, default=0)
    parser.add_argument("--capture-prefix", default="/tmp/armgt_native_capture")
    parser.add_argument("--native-present-trace", type=Path)
    parser.add_argument("--async-shaders", action=argparse.BooleanOptionalAction, default=None,
                        help="Compile eligible 3D draws in the background (default). Objects may "
                             "appear late. Use --no-async-shaders for strict rendering.")
    parser.add_argument("--live-input", type=Path)
    parser.add_argument("--live-input-only", action="store_true",
                        help="Use the command file as the sole controller for an automated run")
    parser.add_argument("--startup-timeout", type=int, default=60,
                        help="Seconds to wait for the native renderer to initialize")
    parser.add_argument("--memory-limit-mib", type=int,
                        help="Stop on macOS memory pressure or this combined footprint in MiB. "
                             f"At {LOW_MEMORY_THRESHOLD_MIB} MiB or less, default to smaller renderer caches "
                             "and two to four compiler workers")
    parser.add_argument("--memory-limit-only", action="store_true",
                        help="Stop on the combined memory limit, logging system pressure and swap "
                             "without using them as separate limits. Disk checks remain active.")
    parser.add_argument("--loading-marker", type=Path,
                        help="Allow up to five seconds of warning-level memory pressure while the "
                             "driver creates this file during loading. Remove it before driving.")
    parser.add_argument("--max-swap-growth-mib", type=int,
                        help="Also stop on this much system swap growth during a memory-limited run")
    parser.add_argument("--min-free-space-mib", type=int,
                        help="Stop at or below this much free space on the macOS startup disk")
    args = parser.parse_args()
    if args.memory_limit_mib is not None and args.memory_limit_mib <= 0:
        parser.error("--memory-limit-mib must be positive")
    if args.memory_limit_only and (not args.memory_limit_mib or args.loading_marker is not None
                                   or args.max_swap_growth_mib is not None):
        parser.error("--memory-limit-only requires --memory-limit-mib without --loading-marker "
                     "or --max-swap-growth-mib")
    if args.loading_marker is not None and (not args.memory_limit_mib or args.loading_marker.exists()):
        parser.error("--loading-marker requires --memory-limit-mib and a path that does not yet exist")
    if args.stage_cache_mib is not None:
        if not 1 <= args.stage_cache_mib <= 16384:
            parser.error("--stage-cache-mib must be between 1 and 16384")
        if not args.user_dir or not (args.daemon_bin or args.daemon_app):
            parser.error("--stage-cache-mib requires a native renderer with shader caching enabled")
    if args.max_swap_growth_mib is not None and (not args.memory_limit_mib or args.max_swap_growth_mib <= 0):
        parser.error("--max-swap-growth-mib must be positive and requires --memory-limit-mib")
    if args.min_free_space_mib is not None and args.min_free_space_mib <= 0:
        parser.error("--min-free-space-mib must be positive")
    if args.live_input_only and (not args.live_input or not (args.daemon_bin or args.daemon_app)):
        parser.error("--live-input-only requires --live-input and a native renderer")
    if args.server:
        if not (args.daemon_bin or args.daemon_app) or not os.environ.get("ARMGT_LAN"):
            parser.error("--server requires a native renderer and a private relay in ARMGT_LAN")
        if args.live_input:
            parser.error("--server has its own --live-input")
        args.live_input, args.live_input_only = args.server / "pad", True  # Never read the player's controller.
        try:
            if args.server_room:
                armgt_server.room_name(args.server_room)
        except ValueError as error:
            parser.error(str(error))
        if args.fullscreen:
            parser.error("--server has no window for --fullscreen")
    elif args.server_room:
        parser.error("--server-room requires --server")
    if args.shared_memory_limit_mib < 0:
        parser.error("--shared-memory-limit-mib must not be negative")
    if args.startup_timeout <= 0:
        parser.error("--startup-timeout must be positive")
    if args.duration < 0 or args.duration == float("inf"):
        parser.error("--duration must be finite and >= 0 (0 = unlimited)")
    binary = args.stage.resolve() / "armgt-game"
    if not binary.is_file() or not os.access(binary, os.X_OK):
        parser.error(f"missing native executable {binary}. Build a stage with cpu-arm64/stage_aot.py")
    architectures = subprocess.check_output(["/usr/bin/lipo", "-archs", binary], text=True).split()
    if architectures != ["arm64"]:
        parser.error(f"{binary} must be a thin arm64 Mach-O executable")
    if args.daemon_app:
        app = args.daemon_app.resolve()
        if sys.platform != "darwin" or app.suffix != ".app" or not (app / "Contents/Info.plist").is_file():
            parser.error(f"expected a macOS armgt-daemon-app bundle: {app}")
        args.daemon_bin = app / "Contents/MacOS/armgt-daemon"
        if args.server:
            args.daemon_app = None  # Launch Services would add a Dock icon and take the focus.
    daemon_bin = args.daemon_bin.resolve() if args.daemon_bin else None
    if daemon_bin and (not daemon_bin.is_file() or not os.access(daemon_bin, os.X_OK)):
        parser.error(f"armgt daemon is not executable: {daemon_bin}")
    if not 0 <= args.race_archive_mib <= 64:
        parser.error("--race-archive-mib must be 0–64")
    if args.race_archive_mib and args.race_prewarm not in ("record", "replay", "auto"):
        parser.error("--race-archive-mib requires --race-prewarm record, replay or auto")
    if args.race_library_trace and args.race_prewarm == "off":
        parser.error("--race-library-trace requires --race-prewarm")
    if args.race_prewarm != "off":
        if not (daemon_bin and args.user_dir) or args.async_shaders is False:
            parser.error("--race-prewarm requires a native renderer with shader caching and async shaders")
        if not (args.race_profile or "").strip() or not args.race_phase_file:
            parser.error("--race-prewarm requires --race-profile and --race-phase-file")
        if args.race_phase_file.exists() or args.race_phase_file.is_symlink():
            parser.error("--race-phase-file must be a fresh path for this run")
    elif args.race_profile or args.race_phase_file:
        parser.error("--race-profile and --race-phase-file require --race-prewarm")
    LAUNCH_LOCK_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (LAUNCH_LOCK_DIR / "launch.lock").open("a") as lock, ExitStack() as cleanup:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("start the server before the game" if args.server else "another armGT launcher is running")
        # This lock also protects the stage. A server only needs it while it starts.
        server = None
        if args.server:
            try:
                server = cleanup.enter_context(armgt_server.Server(args.server, LAUNCH_LOCK_DIR))
            except RuntimeError as error:
                parser.error(str(error))
        server_pids = [] if server else armgt_server.processes(LAUNCH_LOCK_DIR)
        if active_gt7_processes(binary.name, server_pids):
            parser.error("previous GT7 session is still running")
        guard = None
        if args.memory_limit_mib:
            guard = MemoryGuard(args.memory_limit_mib, args.max_swap_growth_mib,
                                loading_marker=args.loading_marker, footprint_only=args.memory_limit_only)
        elif server_pids and args.shared_memory_limit_mib:
            guard = MemoryGuard(None, footprint_only=True)
        if guard and not server:
            guard.server = lambda: armgt_server.processes(LAUNCH_LOCK_DIR)
            guard.shared_limit = args.shared_memory_limit_mib * MIB or float("inf")
        if args.preflight:
            try:
                check_native_limits(guard, args.min_free_space_mib)
            except (MemoryLimit, DiskSpaceLimit) as stop:
                print(f"Native preflight blocked by {stop}", file=sys.stderr)
                return 75
            print(f"Staged arm64 executable: {binary}")
            return 0
        app0 = args.app0
        recorded = args.stage.resolve() / "runtime/app0.txt"
        if app0 is None and recorded.is_file():
            app0 = Path(recorded.read_text().strip())
        if app0 is None or not (app0 / "sce_sys").is_dir():
            parser.error("pass --app0 with the game directory (it contains sce_sys)")
        app0 = app0.resolve()
        game_dir = app0.stat()
        daemon_proc = None
        daemon_log_f = None
        app_owns_game = args.daemon_app is not None and args.fullscreen
        stop_deadline = None
        try:
            check_native_limits(guard, args.min_free_space_mib)
            if server_pids and (args.update_runtime or args.join_functions):
                print("A server is using these game files; updates wait until it stops", flush=True)
                args.update_runtime = args.join_functions = None
            if args.update_runtime:
                from armgt_runtime_update import update_on_play
                update_on_play(binary.parent)
            if args.join_functions:
                from armgt_runtime_update import join_functions
                note = Path(os.environ["ARMGT_PROGRESS_FILE"]) if os.environ.get("ARMGT_PROGRESS_FILE") else None
                try:
                    join_functions(binary.parent, app0 / "elf", args.join_functions == "on",
                                   (lambda done: note.write_text(str(done))) if note else None)
                finally:
                    if note:
                        note.unlink(missing_ok=True)
            if args.update_runtime:
                from armgt_runtime_update import prepare_switches
                prepare_switches(binary, app0 / "elf/eboot.bin")
            two_players = os.environ.get("ARMGT_LOCAL_PADS") in ("independent", "mirror")
            debug_off = os.environ.get("ARMGT_DEBUG_SETTINGS") == "0"
            if two_players or debug_off:
                # An optional runtime refresh can be skipped on an older stage.
                runtime = (binary.parent / "runtime/libarmgt_runtime.dylib").read_bytes()
                if debug_off and b"ARMGT_DEBUG_SETTINGS" not in runtime:
                    raise RuntimeError("Disabling Debug Settings requires a newer runtime. Enable Update runtime on Play and check session.log.")
                # The first toggle only hid the menu. Don't let an older runtime
                # fill a fresh garage before the user can update it.
                if (debug_off and b"[armgt-starter-fleet]" not in runtime
                        and not (args.guest_data / "download0/gt7save.bin").is_file()):
                    raise RuntimeError("Starting without free cars requires a newer runtime. Enable Update runtime on Play and check session.log.")
                if two_players and b"ARMGT_LOCAL_PADS" not in runtime:
                    raise RuntimeError("Two players require a newer runtime. Check the runtime update in session.log.")
            args.guest_data.mkdir(mode=0o700, parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="armgt-native-") as work, ExitStack() as session:
                env = {**os.environ, "TMPDIR": work, "ARMGT_APP0": str(app0.resolve()),
                       "ARMGT_GUEST_DATA": str(args.guest_data.resolve())}
                # Supply the optional summary in the private session directory.
                # The actual stock and car descriptions come from the game.
                env.pop("ARMGT_LOCAL_SHOP_FILE", None)
                if os.environ.get("ARMGT_LOCAL_SHOP", "1") == "1":
                    summary = Path(work) / "armgt-local-shop.json"
                    empty = {"cars": []}
                    summary.write_text(json.dumps({
                        "used_car_dealer": {"online_car_shop": empty},
                        "legend_car_dealer": {"online_car_shop": empty},
                        "brand_central_dealer": {"online_car_shop": empty, "date": time.strftime("%Y%m%d", time.gmtime())},
                        "trade_in": {"trade_in": empty},
                    }), encoding="utf-8")
                    env["ARMGT_LOCAL_SHOP_FILE"] = str(summary)
                env.setdefault("ARMGT_STUB_UNKNOWN", "1")
                if args.fonts_dir:
                    env["ARMGT_FONTS_DIR"] = str(args.fonts_dir.resolve())
                if args.sys_modules_dir:
                    env["ARMGT_SYS_MODULES_DIR"] = str(args.sys_modules_dir.resolve())
                inherited = ()
                if daemon_bin:
                    direct_fd = session.enter_context(native_direct_memory())
                    inherited = (direct_fd,)
                    env["ARMGT_NATIVE_DIRECT_FD"] = str(direct_fd)
                    shm_path = args.shm.resolve() if args.shm else Path(work) / "armgt.shm"
                    shm_path.unlink(missing_ok=True)
                    daemon_env = os.environ.copy()
                    # Launch Services forwards environment overrides on the open
                    # command line. Keep the private room code out of argv.
                    daemon_env.pop("ARMGT_LAN", None)
                    for target in (env, daemon_env):
                        target.pop("ARMGT_LAN_FILE", None)
                    if invite := env.pop("ARMGT_LAN", None):
                        spec = Path(work) / "lan"
                        with spec.open("x", encoding="ascii") as output:
                            os.fchmod(output.fileno(), 0o600)
                            output.write(invite)
                        env["ARMGT_LAN_FILE"] = str(spec)
                    keyboard = Path(work) / "keyboard"
                    with keyboard.open("xb") as channel:
                        os.fchmod(channel.fileno(), 0o600)
                        channel.truncate(4096)
                    env["ARMGT_TEXT_INPUT"] = daemon_env["ARMGT_TEXT_INPUT"] = str(keyboard)
                    daemon_env.pop("ARMGT_LAUNCH_SOCKET", None)
                    daemon_env.pop("ARMGT_LOCAL_SHOP_FILE", None)
                    for var in ("ARMGT_RACE_PREWARM", "ARMGT_RACE_KEY", "ARMGT_RACE_PHASE_FILE",
                                "ARMGT_RACE_ARCHIVE_MIB", "ARMGT_RACE_LIBRARY_TRACE"):
                        daemon_env.pop(var, None)
                    if args.race_prewarm != "off":
                        daemon_env["ARMGT_RACE_PREWARM"] = args.race_prewarm
                        if args.race_archive_mib:
                            daemon_env["ARMGT_RACE_ARCHIVE_MIB"] = str(args.race_archive_mib)
                        if args.race_library_trace:
                            daemon_env["ARMGT_RACE_LIBRARY_TRACE"] = "1"
                        daemon_env["ARMGT_RACE_PHASE_FILE"] = str(args.race_phase_file.resolve())
                        daemon_env["ARMGT_RACE_KEY"] = race_profile_key(
                            args.race_profile, binary, daemon_bin, args.width, args.height)
                    if args.stage_cache_mib is not None:
                        daemon_env["ARMGT_STAGE_CACHE_MIB"] = str(args.stage_cache_mib)
                    # The native race launcher favors forward progress. Leave the
                    # standalone daemon strict for captures and correctness tests.
                    if args.async_shaders is None:
                        daemon_env.setdefault("ARMGT_METAL_ASYNC_SHADERS", "1")
                    else:
                        daemon_env["ARMGT_METAL_ASYNC_SHADERS"] = "1" if args.async_shaders else "0"
                    tight_budget = args.memory_limit_mib is not None and args.memory_limit_mib < 8500
                    workers = "2" if tight_budget else "4"
                    if daemon_env["ARMGT_METAL_ASYNC_SHADERS"] == "1":
                        daemon_env.setdefault("ARMGT_METAL_ASYNC_SHADER_THREADS", workers)
                    if args.memory_limit_mib is not None and args.memory_limit_mib <= LOW_MEMORY_THRESHOLD_MIB:
                        if (daemon_env["ARMGT_METAL_ASYNC_SHADERS"] == "1"
                                and "ARMGT_ASYNC_COMPILE_QOS" not in daemon_env):
                            # Keep descriptor reads responsive. Two existing workers can
                            # promote live misses without raising the entire compile pool.
                            daemon_env["ARMGT_ASYNC_COMPILE_QOS"] = "background"
                            daemon_env.setdefault("ARMGT_ASYNC_READER_QOS", "default")
                            daemon_env.setdefault("ARMGT_ASYNC_VISIBLE_PRIORITY", "1")
                        # Leave space for the guest and for out-of-process Metal compilation.
                        # Explicit cache or worker settings still take precedence over defaults.
                        daemon_env.setdefault("ARMGT_LOW_MEMORY", "1")
                        daemon_env.setdefault("ARMGT_MAX_ARCHIVE_MB", "0")
                        daemon_env.setdefault("ARMGT_MSL_WARM_THREADS", "0")
                        # Synchronous misses block the draw. Four workers reduced
                        # the cold compile time on M3 Pro with modest extra memory.
                        # Keep tighter budgets at two and leave preloading disabled.
                        daemon_env.setdefault("ARMGT_METAL_COMPILE_THREADS", workers)
                        # The wet 1080p track uses about 855 MiB of sampled images.
                        # A smaller cache can cause repeated uploads on every frame.
                        texture_limit = "384" if tight_budget else "896"
                        daemon_env.setdefault("ARMGT_TEX_CACHE_MB", texture_limit)
                    daemon_env["ARMGT_NATIVE_DIRECT_FD"] = str(direct_fd)
                    daemon_env["MTL_HUD_ENABLED"] = "1" if args.metal_hud else "0"
                    if server:
                        server.environment(env, daemon_env)
                    daemon_cmd = [
                        str(daemon_bin),
                        "--backend", "metal",
                        "--metal-native-graphics",
                        "--shm", str(shm_path),
                        "--game-dir", str(app0.resolve()),
                        "--width", str(args.width),
                        "--height", str(args.height),
                        "--metalfx", args.metalfx,
                        "--capture-prefix", str(Path(args.capture_prefix).resolve()),
                    ]
                    if args.user_dir is not None:
                        args.user_dir.mkdir(parents=True, exist_ok=True)
                        daemon_cmd.extend(["--user-dir", str(args.user_dir.resolve())])
                    if args.base_width > 0 and args.base_height > 0:
                        daemon_cmd.extend(["--base-width", str(args.base_width),
                                           "--base-height", str(args.base_height)])
                    if args.metalfx_frame_interp:
                        daemon_cmd.append("--metalfx-frame-interp")
                    if args.fullscreen:
                        daemon_cmd.append("--fullscreen")
                    if args.app_icon:
                        daemon_cmd.extend(["--app-icon", str(args.app_icon.resolve())])
                    if args.capture_every > 0:
                        daemon_cmd.extend(["--capture-every", str(args.capture_every)])
                    if args.native_present_trace:
                        daemon_cmd.extend(["--native-present-trace", str(args.native_present_trace.resolve())])
                    if args.live_input:
                        daemon_cmd.extend(["--live-input", str(args.live_input.resolve())])
                    if args.live_input_only:
                        daemon_cmd.append("--live-input-only")
                    daemon_log_path = args.daemon_log if args.daemon_log else Path(work) / "daemon.log"
                    daemon_log_f = daemon_log_path.open("wb")
                    deadline = time.monotonic() + args.startup_timeout
                    if args.daemon_app:
                        from armgt_renderer_app import RendererApp
                        guest = None
                        if app_owns_game:
                            guest = (binary, {**env, "ARMGT_SHM_PATH": str(shm_path)}, sys.stdout)
                        daemon_proc = RendererApp(daemon_cmd, daemon_env, daemon_log_f, direct_fd,
                                                  args.startup_timeout, guest=guest)
                    else:
                        daemon_proc = subprocess.Popen(
                            daemon_cmd, env=daemon_env, pass_fds=inherited,
                            stdout=daemon_log_f, stderr=subprocess.STDOUT
                        )
                    if server:
                        server.record([daemon_proc.pid])
                    while time.monotonic() < deadline:
                        if daemon_proc.poll() is not None:
                            raise RuntimeError(f"armgt-daemon exited early ({daemon_proc.returncode}); see {daemon_log_path}")
                        check_native_limits(guard, args.min_free_space_mib, daemon_proc.pid)
                        if shm_path.exists() and shm_path.stat().st_size > 0:
                            break
                        time.sleep(0.05)
                    else:
                        raise TimeoutError(f"armgt-daemon did not create {shm_path} in time")
                    for _ in range(4):
                        time.sleep(0.05)
                        check_native_limits(guard, args.min_free_space_mib, daemon_proc.pid)
                    env["ARMGT_SHM_PATH"] = str(shm_path)
                    # A removable volume can disappear during shader cache warmup.
                    if not same_game_directory(app0, game_dir):
                        parser.error(f"game directory changed or became unavailable during renderer startup: {app0}")
                    check_native_limits(guard, args.min_free_space_mib, daemon_proc.pid)
                if app_owns_game:
                    game_proc = daemon_proc.start_guest(min(args.startup_timeout, 10))
                else:
                    game_proc = subprocess.Popen(
                        ["/usr/bin/arch", "-arm64", str(binary)],
                        env=env, pass_fds=inherited
                    )
                if server:
                    server.record([daemon_proc.pid, game_proc.pid])
                    if args.server_room:
                        server.opener = armgt_server.RoomOpener(server, args.server_room, daemon_log_path,
                                                                server.folder / "pad", keyboard)
                        server.opener.start()
                start_t = time.monotonic()
                poll_interval = 0.05 if guard or args.min_free_space_mib else 0.1
                if args.memory_limit_only:
                    poll_interval = 0.02
                try:
                    while True:
                        g_rc = game_proc.poll()
                        renderer_rc = daemon_proc.poll() if daemon_proc is not None else None
                        if g_rc is not None or renderer_rc is not None:
                            return native_exit_code(g_rc, renderer_rc, app0, game_dir)
                        check_native_limits(guard, args.min_free_space_mib,
                                            daemon_proc.pid if daemon_proc else None, game_proc.pid)
                        if server:
                            server.poll()
                            if lock and time.monotonic() - start_t >= 10:
                                # The game has loaded its files. Let the player start theirs.
                                fcntl.flock(lock, fcntl.LOCK_UN)
                                lock = None
                        if args.duration > 0 and (time.monotonic() - start_t) >= args.duration:
                            print(f"Stopped native startup after {args.duration:g} seconds", file=sys.stderr)
                            return 124
                        time.sleep(poll_interval)
                except KeyboardInterrupt:
                    return 130
                except (MemoryLimit, DiskSpaceLimit):
                    # Do not let a renderer keep allocating while waiting for
                    # a busy guest. Both share one short shutdown deadline.
                    stop_deadline = time.monotonic() + 0.25
                    if daemon_proc and daemon_proc.poll() is None:
                        daemon_proc.send_signal(signal.SIGTERM)
                    raise
                finally:
                    if game_proc.returncode is None:
                        game_proc.terminate()
                        wait_for_native_exit(game_proc, 5, stop_deadline)
        except (MemoryLimit, DiskSpaceLimit) as stop:
            if stop_deadline is None:
                stop_deadline = time.monotonic() + 0.25
                if daemon_proc and daemon_proc.poll() is None:
                    daemon_proc.send_signal(signal.SIGTERM)
            print(f"Stopped native run due to {stop}", file=sys.stderr, flush=True)
            return 75
        except subprocess.TimeoutExpired:
            print(f"Stopped native startup after {args.duration:g} seconds", file=sys.stderr)
            return 124
        finally:
            if daemon_proc and app_owns_game:
                daemon_proc.close_channel()
            if daemon_proc and daemon_proc.poll() is None:
                if stop_deadline is None:
                    daemon_proc.send_signal(signal.SIGTERM)
                wait_for_native_exit(daemon_proc, 15, stop_deadline)
            if daemon_log_f:
                daemon_log_f.close()


if __name__ == "__main__":
    raise SystemExit(main())
