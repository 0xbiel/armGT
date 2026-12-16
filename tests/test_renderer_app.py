"""Smoke-test the optional armgt-daemon-app in a logged-in macOS session."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from armgt_renderer_app import RendererApp, _is_renderer
from launch_gt7_armgt import native_direct_memory


def check_guest(executable, root):
    # Tiny native stand-in. Verify parentage, separated logs, the anonymous
    # memory object and both signal and normal exit reporting without GT7.
    binary = root / "armgt-game"
    subprocess.run(["/usr/bin/clang", "-arch", "arm64", "-x", "c", "-", "-o", binary],
                   input=r"""
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void) {
    if (getenv("ARMGT_LAUNCH_SOCKET") || getenv("ARMGT_LAUNCH_GAME")) return 101;
    const char* fd = getenv("ARMGT_NATIVE_DIRECT_FD");
    if (!fd || ftruncate(atoi(fd), 16384)) return 102;
    printf("%d %s\n", getppid(), getenv("TMPDIR"));
    fflush(stdout);
    if (getenv("ARMGT_TEST_WAIT")) for (;;) pause();
    return 23;
}
""", text=True, check=True)
    for mode in ("exit", "signal", "disconnect"):
        ipc = root / (mode + ".shm")
        with native_direct_memory() as direct, (root / (mode + ".log")).open("w+b") as log, \
                (root / (mode + ".out")).open("w+b") as out:
            env = {"TMPDIR": str(root)}
            if mode != "exit":
                env["ARMGT_TEST_WAIT"] = "1"
            proc = RendererApp([str(executable), "--backend", "headless", "--shm", str(ipc)],
                               {}, log, direct, 15, guest=(binary, env, out))
            try:
                deadline = time.monotonic() + 10
                while not ipc.exists() and proc.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.02)
                if not ipc.exists() or out.tell() or os.fstat(direct).st_size:
                    raise RuntimeError("Guest ran before the launcher's final checks")
                game = proc.start_guest(5)
                while not out.tell() and game.poll() is None and time.monotonic() < deadline:
                    time.sleep(0.01)
                if os.fstat(direct).st_size != 16384:
                    raise RuntimeError("Guest did not receive the shared memory descriptor")
                out.seek(0)
                if out.read().decode().strip() != f"{proc.pid} {root}":
                    raise RuntimeError("Wrong guest parent, temporary directory or output descriptor")
                if mode == "disconnect":
                    proc.close_channel()
                    proc.wait(5)
                    if _is_renderer(game.pid, binary):
                        raise RuntimeError("Orphaned guest after losing supervision")
                else:
                    if mode == "signal":
                        game.terminate()
                    if game.wait(5) != (23 if mode == "exit" else -signal.SIGTERM):
                        raise RuntimeError(f"Incorrect guest exit status: {game.returncode}")
            finally:
                proc.close_channel()
                if proc.poll() is None:
                    proc.send_signal(signal.SIGTERM)
                    proc.wait(5)


def main(app):
    executable = app.resolve(strict=True) / "Contents/MacOS/armgt-daemon"
    if _is_renderer(os.getpid(), executable):
        raise RuntimeError("The launch channel accepted an unrelated process")
    with tempfile.TemporaryDirectory(dir="/tmp") as work, native_direct_memory() as direct_fd:
        ipc = Path(work) / "renderer.shm"
        with (Path(work) / "renderer.log").open("w+b") as log:
            proc = RendererApp([str(executable), "--backend", "headless", "--shm", str(ipc)],
                               {}, log, direct_fd, 15)
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError("Renderer exited before initializing")
                    if ipc.exists() and ipc.stat().st_size:
                        break
                    time.sleep(0.05)
                else:
                    raise TimeoutError("Renderer did not create an IPC file")
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5)
            log.seek(0)
            if b"SIGTERM received" not in log.read():
                raise RuntimeError("Renderer shutdown was not reported on the passed log descriptor")
    with tempfile.TemporaryDirectory(dir="/tmp") as work:
        check_guest(executable, Path(work).resolve())
    print("Launch Services started the renderer, supervised the guest and forwarded shutdown")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
