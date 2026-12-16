"""Launch the window-owning Metal renderer as a macOS application."""

import array
import os
from pathlib import Path
import select
import signal
import socket
import struct
import subprocess
import tempfile
import time


def _peer_pid(peer):
    # Darwin sys/un.h. These constants aren't exposed by Python on macOS.
    sol_local, local_peerpid = 0, 2
    data = peer.getsockopt(sol_local, local_peerpid, struct.calcsize("i"))
    return struct.unpack("i", data)[0]


def _is_renderer(pid, executable):
    # Verify both the user and the actual executable before sending descriptors
    # or forwarding a signal. 'open -W' is the monitor, not the renderer.
    if pid <= 0:
        return False
    ps = subprocess.run(["/bin/ps", "-ww", "-p", str(pid), "-o", "uid=,comm="],
                        capture_output=True, text=True)
    if ps.returncode:
        return False
    fields = ps.stdout.strip().split(maxsplit=1)
    return len(fields) == 2 and fields[0] == str(os.geteuid()) and fields[1] == str(executable)


def _launch_environment(renderer, program, guest):
    # The renderer has already applied the launcher's cache and shader flags.
    # The guest can supply its own paths without undoing those settings.
    game_keys = {"ARMGT_APP0", "ARMGT_GUEST_DATA", "ARMGT_SHM_PATH", "ARMGT_SYS_MODULES_DIR",
                 "ARMGT_FONTS_DIR", "ARMGT_STUB_UNKNOWN"}
    env = {k: v for k, v in renderer.items()
           if not k.startswith("ARMGT_LAUNCH_") and k != "ARMGT_NATIVE_DIRECT_FD"}
    for name, value in guest.items():
        if (name.startswith("ARMGT_") and not name.startswith("ARMGT_LAUNCH_") and
                name != "ARMGT_NATIVE_DIRECT_FD" and (name in game_keys or name not in env)):
            env[name] = value
    env["ARMGT_LAUNCH_GAME"] = str(program)
    env["ARMGT_LAUNCH_TMPDIR"] = guest["TMPDIR"]
    return env


class RendererApp:
    def __init__(self, argv, env, log, direct_fd, startup_timeout, *, guest=None):
        self.executable = Path(argv[0]).resolve(strict=True)
        app = self.executable.parents[2]
        if app.suffix != ".app" or not (app / "Contents/Info.plist").is_file():
            raise ValueError(f"Expected a renderer application bundle at {app}")
        self.pid = None
        self._channel = None
        if guest:
            program, guest_env, output = guest
            self._program = Path(program).resolve(strict=True)
            if self._program.name != "armgt-game" or not os.access(self._program, os.X_OK):
                raise ValueError("Expected a staged armgt-game executable")
            env = _launch_environment(env, self._program, guest_env)
        # macOS Unix-domain socket paths are short. mkdtemp sets mode 0700.
        with tempfile.TemporaryDirectory(prefix="armgt-launch-", dir="/tmp") as work, \
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            path = work + "/renderer"
            listener.bind(path)
            listener.listen(1)
            listener.settimeout(0.25)
            cmd = ["/usr/bin/open", "-n", "-W"]
            if "--fullscreen" not in argv:
                cmd.append("-g")
            for name, value in env.items():
                if name in {"ARMGT_NATIVE_DIRECT_FD", "ARMGT_LAUNCH_SOCKET"}:
                    continue
                if name.startswith(("ARMGT_", "MTL_")) or name == "LLVM_PROFILE_FILE":
                    cmd.extend(["--env", f"{name}={value}"])
            cmd.extend(["--env", f"ARMGT_LAUNCH_SOCKET={path}", str(app), "--args", *argv[1:]])
            self.monitor = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + min(30, startup_timeout)
                while time.monotonic() < deadline:
                    if self.poll() is not None:
                        raise RuntimeError(f"Launch Services exited before starting {app}")
                    try:
                        peer, _ = listener.accept()
                    except socket.timeout:
                        continue
                    with peer:
                        pid = _peer_pid(peer)
                        if not _is_renderer(pid, self.executable):
                            raise RuntimeError("Renderer launch socket peer did not match the application")
                        self.pid = pid
                        fds = array.array("i", [direct_fd, log.fileno()])
                        if guest:
                            fds.append(output.fileno())
                            self._channel = peer.dup()
                        if peer.sendmsg([b"G" if guest else b"A"],
                                        [(socket.SOL_SOCKET, socket.SCM_RIGHTS, fds)]) != 1:
                            raise RuntimeError("Failed to pass the direct memory descriptor")
                    print(f"[launch] Started renderer application pid={pid}", flush=True)
                    return
                raise TimeoutError(f"Renderer did not connect to its launch socket: {app}")
            except BaseException:
                self.close_channel()
                if self.pid is not None:
                    self.send_signal(signal.SIGTERM)
                self.monitor.terminate()
                self.monitor.wait(timeout=5)
                raise

    def close_channel(self):
        if self._channel is not None:
            self._channel.close()
            self._channel = None

    def start_guest(self, timeout):
        # The caller has verified IPC readiness and rechecked all launch limits.
        channel = self._channel
        if channel is None:
            raise RuntimeError("No pending game launch")
        channel.settimeout(timeout)
        channel.sendall(b"S")
        data = bytearray()
        deadline = time.monotonic() + timeout
        while len(data) < 4:
            channel.settimeout(max(0.001, deadline - time.monotonic()))
            part = channel.recv(4 - len(data))
            if not part:
                raise RuntimeError("Renderer closed before reporting the guest PID")
            data.extend(part)
        pid, = struct.unpack("=i", data)
        if pid <= 0:
            raise OSError(-pid, os.strerror(-pid), str(self._program))
        channel.setblocking(False)
        print(f"[launch] Started renderer-owned game pid={pid}", flush=True)
        return RendererGuest(channel, pid, self._program)

    @property
    def returncode(self):
        return self.monitor.returncode

    def poll(self):
        return self.monitor.poll()

    def wait(self, timeout=None):
        return self.monitor.wait(timeout=timeout)

    def send_signal(self, sig):
        if self.poll() is None and _is_renderer(self.pid, self.executable):
            try:
                os.kill(self.pid, sig)
            except ProcessLookupError:
                pass

    def kill(self):
        self.send_signal(signal.SIGKILL)


class RendererGuest:
    """The render app reaps its own child and sends its exit status over the socket."""

    def __init__(self, channel, pid, program):
        self.channel = channel
        self.pid = pid
        self.program = program
        self.returncode = None
        self._status = bytearray()
        self._eof = False

    def poll(self):
        if self.returncode is None:
            try:
                data = b"" if self._eof else self.channel.recv(4 - len(self._status))
            except BlockingIOError:
                return None
            except ConnectionResetError:
                data = b""
            if not data:
                self._eof = True
                # A clean window close tears down the child. If the renderer
                # crashed, the launcher still owns the fallback signal path.
                if not _is_renderer(self.pid, self.program):
                    self.returncode = 0
            else:
                self._status.extend(data)
                if len(self._status) == 4:
                    self.returncode, = struct.unpack("=i", self._status)
        return self.returncode

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(str(self.program), timeout)
            if self._eof:
                time.sleep(min(remaining, 0.05))
            else:
                select.select([self.channel], [], [], min(remaining, 0.05))
        return self.returncode

    def _signal(self, sig):
        if self.poll() is None and _is_renderer(self.pid, self.program):
            try:
                os.kill(self.pid, sig)
            except ProcessLookupError:
                pass

    def terminate(self):
        self._signal(signal.SIGTERM)

    def kill(self):
        self._signal(signal.SIGKILL)
