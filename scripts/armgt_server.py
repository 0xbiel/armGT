"""A LAN Battle server is GT7 without a window, picture or sound, next to the game people play.

It has its own lock and records its processes, so a normal session can tell them apart from a
stuck one. The folder passed to --server holds `view`, which says how much the server shows:
0 is a normal window, 1 is hidden and 2 is hidden with the GPU idle. The launcher app writes it.
"""
import fcntl
import json
import mmap
import os
import re
import struct
import subprocess
import threading
import time
from pathlib import Path

RECORD = "server.json"
LOCK = "server.lock"


def processes(locks: Path) -> list[int]:
    """The running server's process IDs. A record without its lock is left over; ignore it."""
    try:
        with (locks / LOCK).open("r") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pids = json.loads((locks / RECORD).read_text())
                return [pid for pid in pids if type(pid) is int and pid > 1]
    except (OSError, ValueError, TypeError):
        pass
    return []


class Server:
    def __init__(self, folder: Path, locks: Path):
        self.folder, self.locks = folder.resolve(), locks
        self.view_file = self.folder / "view"
        self.pids = []
        self.quiet = None
        self.next = 0

    def __enter__(self):
        self.lock = (self.locks / LOCK).open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("another armGT server is running") from None
        self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        # GT7 needs its compute work while it loads, even if nobody is watching.
        self.view_file.write_text("1\n")
        for old in ("room", "state", "pad", "pad.ack", "pad.part", "command", "reply", "setup.json", "step"):
            (self.folder / old).unlink(missing_ok=True)
        self.opener = None
        self.record([])
        return self

    def __exit__(self, *_):
        if self.opener:
            self.opener.stopped.set()
        (self.folder / "state").unlink(missing_ok=True)
        (self.locks / RECORD).unlink(missing_ok=True)
        self.lock.close()

    def record(self, pids):
        self.pids = pids
        part = self.locks / (RECORD + ".part")
        part.write_text(json.dumps(pids))
        part.replace(self.locks / RECORD)

    def environment(self, guest: dict, renderer: dict):
        guest["ARMGT_AUDIO"] = "0"
        guest["ARMGT_GUEST_UI_ROLE"] = "0"  # Leave the performance cores to the player's game.
        guest["ARMGT_SERVER_DIR"] = str(self.folder)
        renderer["ARMGT_SERVER_VIEW_FILE"] = str(self.view_file)
        renderer["ARMGT_TRACE_FRAME_CPU"] = "1"  # RoomOpener reads the draw counts.

    def poll(self):
        """Move the server to the efficiency cores once it only has to keep the room running."""
        now = time.monotonic()
        if now < self.next or not self.pids:
            return
        self.next = now + 0.5
        try:
            quiet = self.view_file.read_text().strip() == "2"
        except OSError:
            return
        if quiet != self.quiet:
            self.quiet = quiet
            for pid in self.pids:
                subprocess.run(["/usr/sbin/taskpolicy", "-b" if quiet else "-B", "-p", str(pid)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def room_name(value: str) -> str:
    """The same rule as aot_room_name.hpp, which accepts the name in place of GT7's online check."""
    if not re.fullmatch(r"(?! )[A-Za-z0-9 \-_.,!?'&()#+:]{1,15}(?<! )", value):
        raise ValueError("room name must be 1 to 15 letters, numbers, spaces or simple punctuation")
    return value


class RoomOpener(threading.Thread):
    """Walk GT7's menus to an open room. The runtime writes `room` when GT7 is really there."""

    def __init__(self, server: Server, name: str, log: Path, pad: Path, keyboard: Path):
        super().__init__(daemon=True)
        self.server, self.name_, self.log, self.pad, self.keyboard = server, name, log, pad, keyboard
        self.stopped = threading.Event()
        self.sequence = time.time_ns() // 1_000_000

    def state(self, value):
        part = self.server.folder / "state.part"
        part.write_text(value + "\n")
        part.replace(self.server.folder / "state")

    def wait(self, seconds):
        if self.stopped.wait(seconds):
            raise InterruptedError

    def press(self, *buttons):
        for button in buttons:
            if isinstance(button, (int, float)):
                self.wait(button)
                continue
            self.sequence += 1
            part = self.pad.with_suffix(".part")
            part.write_text(f"{self.sequence} {button} 150\n")
            part.replace(self.pad)
            reply, deadline = Path(f"{self.pad}.ack"), time.monotonic() + 3
            while time.monotonic() < deadline:
                try:
                    if reply.read_text().strip() == str(self.sequence):
                        break
                except OSError:
                    pass
                self.wait(0.02)
            self.wait(0.5)

    def draws(self):
        """Median draws per frame. It tells the title, a loading screen and the map apart."""
        try:
            with self.log.open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 12000))
                rows = [line.split() for line in log.read().decode(errors="replace").splitlines()[1:-1]]
        except OSError:
            return 0
        counts = sorted(int(row[10]) for row in rows[-60:]
                        if len(row) == 12 and row[0] == "[armgt-frame-cpu]" and row[10].isdigit())
        return counts[len(counts) // 2] if counts else 0

    def until(self, ready, limit, press=None, gap=2.6):
        deadline, again = time.monotonic() + limit, 0
        while time.monotonic() < deadline:
            if ready(self.draws()):
                return
            if press and time.monotonic() >= again:
                self.press(press)
                again = time.monotonic() + gap
            self.wait(0.2)
        raise TimeoutError

    def room(self):
        try:
            return (self.server.folder / "room").read_text().strip()
        except OSError:
            return ""

    def type(self, text):
        with self.keyboard.open("r+b") as file, mmap.mmap(file.fileno(), 4096) as channel:
            deadline = time.monotonic() + 10
            while not (request := struct.unpack_from("<I", channel, 4)[0]) or \
                    struct.unpack_from("<I", channel, 8)[0] == request:
                if time.monotonic() >= deadline:
                    raise TimeoutError
                self.wait(0.1)
            data = text.encode("utf-16-le") + b"\0\0"
            offset = 24 + 513 * 2
            struct.pack_into("<I", channel, 20, 1)
            channel[offset:offset + len(data)] = data
            struct.pack_into("<I", channel, 8, request)

    def open(self):
        self.state("loading")
        self.until(lambda d: d > 0, 120)
        self.until(lambda d: 0 < d < 60, 120)  # Introduction.
        self.until(lambda d: 1000 < d < 3500, 150, "cross")
        self.state("opening")
        # That is the title screen, or the map if a press came late. Circle leads from the map to
        # the title and does nothing there. Entering from the title puts the cursor on the Café.
        self.press(4, "circle", 5, "circle", 4, "cross", 8)
        self.press("right", 1, "right", 1, "down", 1.5, "cross", 14)  # Multiplayer.
        self.press("right", 1, "right", 1, "right", 1, "cross", 15)  # LAN Battle.
        self.press("right", "cross", 7, "cross", 2)  # Create Room, then its name.
        self.type(self.name_)
        self.press(3, "left", 1, "left", 1, "down", "down", "down", 1, "cross")
        deadline = time.monotonic() + 90
        while not self.room():
            if time.monotonic() >= deadline:
                raise TimeoutError
            self.wait(0.5)
        # Let people practice straight away. GT7 may still be preparing the room.
        deadline = time.monotonic() + 60
        while (answer := self.command("practice")) != "ok":
            if answer != "not-now" or time.monotonic() >= deadline:
                raise TimeoutError
            self.wait(1)

    def command(self, word):
        """Ask GT7 for something through aot_server.hpp. Returns its answer."""
        number = str(time.time_ns())
        part = self.server.folder / "command.part"
        part.write_text(f"{number} {word}\n")
        part.replace(self.server.folder / "command")
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            try:
                answer = (self.server.folder / "reply").read_text().split()
            except OSError:
                answer = []
            if len(answer) > 1 and answer[0] == number:
                return answer[1]
            self.wait(0.1)
        raise TimeoutError

    def run(self):
        try:
            self.open()
        except InterruptedError:
            return
        except (TimeoutError, OSError):
            # Someone can finish this by hand: show the screen, and hide it once the room is open.
            self.state("help")
            self.server.view_file.write_text("0\n")
            while self.room() != "practice":
                if self.stopped.wait(0.5):
                    return
        if self.stopped.wait(6):  # The track is still loading.
            return
        self.server.view_file.write_text("2\n")
        self.state("open")
