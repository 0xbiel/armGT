"""Optional macOS footprint and memory pressure monitoring for native runs."""

import ctypes as c
import errno
import os
import sys
import time


MIB = 1 << 20


class MemoryLimit(RuntimeError):
    """The launcher must stop its children before doing any more work."""


class _Usage(c.Structure):
    # sys/resource.h, rusage_info_v0
    _fields_ = [("uuid", c.c_uint8 * 16)] + [
        (name, c.c_uint64) for name in (
            "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins",
            "wired_size", "resident_size", "phys_footprint", "start_abstime", "exit_abstime"
        )
    ]


class _Swap(c.Structure):
    # sys/sysctl.h, xsw_usage
    _fields_ = [("total", c.c_uint64), ("avail", c.c_uint64), ("used", c.c_uint64),
                ("pagesize", c.c_uint32), ("encrypted", c.c_int)]


class MacMemory:
    def __init__(self):
        self.lib = c.CDLL(None, use_errno=True)
        self.lib.proc_pid_rusage.argtypes = [c.c_int, c.c_int, c.POINTER(_Usage)]
        self.lib.proc_listpids.argtypes = [c.c_uint, c.c_uint, c.c_void_p, c.c_int]
        self.lib.proc_name.argtypes = [c.c_int, c.c_void_p, c.c_uint]
        self.lib.sysctlbyname.argtypes = [c.c_char_p, c.c_void_p, c.POINTER(c.c_size_t),
                                          c.c_void_p, c.c_size_t]

    def footprint(self, pid):
        usage = _Usage()
        if self.lib.proc_pid_rusage(pid, 0, c.byref(usage)) != 0:
            raise OSError(c.get_errno(), f"cannot read memory for PID {pid}")
        return usage.phys_footprint

    def compilers(self):
        # Metal compilation is an XPC service. Charge every service for this
        # user conservatively, including those shared with other applications.
        uid_only = 4
        size = 1024
        while True:
            pids = (c.c_int * size)()
            used = self.lib.proc_listpids(uid_only, os.getuid(), pids, c.sizeof(pids))
            if used <= 0:
                raise OSError(c.get_errno(), "cannot enumerate Metal compiler services")
            if used < c.sizeof(pids):
                break
            size *= 2
        total = 0
        name = c.create_string_buffer(128)
        for pid in pids[:used // c.sizeof(c.c_int)]:
            if self.lib.proc_name(pid, name, len(name)) <= 0 or name.value != b"MTLCompilerService":
                continue
            try:
                total += self.footprint(pid)
            except OSError as error:
                if error.errno != errno.ESRCH:
                    raise
        return total

    def sysctl(self, key, value):
        size = c.c_size_t(c.sizeof(value))
        if self.lib.sysctlbyname(key, c.byref(value), c.byref(size), None, 0) != 0 or size.value != c.sizeof(value):
            raise OSError(c.get_errno(), f"cannot read {key.decode()}")
        return value

    def pressure(self):
        return self.sysctl(b"kern.memorystatus_vm_pressure_level", c.c_int()).value

    def swap(self):
        return self.sysctl(b"vm.swapusage", _Swap()).used


SHARED_LIMIT_MIB = 12397  # 13 decimal GB for a LAN Battle server and a game together.


class MemoryGuard:
    def __init__(self, limit_mib, swap_growth_mib=None, *, loading_marker=None, footprint_only=False):
        # Without a limit of its own, a game is only limited while a server runs next to it.
        self.alone_limit = limit_mib * MIB if limit_mib else float("inf")
        self.limit = self.alone_limit
        self.swap_limit = swap_growth_mib * MIB if swap_growth_mib is not None else None
        self.min_swap = None
        self.peak = 0
        self.next_log = 0
        self.last_total = 0
        self.next_scan = 0
        self.compiler_bytes = 0
        self.loading_marker = loading_marker
        self.footprint_only = footprint_only
        self.last_pressure = None
        self.warning_started = None
        self.system = MacMemory()
        # Process IDs of a LAN Battle server next to this game. Both share one limit.
        self.server = lambda: []
        self.server_bytes = 0
        self.shared_limit = SHARED_LIMIT_MIB * MIB

    def check(self, renderer=None, game=None):
        now = time.monotonic()
        try:
            pressure = self.system.pressure()
            swap = self.system.swap()
            if now >= self.next_scan:
                self.compiler_bytes = self.system.compilers()
                self.next_scan = now + (0.05 if self.footprint_only else 0.2)
                self.server_bytes = 0
                for pid in self.server():
                    try:
                        self.server_bytes += self.system.footprint(pid)
                    except OSError as error:
                        # The server may stop at any time. That never ends the game.
                        if error.errno != errno.ESRCH:
                            raise
            daemon_bytes = self.system.footprint(renderer) if renderer else 0
            game_bytes = self.system.footprint(game) if game else 0
            launcher_bytes = self.system.footprint(os.getpid())
        except OSError as error:
            raise MemoryLimit(f"memory monitoring unavailable ({error})") from error
        total = daemon_bytes + game_bytes + launcher_bytes + self.compiler_bytes + self.server_bytes
        self.limit = self.alone_limit
        if self.server_bytes:
            self.limit = self.shared_limit
        self.peak = max(self.peak, total)
        self.min_swap = swap if self.min_swap is None else min(swap, self.min_swap)
        growth = swap - self.min_swap
        reason = None
        if total >= self.limit:
            reason = "combined footprint limit"
        elif self.swap_limit is not None and growth >= self.swap_limit:
            reason = "system swap growth limit"
        elif pressure == 1 or self.footprint_only:
            self.warning_started = None
        elif (pressure == 2 and renderer and game and self.loading_marker is not None
              and self.loading_marker.is_file()):
            # Only a marked load can tolerate a brief warning. A missing
            # marker, a critical event or a resource cap always stops now.
            if self.warning_started is None:
                self.warning_started = now
                self.next_log = 0
            elif now - self.warning_started >= 5:
                reason = "macOS memory pressure during loading"
        else:
            reason = "macOS memory pressure"
        if reason or pressure != self.last_pressure or now >= self.next_log or abs(total - self.last_total) >= 128 * MIB:
            print(f"[armgt-memory] t={time.monotonic_ns()} MiB total={total/MIB:.1f} "
                  f"limit={self.limit/MIB:.0f} peak={self.peak/MIB:.1f} renderer={daemon_bytes/MIB:.1f} "
                  f"game={game_bytes/MIB:.1f} launcher={launcher_bytes/MIB:.1f} "
                  f"compilers={self.compiler_bytes/MIB:.1f} server={self.server_bytes/MIB:.1f} pressure={pressure} "
                  f"swap={swap/MIB:.1f} growth={growth/MIB:.1f}", file=sys.stderr, flush=True)
            self.next_log = now + 2
            self.last_total = total
            self.last_pressure = pressure
        if reason:
            raise MemoryLimit(reason)
