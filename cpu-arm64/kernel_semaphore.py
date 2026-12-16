"""Guest kernel counting semaphores with FIFO or guest-priority wake order."""

import struct
import threading
import time
from dataclasses import dataclass

from guest_memory import permitted
from unicorn import UC_PROT_READ, UC_PROT_WRITE


@dataclass(eq=False)
class Waiter:
    need: int
    priority: int
    result: int | None = None


class Semaphore:
    def __init__(self, count, maximum, fifo):
        self.count = count
        self.maximum = maximum
        self.fifo = fifo
        self.changed = threading.Condition()
        self.waiters = []
        self.deleted = False

    def take(self, need, priority, timeout, *, poll=False, can_block=True):
        with self.changed:
            if self.deleted:
                return 3
            if not 0 < need <= self.maximum:
                return 22
            if self.count >= need:
                self.count -= need
                return 0
            if poll:
                return 16
            if timeout == 0:
                return 60
            if not can_block and timeout is None:
                raise RuntimeError("guest semaphore wait needs a runnable peer")
            waiter = Waiter(need, priority)
            self.waiters.append(waiter)
            if not self.fifo:
                self.waiters.sort(key=lambda w: w.priority)
            if not self.changed.wait_for(lambda: waiter.result is not None, timeout):
                self.waiters.remove(waiter)
                return 60
            return waiter.result

    def signal(self, count):
        with self.changed:
            if self.deleted:
                return 3
            if count <= 0 or self.count + count > self.maximum:
                return 22
            self.count += count
            for waiter in self.waiters[:]:
                if waiter.need <= self.count:
                    self.count -= waiter.need
                    waiter.result = 0
                    self.waiters.remove(waiter)
            self.changed.notify_all()
            return 0

    def delete(self):
        with self.changed:
            self.deleted = True
            for waiter in self.waiters:
                waiter.result = 13
            self.waiters.clear()
            self.changed.notify_all()


class KernelSemaphores:
    def __init__(self, cpu):
        self.cpu = cpu
        self.sems = {}
        self.next_id = 1

    def create(self, out, name, attr, initial, maximum, options):
        initial &= 0xffffffff
        maximum &= 0xffffffff
        if not name or attr > 2 or not 0 < maximum <= 0x7fffffff or initial > maximum:
            return 22
        if not permitted(self.cpu, out, 4, UC_PROT_WRITE):
            return 14
        handle = self.next_id
        self.next_id += 1
        self.sems[handle] = Semaphore(initial, maximum, attr == 1)
        self.cpu.mem_write(out, struct.pack("<I", handle))
        return 0

    def wait(self, handle, count, timeout_ptr, *, poll=False):
        sem = self.sems.get(handle & 0xffffffff)
        if sem is None:
            return 3
        timeout = None
        if timeout_ptr:
            if not permitted(self.cpu, timeout_ptr, 4, UC_PROT_READ | UC_PROT_WRITE):
                return 14
            timeout, = struct.unpack("<I", self.cpu.mem_read(timeout_ptr, 4))
        start = time.monotonic_ns()
        result = sem.take(count & 0xffffffff, 0x2bc, None if timeout is None else timeout / 1e6,
                          poll=poll, can_block=False)
        if timeout is not None:
            remaining = max(0, timeout - (time.monotonic_ns() - start) // 1000)
            self.cpu.mem_write(timeout_ptr, struct.pack("<I", remaining))
        return result

    def signal(self, handle, count, unused):
        sem = self.sems.get(handle & 0xffffffff)
        return sem.signal(count & 0xffffffff) if sem else 3

    def delete(self, handle, *_):
        sem = self.sems.pop(handle & 0xffffffff, None)
        if sem is None:
            return 3
        sem.delete()
        return 0
