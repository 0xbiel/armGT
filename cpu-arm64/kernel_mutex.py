"""Process-local PS4 mutexes and condition variables."""

import threading
from dataclasses import dataclass
from enum import IntEnum

from guest_memory import permitted
from unicorn import UC_PROT_READ, UC_PROT_WRITE


class MutexType(IntEnum):
    ERROR_CHECK = 1
    RECURSIVE = 2
    NORMAL = 3
    ADAPTIVE = 4


@dataclass
class Mutex:
    kind: MutexType
    owner: int | None = None
    depth: int = 0


def read_handle(cpu, pointer):
    return int.from_bytes(cpu.mem_read(pointer, 8), "little")


class StaticPthreads:
    def __init__(self):
        self.mutexes = {}
        self.attributes = {}
        self.conditions = {}
        self.cond_attributes = {}
        self.next_handle = 0x510000000000
        self.lock = threading.Lock()
        self.changed = threading.Condition(self.lock)

    def publish(self, cpu, pointer, table, value):
        handle = self.next_handle
        cpu.mem_write(pointer, handle.to_bytes(8, "little"))
        self.next_handle += 16
        table[handle] = value
        return handle

    def attribute(self, cpu, pointer, operation, value):
        with self.lock:
            if operation == "attr_init":
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                self.publish(cpu, pointer, self.attributes, MutexType.ERROR_CHECK)
                return 0
            if not permitted(cpu, pointer, 8, UC_PROT_READ):
                return 14
            handle = read_handle(cpu, pointer)
            if handle not in self.attributes:
                return 22
            if operation == "attr_settype":
                try:
                    self.attributes[handle] = MutexType(value & 0xffffffff)
                except ValueError:
                    return 22
            elif operation == "attr_destroy":
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                cpu.mem_write(pointer, bytes(8))
                del self.attributes[handle]
            else:
                raise ValueError(f"unknown mutex attribute operation {operation}")
            return 0

    def condition_init(self, cpu, pointer, operation, arg):
        with self.lock:
            if operation == "cond_attr_init":
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                self.publish(cpu, pointer, self.cond_attributes, 0)
                return 0
            if operation == "cond_init":
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                clock = 0
                if arg:
                    if not permitted(cpu, arg, 8, UC_PROT_READ):
                        return 14
                    attr = read_handle(cpu, arg)
                    if attr:
                        if attr not in self.cond_attributes:
                            return 22
                        clock = self.cond_attributes[attr]
                self.publish(cpu, pointer, self.conditions, (threading.Condition(self.lock), clock))
                return 0
            if not permitted(cpu, pointer, 8, UC_PROT_READ):
                return 14
            attr = read_handle(cpu, pointer)
            if attr not in self.cond_attributes:
                return 22
            if operation == "cond_attr_clock":
                if arg not in (0, 1, 2, 4):
                    return 22
                self.cond_attributes[attr] = arg
            elif operation == "cond_attr_destroy":
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                cpu.mem_write(pointer, bytes(8))
                del self.cond_attributes[attr]
            else:
                raise ValueError(f"unknown condition attribute operation {operation}")
            return 0

    def init_mutex(self, cpu, pointer, attributes):
        with self.lock:
            if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                return 14
            kind = MutexType.ERROR_CHECK
            if attributes:
                if not permitted(cpu, attributes, 8, UC_PROT_READ):
                    return 14
                handle = read_handle(cpu, attributes)
                if handle:
                    kind = self.attributes.get(handle)
                    if kind is None:
                        return 22
            self.publish(cpu, pointer, self.mutexes, Mutex(kind))
            return 0

    def call(self, cpu, pointer, thread, lock, *, can_block=True):
        with self.changed:
            if not permitted(cpu, pointer, 8, UC_PROT_READ):
                return 14
            handle = read_handle(cpu, pointer)
            if handle in (0, 1):
                if not lock:
                    return 1
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                kind = MutexType.ADAPTIVE if handle else MutexType.ERROR_CHECK
                handle = self.publish(cpu, pointer, self.mutexes, Mutex(kind))
            mutex = self.mutexes.get(handle)
            if mutex is None:
                return 22
            if lock:
                if mutex.owner == thread:
                    if mutex.kind == MutexType.RECURSIVE:
                        mutex.depth += 1
                        return 0
                    if mutex.kind != MutexType.NORMAL:
                        return 11
                if mutex.owner is not None and not can_block:
                    raise RuntimeError("guest mutex lock cannot progress on the entry thread")
                self.changed.wait_for(lambda: mutex.owner is None)
                mutex.owner, mutex.depth = thread, 1
            else:
                if mutex.owner != thread:
                    return 1
                mutex.depth -= 1
                if not mutex.depth:
                    mutex.owner = None
                    self.changed.notify_all()
            return 0

    def condition(self, cpu, pointer, operation, *, mutex=0, thread=None, can_block=True):
        with self.changed:
            if not permitted(cpu, pointer, 8, UC_PROT_READ):
                return 14
            handle = read_handle(cpu, pointer)
            if handle == 0:
                if not permitted(cpu, pointer, 8, UC_PROT_WRITE):
                    return 14
                handle = self.publish(cpu, pointer, self.conditions, (threading.Condition(self.lock), 0))
            if handle not in self.conditions:
                return 22
            waiters, _ = self.conditions[handle]
            if operation == "broadcast":
                waiters.notify_all()
            elif operation == "signal":
                waiters.notify()
            elif operation == "wait":
                if not permitted(cpu, mutex, 8, UC_PROT_READ):
                    return 14
                mutex_handle = read_handle(cpu, mutex)
                if mutex_handle in (0, 1):
                    return 1
                state = self.mutexes.get(mutex_handle)
                if state is None:
                    return 22
                if state.owner != thread:
                    return 1
                if not can_block:
                    raise RuntimeError("guest condition wait needs a runnable peer")
                # The same lock protects waiter registration and guest mutex ownership.
                depth = state.depth
                state.owner, state.depth = None, 0
                self.changed.notify_all()
                waiters.wait()
                self.changed.wait_for(lambda: state.owner is None)
                state.owner, state.depth = thread, depth
            else:
                raise ValueError(f"unknown condition operation {operation}")
            return 0
