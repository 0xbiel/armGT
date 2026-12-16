"""Guest-callable libkernel imports for native process startup."""

import struct
import time
from dataclasses import dataclass

from guest_memory import permitted
from kernel_semaphore import KernelSemaphores
from kernel_mutex import StaticPthreads, read_handle
from unicorn import UC_HOOK_CODE, UC_PROT_EXEC, UC_PROT_READ, UC_PROT_WRITE
from unicorn.x86_const import (
    UC_X86_REG_RAX, UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX,
    UC_X86_REG_RIP, UC_X86_REG_RSP, UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9,
)


@dataclass
class ThreadAttributes:
    stack: int = 0
    size: int = 1 << 20
    affinity: int = 0xffffffffffffffff


class KernelImports:
    def __init__(self, cpu, base, exports):
        self.cpu = cpu
        self.base = base
        self.exports = exports
        self.functions = []
        self.pthreads = StaticPthreads()
        self.callbacks = {}
        self.heap_api = None
        self.exit_status = None
        self.thread_attrs = {}
        self.entry_thread = 0x520000000000
        self.keys = {}
        self.specific = {}  # Values for the entry thread.
        self.exit_callbacks = None
        self.exit_stack = None
        cpu.mem_map(base, 0x4000, UC_PROT_READ | UC_PROT_EXEC)

    def bind(self, nid, callback, *, posix=False, orbis_error=False, library="libkernel", module="libkernel", argc=3):
        address = self.base + len(self.functions)
        self.functions.append((callback, orbis_error, argc))
        self.exports[nid, (library, 1), module] = address
        if posix:
            self.exports[nid, ("libScePosix", 1), "libkernel"] = address
        return address

    def install(self):
        for nid, opname, posix in (
            ("7H0iTOciTLo", "lock", True),
            ("2Z+PpY6CaJg", "unlock", True),
            ("mkx2fVhNMsg", "broadcast", True),
            ("2MOy+rUfuhQ", "signal", True),
            ("Op8TBGY5KHg", "wait", True),
            ("m5-2bsNfv7s", "cond_attr_init", False),
            ("c-bxj027czs", "cond_attr_clock", False),
            ("waPcxYiR3WA", "cond_attr_destroy", False),
            ("2Tb92quprl0", "cond_init", False),
            ("F8bUHwAG284", "attr_init", False),
            ("iMp8QpE+XO4", "attr_settype", False),
            ("smWEktiyyG0", "attr_destroy", False),
            ("cmo1RIYva9o", "mutex_init", False),
            ("9UK1vLZQft4", "lock", False),
            ("tn3VlD0hG60", "unlock", False),
        ):
            def pthread(pointer, second, third, operation=opname):
                if operation in ("lock", "unlock"):
                    return self.pthreads.call(self.cpu, pointer, thread=1,
                                              lock=operation == "lock", can_block=False)
                if operation.startswith("cond_"):
                    return self.pthreads.condition_init(self.cpu, pointer, operation, second)
                if operation.startswith("attr_"):
                    return self.pthreads.attribute(self.cpu, pointer, operation, second)
                if operation == "mutex_init":
                    return self.pthreads.init_mutex(self.cpu, pointer, second)
                return self.pthreads.condition(self.cpu, pointer, operation, mutex=second,
                                               thread=1, can_block=False)
            self.bind(nid, pthread, posix=posix, orbis_error=not posix)
        for nid, name in (("rNhWz+lvOMU", "thread_dtor"),
                          ("pB-yGZ2nQ9o", "atexit_count"),
                          ("WhCc1w3EhSI", "atexit_report")):
            def register(pointer, second, third, name=name):
                if pointer and not permitted(self.cpu, pointer, 1, UC_PROT_EXEC):
                    raise ValueError(f"unmapped guest {name} callback {pointer:#x}")
                self.callbacks[name] = pointer
            self.bind(nid, register)
        # This process has no guest AddressSanitizer replacement allocator.
        self.bind("bnZxYgAFeA0", lambda *_: 0)
        start = time.monotonic_ns()
        self.bind("BNowx2l588E", lambda *_: 1_000_000_000)
        self.bind("fgxnMeTNUtY", lambda *_: time.monotonic_ns() - start)
        self.bind("4J2sUJmuHZQ", lambda *_: (time.monotonic_ns() - start) // 1000)
        self.bind("p5EcQeEeJAE", self.register_heap)
        semaphores = KernelSemaphores(self.cpu)
        self.bind("188x57JYp0g", semaphores.create, argc=6, orbis_error=True)
        self.bind("Zxa0VhQVTsk", semaphores.wait, orbis_error=True)
        self.bind("12wOHk8ywb0", lambda h, n, _: semaphores.wait(h, n, 0, poll=True), orbis_error=True)
        self.bind("4czppHBiriw", semaphores.signal, orbis_error=True)
        self.bind("R1Jvn8bSCW8", semaphores.delete, orbis_error=True)
        self.bind("nsYoNRywwNg", self.attr_init, orbis_error=True)
        self.bind("62KCwEMmzcM", self.attr_destroy, orbis_error=True)
        self.bind("x1X76arYMxU", self.current_attrs, orbis_error=True)
        self.bind("8+s5BzZjxSg", self.attr_getaffinity, orbis_error=True)
        self.bind("3qxgM4ezETA", self.attr_setaffinity, orbis_error=True)
        self.bind("-quPa4SEJUw", self.attr_stack, orbis_error=True)
        self.bind("aI+OeCz8xrQ", lambda *_: self.entry_thread)
        self.bind("EotR8a3ASf4", lambda *_: self.entry_thread, posix=True)
        self.bind("mqULNdimTn0", self.key_create, posix=True)
        self.bind("6BpEZuDT7YI", self.key_delete, library="libScePosix")
        self.bind("0-KXaS70xy4", self.get_specific, posix=True)
        self.bind("WrOLvHU0yQM", self.set_specific, posix=True)
        self.bind("FJrT5LuUBAU", self.exit_thread, posix=True)
        self.bind("3kg7rT0NQIs", self.exit_thread)
        self.after_dtor = self.base + len(self.functions)
        self.functions.append((self.finish_exit, False, 3))
        self.cpu.mem_write(self.base, b"\xc3" * len(self.functions))
        self.cpu.hook_add(UC_HOOK_CODE, self.dispatch, None, self.base, self.after_dtor)

    def dispatch(self, cpu, pc, size, user):
        function, orbis_error, argc = self.functions[pc - self.base]
        regs = (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX, UC_X86_REG_RCX, UC_X86_REG_R8, UC_X86_REG_R9)
        args = [cpu.reg_read(reg) for reg in regs[:argc]]
        if argc == 7:
            slot = cpu.reg_read(UC_X86_REG_RSP) + 8
            if not permitted(cpu, slot, 8, UC_PROT_READ):
                raise ValueError("unreadable guest stack argument")
            args.append(struct.unpack("<Q", cpu.mem_read(slot, 8))[0])
        result = function(*args)
        if result is not None:
            if orbis_error and result:
                result |= 0x80020000
            cpu.reg_write(UC_X86_REG_RAX, result)

    def register_heap(self, pointer, second, third):
        if not permitted(self.cpu, pointer, 80, UC_PROT_READ):
            raise ValueError("unreadable guest heap API table")
        functions = struct.unpack("<10Q", self.cpu.mem_read(pointer, 80))
        if not all(functions[:2]):
            raise ValueError("guest heap API requires malloc and free")
        self.heap_api = functions

    def attr_init(self, pointer, second, third):
        if not permitted(self.cpu, pointer, 8, UC_PROT_WRITE):
            return 14
        self.pthreads.publish(self.cpu, pointer, self.thread_attrs, ThreadAttributes())
        return 0

    def attr_destroy(self, pointer, second, third):
        if not permitted(self.cpu, pointer, 8, UC_PROT_READ | UC_PROT_WRITE):
            return 14
        handle = read_handle(self.cpu, pointer)
        if handle not in self.thread_attrs:
            return 22
        self.cpu.mem_write(pointer, bytes(8))
        del self.thread_attrs[handle]
        return 0

    def current_attrs(self, thread, pointer, third):
        if thread != self.entry_thread:
            return 3
        if not permitted(self.cpu, pointer, 8, UC_PROT_READ):
            return 14
        handle = read_handle(self.cpu, pointer)
        if handle not in self.thread_attrs:
            return 22
        self.thread_attrs[handle] = ThreadAttributes(*self.entry_stack)
        return 0

    def attr_getaffinity(self, pointer, out, third):
        if not permitted(self.cpu, pointer, 8, UC_PROT_READ) or not permitted(self.cpu, out, 8, UC_PROT_WRITE):
            return 14
        attr = self.thread_attrs.get(read_handle(self.cpu, pointer))
        if attr is None:
            return 22
        self.cpu.mem_write(out, struct.pack("<Q", attr.affinity))
        return 0

    def attr_setaffinity(self, pointer, mask, third):
        if not permitted(self.cpu, pointer, 8, UC_PROT_READ):
            return 14
        attr = self.thread_attrs.get(read_handle(self.cpu, pointer))
        if attr is None:
            return 22
        attr.affinity = mask
        return 0

    def attr_stack(self, pointer, base_out, size_out):
        if not permitted(self.cpu, pointer, 8, UC_PROT_READ):
            return 14
        stack = self.thread_attrs.get(read_handle(self.cpu, pointer))
        if stack is None:
            return 22
        if not (permitted(self.cpu, base_out, 8, UC_PROT_WRITE) and
                permitted(self.cpu, size_out, 8, UC_PROT_WRITE)):
            return 14
        self.cpu.mem_write(base_out, struct.pack("<Q", stack.stack))
        self.cpu.mem_write(size_out, struct.pack("<Q", stack.size))
        return 0

    def key_create(self, pointer, destructor, third):
        if not permitted(self.cpu, pointer, 4, UC_PROT_WRITE):
            return 14
        for key in range(256):
            if key not in self.keys:
                self.cpu.mem_write(pointer, struct.pack("<I", key))
                self.keys[key] = destructor
                return 0
        return 35

    def key_delete(self, key, second, third):
        key &= 0xffffffff
        if key not in self.keys:
            return 22
        del self.keys[key]
        self.specific.pop(key, None)
        return 0

    def set_specific(self, key, value, third):
        key &= 0xffffffff
        if key not in self.keys:
            return 22
        if value:
            self.specific[key] = value
        else:
            self.specific.pop(key, None)
        return 0

    def get_specific(self, key, second, third):
        return self.specific.get(key & 0xffffffff, 0)

    def destructors(self):
        if dtor := self.callbacks.get("thread_dtor"):
            yield dtor, 0
        for _ in range(4):
            if not self.specific:
                break
            for key in range(256):
                value = self.specific.pop(key, 0)
                if value and (dtor := self.keys.get(key)):
                    yield dtor, value
        self.specific.clear()

    def exit_thread(self, status, second, third):
        if self.exit_status is not None:
            raise RuntimeError("guest called pthread_exit recursively")
        self.exit_status = status
        self.exit_stack = self.cpu.reg_read(UC_X86_REG_RSP)
        self.exit_callbacks = self.destructors()
        self.finish_exit(0, 0, 0)

    def finish_exit(self, first, second, third):
        if self.exit_status is None:
            raise RuntimeError("unexpected guest thread destructor return")
        callback = next(self.exit_callbacks, None)
        if callback is None:
            self.cpu.emu_stop()
            return
        pc, argument = callback
        if not permitted(self.cpu, self.exit_stack, 8, UC_PROT_WRITE):
            raise RuntimeError("unwritable guest thread exit stack")
        self.cpu.mem_write(self.exit_stack, struct.pack("<Q", self.after_dtor))
        self.cpu.reg_write(UC_X86_REG_RSP, self.exit_stack)
        self.cpu.reg_write(UC_X86_REG_RDI, argument)
        self.cpu.reg_write(UC_X86_REG_RIP, pc)
