"""Check the guest ABI operations that let the native GT7 bootstrap reach libkernel."""

import os
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from unicorn import UC_ARCH_X86, UC_HOOK_INSN_INVALID, UC_MODE_64, UC_PROT_READ, Uc
from unicorn import x86_const as x86
from unicorn.x86_const import UC_X86_REG_R14, UC_X86_REG_RBX, UC_X86_REG_YMM0, UC_X86_REG_RDI, UC_X86_REG_RAX, UC_X86_REG_RSP

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cpu-arm64"))
from direct_memory import DirectMemory, PAGE
from guest_tls import ThreadLocals, TlsImage
from kernel_imports import KernelImports
from kernel_semaphore import Semaphore
from kernel_mutex import StaticPthreads
from sysmodule import SystemModules
from unittest.mock import patch
from vector_move import WideMove


class NativeBootstrapTests(unittest.TestCase):
    def test_random_module_lifetime_and_buffer_limits(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x1000)
        modules = SystemModules(cpu)
        module = modules.RANDOM
        self.assertEqual(modules.is_loaded(module), modules.NOT_LOADED)
        self.assertEqual(modules.is_loaded(0), modules.INVALID_ID)
        self.assertEqual(modules.load(module), 0)
        self.assertEqual(modules.load(module), 0)
        self.assertEqual(modules.unload(module), 0)
        self.assertEqual(modules.is_loaded(module), 0)
        with patch("sysmodule.secrets.token_bytes", return_value=bytes(range(64))) as rng:
            self.assertEqual(modules.random_bytes(0x1fc0, 64), 0)
            self.assertEqual(modules.random_bytes(0x1fc0, 65), modules.RANDOM_INVALID)
            self.assertEqual(modules.random_bytes(0, 0), 0)
            with self.assertRaises(ValueError):
                modules.random_bytes(0x1fff, 2)
            rng.assert_called_once_with(64)
        self.assertEqual(cpu.mem_read(0x1fc0, 64), bytes(range(64)))
        self.assertEqual(modules.unload(module), 0)
        self.assertEqual(modules.unload(module), modules.NOT_LOADED)
        with self.assertRaises(ValueError):
            modules.random_bytes(0x1000, 8)

    def test_unaligned_vector_copy(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x4000)
        cpu.hook_add(UC_HOOK_INSN_INVALID, WideMove().handle)
        code = bytes.fromhex("c4c17c1006 c5fc114310")
        cpu.mem_write(0x1000, code)
        value = bytes(range(32))
        cpu.mem_write(0x2FF7, value)
        cpu.reg_write(UC_X86_REG_R14, 0x2FF7)
        cpu.reg_write(UC_X86_REG_RBX, 0x3FEA)
        cpu.emu_start(0x1000, 0x1000 + len(code), count=8)
        self.assertEqual(cpu.mem_read(0x3FFA, 32), value)
        self.assertEqual(cpu.reg_read(UC_X86_REG_YMM0), int.from_bytes(value, "little"))
        cpu.mem_protect(0x4000, 0x1000, UC_PROT_READ)
        cpu.mem_write(0x3FFA, bytes(32))
        with self.assertRaises(Exception) as failed:
            cpu.emu_start(0x1005, 0x100A, count=8)
        self.assertIn("instruction", str(failed.exception).lower())
        self.assertEqual(cpu.mem_read(0x3FFA, 32), bytes(32))

    def test_mutex_contention_and_ownership(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x1000)
        mutexes = StaticPthreads()
        self.assertEqual(mutexes.call(cpu, 0x1000, 1, True), 0)
        self.assertEqual(mutexes.call(cpu, 0x1000, 1, True), 11)
        self.assertEqual(mutexes.call(cpu, 0x1000, 2, False), 1)
        started, acquired = threading.Event(), threading.Event()
        results = []

        def second_thread():
            started.set()
            results.append(mutexes.call(cpu, 0x1000, 2, True))
            acquired.set()
            results.append(mutexes.call(cpu, 0x1000, 2, False))

        peer = threading.Thread(target=second_thread, daemon=True)
        peer.start()
        self.assertTrue(started.wait(1))
        self.assertFalse(acquired.wait(0.02))
        self.assertEqual(mutexes.call(cpu, 0x1000, 1, False), 0)
        peer.join(2)
        self.assertFalse(peer.is_alive())
        self.assertEqual(results, [0, 0])
        self.assertEqual(mutexes.call(cpu, 0x5000, 1, True), 14)

    def test_native_vex_upper_lanes_and_shuffles(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x2000)
        def lanes(values):
            return int.from_bytes(struct.pack("<8I", *values), "little")
        a = list(range(10, 18))
        b = list(range(20, 28))
        # Use GT7's actual encodings. Seed every lane so stale or aliased input is observable.
        cases = [
            ("c5f857c0", 0, {0: b}, [0] * 8),
            ("c4435518c801", 9, {5: a, 8: b}, a[:4] + b[:4]),
            ("c44150c6c0ff", 8, {5: a, 8: b}, [13, 13, 23, 23, 0, 0, 0, 0]),
            ("c462350ccc", 9, {9: a, 4: [3, 2, 0, 1, 3, 0, 1, 2]}, [13, 12, 10, 11, 17, 14, 15, 16]),
            ("c57b12d7", 10, {7: b}, [20, 21, 20, 21, 0, 0, 0, 0]),
            ("c4417e12db", 11, {11: b}, [20, 20, 22, 22, 24, 24, 26, 26]),
            ("c5c1c6ff03", 7, {7: a}, [12, 13, 12, 13, 0, 0, 0, 0]),
            ("c443350ccb42", 9, {9: a, 11: b}, [10, 21, 12, 13, 14, 15, 26, 17]),
        ]
        for index, (encoding, dest, sources, expected) in enumerate(cases):
            with self.subTest(encoding=encoding):
                pc = 0x1000 + index * 32
                code = bytes.fromhex(encoding)
                cpu.mem_write(pc, code)
                cpu.reg_write(x86.UC_X86_REG_YMM0 + dest, (1 << 256) - 1)
                for reg, words in sources.items():
                    cpu.reg_write(x86.UC_X86_REG_YMM0 + reg, lanes(words))
                cpu.emu_start(pc, pc + len(code), count=1)
                self.assertEqual(cpu.reg_read(x86.UC_X86_REG_YMM0 + dest), lanes(expected))
        for index, (op, expected) in enumerate([("c5f877", a[:4] + [0]*4), ("c5fc77", [0]*8)]):
            pc = 0x1800 + index * 16
            cpu.mem_write(pc, bytes.fromhex(op))
            cpu.reg_write(x86.UC_X86_REG_YMM15, lanes(a))
            cpu.emu_start(pc, pc + 3, count=1)
            self.assertEqual(cpu.reg_read(x86.UC_X86_REG_YMM15), lanes(expected))

    def test_native_broadcast_and_alignment(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x2000)
        cpu.hook_add(UC_HOOK_INSN_INVALID, WideMove().handle)
        cpu.mem_write(0x2000, bytes(range(32)))
        for i, (op, width, repeats) in enumerate([("c4e27d1800", 4, 8),
                                                 ("c4e2791800", 4, 4), ("c4e27d1900", 8, 4), ("c4e27d1a00", 16, 2)]):
            pc = 0x1000 + 16 * i
            cpu.mem_write(pc, bytes.fromhex(op))
            cpu.reg_write(UC_X86_REG_RAX, 0x2001)
            cpu.reg_write(UC_X86_REG_YMM0, (1 << 256) - 1)
            cpu.emu_start(pc, pc + 5, count=1)
            self.assertEqual(cpu.reg_read(UC_X86_REG_YMM0),
                             int.from_bytes(bytes(range(1, 1 + width)) * repeats, "little"))
        cpu.mem_write(0x1100, bytes.fromhex("c5fc2800"))
        cpu.reg_write(UC_X86_REG_RAX, 0x2000)
        cpu.emu_start(0x1100, 0x1104, count=1)
        self.assertEqual(cpu.reg_read(UC_X86_REG_YMM0), int.from_bytes(bytes(range(32)), "little"))
        cpu.reg_write(UC_X86_REG_RAX, 0x2001)
        with self.assertRaises(Exception):
            cpu.emu_start(0x1100, 0x1104, count=1)

    def test_wide_integer_move_alignment(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x2000)
        cpu.hook_add(UC_HOOK_INSN_INVALID, WideMove().handle)
        value = bytes(range(32))
        cpu.mem_write(0x2001, value)
        # Load from rdi using VMOVDQU and store to rax using VMOVDQA.
        cpu.mem_write(0x1000, bytes.fromhex("c5fe6f07 c5fd7f00"))
        cpu.reg_write(UC_X86_REG_RDI, 0x2001)
        cpu.reg_write(UC_X86_REG_RAX, 0x2040)
        cpu.emu_start(0x1000, 0x1008, count=4)
        self.assertEqual(cpu.mem_read(0x2040, 32), value)
        cpu.reg_write(UC_X86_REG_RAX, 0x2081)
        with self.assertRaises(Exception):
            cpu.emu_start(0x1004, 0x1008, count=2)
        self.assertEqual(cpu.mem_read(0x2080, 33), bytes(33))

    def test_recursive_mutex_and_semaphore(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x1000)
        pt = StaticPthreads()
        attr, mutex = 0x1000, 0x1008
        self.assertEqual(pt.attribute(cpu, attr, "attr_init", 0), 0)
        self.assertEqual(pt.attribute(cpu, attr, "attr_settype", 2), 0)
        self.assertEqual(pt.init_mutex(cpu, mutex, attr), 0)
        self.assertEqual(pt.attribute(cpu, attr, "attr_destroy", 0), 0)
        for _ in range(2):
            self.assertEqual(pt.call(cpu, mutex, 1, True), 0)
        self.assertEqual(pt.call(cpu, mutex, 1, False), 0)
        with self.assertRaises(RuntimeError):
            pt.call(cpu, mutex, 2, True, can_block=False)
        self.assertEqual(pt.call(cpu, mutex, 1, False), 0)
        self.assertEqual(pt.call(cpu, mutex, 2, True, can_block=False), 0)
        sem = Semaphore(0, 3, False)
        self.assertEqual(sem.take(2, 0, 0), 60)
        self.assertEqual(sem.take(2, 0, 0, poll=True), 16)
        results = []
        waiter = threading.Thread(target=lambda: results.append(sem.take(2, 1, 2)))
        waiter.start()
        self.assertEqual(sem.signal(4), 22)
        self.assertEqual(sem.signal(2), 0)
        waiter.join(3)
        self.assertEqual(results, [0])
        self.assertEqual(sem.take(1, 0, 0, poll=True), 16)

    def test_direct_memory_cross_process_metal(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x4000, PAGE)
        mem = DirectMemory(cpu, 4 * PAGE)
        try:
            self.assertEqual(mem.allocate(PAGE, 4 * PAGE, PAGE, PAGE, 3, 0x4000), 0)
            offset, = struct.unpack("<Q", cpu.mem_read(0x4000, 8))
            self.assertEqual(offset, PAGE)
            self.assertEqual(mem.reserve(0x4010, 3 * PAGE, 0, PAGE), 0)
            base, = struct.unpack("<Q", cpu.mem_read(0x4010, 8))
            addr = base + PAGE
            batch = struct.Struct("<QQQBBhi")
            cpu.mem_write(0x4080, batch.pack(addr, offset, PAGE, 0x33, 3, 0, 0) +
                          batch.pack(base, 0, 0, 0x33, 3, 0, 0))
            self.assertEqual(mem.batch_map(0x4080, 2, 0x4008), 22)
            self.assertEqual(cpu.mem_read(0x4008, 4), struct.pack("<I", 1))
            self.assertEqual(mem.map(0x4010, PAGE, 3, 0x10, offset, PAGE), 16)
            cpu.reg_write(UC_X86_REG_RDI, addr)
            # mov dword [rdi],0x12345678; mov eax,[rdi+4]
            cpu.mem_write(0x4200, bytes.fromhex("c70778563412 8b4704"))
            cpu.emu_start(0x4200, 0x4206, count=2)
            with tempfile.TemporaryDirectory() as work:
                helper = Path(work) / "metal-label"
                subprocess.run(["xcrun", "clang++", "-arch", "arm64", "-fobjc-arc",
                                Path(__file__).with_name("native_cpu_shared_metal.mm"),
                                "-framework", "Metal", "-framework", "Foundation", "-o", helper],
                               check=True, timeout=30)
                subprocess.run(["/usr/bin/arch", "-arm64", helper, mem.backing.name],
                               check=True, timeout=15, env={**os.environ, "MTL_DEBUG_LAYER": "1"})
            cpu.emu_start(0x4206, 0x4209, count=2)
            self.assertEqual(cpu.reg_read(UC_X86_REG_RAX), 0x2a2a2a2a)
        finally:
            mem.close()

    def test_tls_is_thread_local_and_preserves_template(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x4000, PAGE)
        cpu.mem_write(0x4010, b"mainlib")
        templates = [TlsImage(0x4010, 4, 23, 16), None, TlsImage(0x4014, 3, 15, 32)]
        first = ThreadLocals(cpu, templates, 0x10000)
        other = ThreadLocals(cpu, templates, 0x20000)
        self.assertEqual(cpu.mem_read(first.tcb - 32, 6), b"main\0\0")
        cpu.mem_write(0x4020, struct.pack("<QQ", 3, 0))
        a, b = (t.resolve(cpu, 0x4020) for t in (first, other))
        self.assertEqual(a % 32, 0)
        cpu.mem_write(a, b"new")
        self.assertEqual(cpu.mem_read(b, 15), b"lib" + bytes(12))
        cpu.mem_write(0x4020, struct.pack("<QQ", 3, 15))
        with self.assertRaises(ValueError):
            first.resolve(cpu, 0x4020)

    def test_pthread_exit_calls_guest_destructors(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x4000, PAGE)
        exports = {}
        kernel = KernelImports(cpu, 0x10000, exports)
        kernel.install()
        # inc byte [rip+...]; ret, then a key destructor that stores its argument.
        cpu.mem_write(0x4000, bytes.fromhex("fe05fa000000 c3"))
        cpu.mem_write(0x4020, bytes.fromhex("48893de1000000 c3"))
        kernel.callbacks["thread_dtor"] = 0x4000
        self.assertEqual(kernel.key_create(0x4080, 0x4020, 0), 0)
        key, = struct.unpack("<I", cpu.mem_read(0x4080, 4))
        self.assertEqual(kernel.set_specific(key, 0x9876, 0), 0)
        cpu.reg_write(UC_X86_REG_RSP, 0x7ff8)
        cpu.reg_write(UC_X86_REG_RDI, 42)
        cpu.emu_start(exports["FJrT5LuUBAU", ("libkernel", 1), "libkernel"], 0, count=20)
        self.assertEqual(kernel.exit_status, 42)
        self.assertEqual(cpu.mem_read(0x4100, 1), b"\1")
        self.assertEqual(cpu.mem_read(0x4108, 8), struct.pack("<Q", 0x9876))
        self.assertEqual(kernel.get_specific(key, 0, 0), 0)

    def test_condition_wait_signal_and_broadcast(self):
        cpu = Uc(UC_ARCH_X86, UC_MODE_64)
        cpu.mem_map(0x1000, 0x1000)
        pthreads = StaticPthreads()
        condition, mutex = 0x1010, 0x1020
        self.assertEqual(pthreads.condition(cpu, condition, "broadcast"), 0)
        resumed = []
        ready = [threading.Event() for _ in range(3)]
        first = threading.Event()

        def waiter(i):
            if pthreads.call(cpu, mutex, i, True) != 0:
                return
            ready[i].set()
            result = pthreads.condition(cpu, condition, "wait", mutex=mutex, thread=i)
            resumed.append((result, pthreads.call(cpu, mutex, i, False)))
            first.set()

        peers = [threading.Thread(target=waiter, args=(i,), daemon=True) for i in range(3)]
        for event, peer in zip(ready, peers):
            peer.start()
            self.assertTrue(event.wait(2))
        # Taking the mutex proves the last waiter has registered and released it.
        self.assertEqual(pthreads.call(cpu, mutex, 4, True), 0)
        self.assertEqual(pthreads.condition(cpu, condition, "signal"), 0)
        self.assertFalse(first.wait(0.02))
        self.assertEqual(pthreads.call(cpu, mutex, 4, False), 0)
        self.assertTrue(first.wait(2))
        self.assertEqual(pthreads.call(cpu, mutex, 4, True), 0)
        self.assertEqual(resumed, [(0, 0)])
        self.assertEqual(pthreads.condition(cpu, condition, "wait", mutex=mutex, thread=5), 1)
        self.assertEqual(pthreads.condition(cpu, condition, "broadcast"), 0)
        self.assertEqual(pthreads.call(cpu, mutex, 4, False), 0)
        for peer in peers:
            peer.join(2)
            self.assertFalse(peer.is_alive())
        self.assertEqual(resumed, [(0, 0)] * 3)
        cpu.mem_write(condition, (1).to_bytes(8, "little"))
        self.assertEqual(pthreads.condition(cpu, condition, "signal"), 22)
        self.assertEqual(pthreads.condition(cpu, 0x2000, "broadcast"), 14)


if __name__ == "__main__":
    unittest.main()
