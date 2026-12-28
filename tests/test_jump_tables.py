"""Finding switch targets in x86 code. No game files needed."""
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'cpu-arm64'))
try:
    import capstone  # noqa: F401
except ImportError:
    raise SystemExit(77)
from jump_tables import enclosing, switch_targets

CODE, TABLE = 0x10000, 0x20000


def function(near, scheduled):
    """lea r15, [rip+table]; <filler>; movsxd rcx, [r15+rcx*4]; add rcx, r15; <movzx>; jmp rcx; 3 cases"""
    lea = b'\x4c\x8d\x3d' + struct.pack('<i', TABLE - CODE - 7)
    filler = b'' if near else b'\x48\xff\xc0' * 40 + b'\xeb\x00'  # inc rax ... jmp to the next instruction
    head = lea + filler + b'\x49\x63\x0c\x8f' + b'\x4c\x01\xf9' + (b'\x0f\xb6\xd0' if scheduled else b'') + b'\xff\xe1'
    cases = [CODE + len(head) + i * 5 for i in range(3)]
    return head + b'\xb8\x01\x00\x00\x00' * 3 + b'\xc3', cases


def find(code, table):
    return switch_targets(code, CODE, [(CODE, code), (TABLE, table)], CODE, CODE + len(code))


class JumpTables(unittest.TestCase):
    def test_every_layout(self):
        for near in (True, False):
            for scheduled in (True, False):
                with self.subTest(near=near, scheduled=scheduled):
                    code, cases = function(near, scheduled)
                    # The word after the table points outside the function.
                    table = struct.pack('<4i', *(c - TABLE for c in cases), 0x7000)
                    self.assertEqual(list(find(code, table).values()), [cases])

    def test_stops_inside_an_instruction(self):
        code, cases = function(True, True)
        table = struct.pack('<3i', cases[0] - TABLE, cases[1] + 1 - TABLE, cases[2] - TABLE)
        self.assertEqual(list(find(code, table).values()), [cases[:1]])

    def test_unclear_jump_gets_every_table(self):
        code, cases = function(False, True)
        other = b'\x4c\x8d\x3d' + struct.pack('<i', 0x9000)
        code = code[:-1] + other + b'\xc3'
        table = struct.pack('<3i', *(c - TABLE for c in cases))
        self.assertEqual(list(find(code, table).values()), [cases])

    def test_changed_register(self):
        # mov rcx, rax between the add and the jump: any table in the function may be meant
        code, cases = function(True, False)
        code = code.replace(b'\xff\xe1', b'\x48\x89\xc1\xff\xe1')
        cases = [c + 3 for c in cases]
        table = struct.pack('<3i', *(c - TABLE for c in cases))
        self.assertEqual(list(find(code, table).values()), [cases])

    def test_plain_tail_call(self):
        self.assertEqual(find(b'\x48\x8d\x05' + struct.pack('<i', TABLE - CODE - 7) + b'\xff\xe0', bytes(16)), {})

    def test_enclosing(self):
        self.assertEqual(enclosing([10, 20], 15, 30), (10, 20))
        self.assertEqual(enclosing([10, 20], 20, 30), (20, 30))
        self.assertEqual(enclosing([10, 20], 5, 30), (5, 10))


if __name__ == '__main__':
    unittest.main()
