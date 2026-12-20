import asyncio
import time
import unittest
from lan import HEADER, MAGIC, STREAM, Room, Streams, private


class Routing(unittest.TestCase):
    def setUp(self):
        self.room = Room(b"a" * 16)
        self.a, self.b = ("127.0.0.1", 4010), ("127.0.0.1", 4011)
        self.join = HEADER.pack(MAGIC, self.room.code, 1, 0, 0, 0)
        self.data = HEADER.pack(MAGIC, self.room.code, 1, 2, 3658, 3658) + b"hello"

    def test_isolation(self):
        for invalid in (self.join[:5], self.join + b"x", self.join.replace(b"a", b"b"), self.data):
            self.assertFalse(self.room.route(invalid, self.a, 0))
        self.assertFalse(self.room.route(self.join, ("8.8.8.8", 100), 0))
        self.assertFalse(private("0.0.0.0"))
        self.assertTrue(private("100.64.0.1"))
        self.assertTrue(self.room.route(self.join, self.a, 1))
        self.assertFalse(self.room.route(self.join, self.b, 2))
        self.assertFalse(self.room.route(self.data, self.a, 3))
        self.assertTrue(self.room.route(self.join, self.b, 16))

    def test_forward(self):
        self.room.route(self.join, self.a, 0)
        join2 = HEADER.pack(MAGIC, self.room.code, 2, 0, 0, 0)
        self.assertFalse(self.room.route(join2, self.a, 0))
        self.room.route(join2, self.b, 0)
        self.assertFalse(self.room.route(self.data, self.b, 1))
        self.assertFalse(self.room.route(self.data + bytes(1400), self.a, 1))
        self.assertEqual(self.room.route(self.data, self.a, 1), (self.b,))
        broadcast = HEADER.pack(MAGIC, self.room.code, 1, 255, 123, 123)
        self.assertEqual(self.room.route(broadcast, self.a, 1), (self.b,))
        for _ in range(510):
            self.room.route(self.data, self.a, 1)
        self.assertFalse(self.room.route(self.data, self.a, 1))
        self.assertTrue(self.room.route(self.data, self.a, 2))
        self.assertFalse(self.room.route(self.data, self.a, 16))


class SessionStreams(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.room = Room(b"a" * 16)
        self.streams = Streams(self.room)
        self.server = await asyncio.start_server(self.streams.client, "127.0.0.1", 0)
        self.addAsyncCleanup(self.server.wait_closed)
        self.addCleanup(self.server.close)
        for seat in (1, 2):
            self.room.route(HEADER.pack(MAGIC, self.room.code, seat, 0, 0, 0),
                            ("127.0.0.1", 4000 + seat), time.monotonic())

    async def open(self, seat, target=0, code=None):
        reader, writer = await asyncio.open_connection(*self.server.sockets[0].getsockname())
        self.addCleanup(writer.close)
        packet = HEADER.pack(STREAM, code or self.room.code, seat, target, 20124, 20124 if target else 0)
        writer.write(packet)
        return reader, writer, packet

    async def test_only_active_seats_can_pair(self):
        host, _, intro = await self.open(1)
        self.assertEqual(await asyncio.wait_for(host.readexactly(HEADER.size), 2), intro)
        for args in [(1,), (1, 1), (3, 1), (2, 1, b"b" * 16)]:
            other, _, _ = await self.open(*args)
            self.assertEqual(await asyncio.wait_for(other.read(1), 2), b"")
        guest, writer, request = await self.open(2, 1)
        self.assertEqual(await asyncio.wait_for(guest.readexactly(HEADER.size), 2), request)
        self.assertEqual(await asyncio.wait_for(host.readexactly(HEADER.size), 2), request)
        writer.write(b"race")
        self.assertEqual(await asyncio.wait_for(host.readexactly(4), 2), b"race")
        self.assertFalse(self.streams.waiting)

    async def test_expired_seat_cannot_be_reused_by_old_listener(self):
        host, _, intro = await self.open(1)
        self.assertEqual(await asyncio.wait_for(host.readexactly(HEADER.size), 2), intro)
        self.room.members[1][1] -= 20
        self.room.route(HEADER.pack(MAGIC, self.room.code, 1, 0, 0, 0),
                        ("127.0.0.1", 5001), time.monotonic())
        guest, _, _ = await self.open(2, 1)
        self.assertEqual(await asyncio.wait_for(guest.read(1), 2), b"")
        self.assertEqual(await asyncio.wait_for(host.read(1), 2), b"")


if __name__ == "__main__":
    unittest.main()
