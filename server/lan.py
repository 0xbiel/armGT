"""One private armGT virtual LAN per process. Use only on a trusted LAN or VPN."""
import argparse
import ipaddress
import secrets
import asyncio
import struct
import time

HEADER = struct.Struct("!4s16sBBHH")
MAGIC = b"AGL1"
PROBE = b"AGP1"  # asks which seats are taken, without taking one
MAX_BYTES = HEADER.size + 1400
LEASE = 15
NETWORKS = tuple(map(ipaddress.IPv4Network, (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10"
)))


def private(address):
    ip = ipaddress.IPv4Address(address)
    return any(ip in net for net in NETWORKS)


class Room:
    def __init__(self, code):
        self.code = code
        self.members = {}

    def probe(self, packet, endpoint, now):
        if len(packet) != HEADER.size or packet[:4] != PROBE or not private(endpoint[0]):
            return None
        if not secrets.compare_digest(packet[4:20], self.code):
            return None
        taken = sum(1 << slot - 1 for slot, m in self.members.items() if now - m[1] < LEASE)
        return packet + taken.to_bytes(2, "big")

    def route(self, packet, endpoint, now):
        if not HEADER.size <= len(packet) <= MAX_BYTES or not private(endpoint[0]):
            return ()
        magic, code, sender, target, sport, dport = HEADER.unpack_from(packet)
        if magic != MAGIC or not secrets.compare_digest(code, self.code) or not 1 <= sender <= 16:
            return ()
        for slot, member in list(self.members.items()):
            if now - member[1] >= LEASE:
                del self.members[slot]
        member = self.members.get(sender)
        if member and member[0] != endpoint:
            return ()
        if not target:
            # Empty registration is the only way to acquire or renew a slot.
            if sport or dport or len(packet) != HEADER.size:
                return ()
            if not member:
                if any(m[0] == endpoint for m in self.members.values()):
                    return ()
                member = [endpoint, now, now, 0]
                self.members[sender] = member
            member[1] = now
            return (endpoint,)
        if not member or not sport or not dport:
            return ()
        if now - member[2] >= 1:
            member[2:] = [now, 0]
        member[3] += 1
        if member[3] > 512:
            return ()
        if target == 255:
            return tuple(m[0] for slot, m in self.members.items() if slot != sender)
        return (self.members[target][0],) if target in self.members else ()


class DatagramRelay(asyncio.DatagramProtocol):
    def __init__(self, room):
        self.room = room

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, packet, endpoint):
        if answer := self.room.probe(packet, endpoint, time.monotonic()):
            self.transport.sendto(answer, endpoint)
            return
        for recipient in self.room.route(packet, endpoint, time.monotonic()):
            self.transport.sendto(packet, recipient)


# Both sides open outbound connections to this relay. A listening slot
# offers one stream at a time, replenished by the runtime after accept().
# No guest-supplied address is ever used for a host connect or bind.
STREAM = b"AGT1"


class Streams:
    def __init__(self, room):
        self.room = room
        self.waiting = {}
        self.count = 0

    def active(self, seat, member):
        return (member is not None and self.room.members.get(seat) is member
                and time.monotonic() - member[1] < LEASE)

    async def copy(self, reader, writer, live):
        while live():
            try:
                data = await asyncio.wait_for(reader.read(32768), 2)
            except asyncio.TimeoutError:
                continue
            if not live():
                return
            if not data:
                if writer.can_write_eof():
                    writer.write_eof()
                return
            writer.write(data)
            await asyncio.wait_for(writer.drain(), 5)

    async def client(self, reader, writer):
        self.count += 1
        offer = None
        try:
            ip = writer.get_extra_info("peername")[0]
            if self.count > 128 or not private(ip):
                return
            intro = await asyncio.wait_for(reader.readexactly(HEADER.size), 3)
            magic, code, seat, target, sport, dport = HEADER.unpack(intro)
            member = self.room.members.get(seat)
            if (magic != STREAM or not secrets.compare_digest(code, self.room.code)
                    or not self.active(seat, member) or member[0][0] != ip or not sport):
                return
            if not target:
                key = (seat, sport)
                if dport or key in self.waiting or len(self.waiting) >= 64:
                    return
                offer = (reader, writer, member, asyncio.Event())
                self.waiting[key] = offer
                writer.write(intro)
                while self.waiting.get(key) is offer:
                    if not self.active(seat, member) or reader.at_eof() or writer.is_closing():
                        return
                    try:
                        await asyncio.wait_for(offer[3].wait(), 0.25)
                    except asyncio.TimeoutError:
                        pass
                return

            peer = self.waiting.get((target, dport))
            if (not peer or target == seat or not self.active(target, peer[2])
                    or peer[0].at_eof() or peer[1].is_closing()):
                return
            del self.waiting[target, dport]
            peer[3].set()

            def live():
                return self.active(seat, member) and self.active(target, peer[2])

            tasks = []
            try:
                peer[1].write(intro)
                writer.write(intro)
                tasks = [asyncio.create_task(self.copy(reader, peer[1], live)),
                         asyncio.create_task(self.copy(peer[0], writer, live))]
                await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    task.cancel()
                peer[1].close()
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.TimeoutError, OSError):
            pass
        finally:
            self.count -= 1
            if offer:
                if self.waiting.get(key) is offer:
                    del self.waiting[key]
                else:
                    # A connector owns the socket even if this task was
                    # cancelled before it could observe the handoff.
                    writer = None
            if writer:
                writer.close()


async def serve(host, port, room):
    loop = asyncio.get_running_loop()
    udp, _ = await loop.create_datagram_endpoint(lambda: DatagramRelay(room), local_addr=(host, port))
    try:
        _, port = udp.get_extra_info("sockname")
        async with await asyncio.start_server(Streams(room).client, host, port) as server:
            print(f"ARMGT_LAN={host}:{port}:{room.code.hex()}", flush=True)
            await server.serve_forever()
    finally:
        udp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7891)
    args = parser.parse_args()
    try:
        allowed = private(args.bind)
    except ipaddress.AddressValueError:
        allowed = False
    if not allowed or (args.port != 0 and not 1024 <= args.port <= 65535):
        parser.error("Choose a private LAN, VPN or loopback IPv4 address and a UDP port.")
    room = Room(secrets.token_bytes(16))
    try:
        asyncio.run(serve(args.bind, args.port, room))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
