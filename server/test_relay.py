"""Check a relay from the outside: python3 server/test_relay.py COMMAND... (it must print the invite)."""
import socket
import struct
import subprocess
import sys
import time

HEADER = struct.Struct("!4s16sBBHH")


def main(command):
    relay = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        host, port, code = relay.stdout.readline().strip().split("=", 1)[1].split(":")
        where, code = (host, int(port)), bytes.fromhex(code)

        def packet(sender, target=0, sport=0, dport=0, body=b"", key=code, magic=b"AGL1"):
            return HEADER.pack(magic, key, sender, target, sport, dport) + body

        def seat(number, join=True):
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.bind((host if host.startswith("127.") else "", 0))
            s.settimeout(1)
            if join:
                s.sendto(packet(number), where)
                assert s.recv(2000) == packet(number)
            return s

        def silent(s, data, reader=None):
            s.sendto(data, where)
            (reader or s).settimeout(.2)
            try:
                raise AssertionError((reader or s).recv(2000))
            except TimeoutError:
                (reader or s).settimeout(1)

        one, two, three = seat(1), seat(2), seat(3)
        stranger = seat(0, join=False)
        ask = packet(0, magic=b"AGP1")
        stranger.sendto(ask, where)
        assert stranger.recv(2000) == ask + b"\0\7"      # seats 1 to 3, and asking takes none
        stranger.sendto(ask, where)
        assert stranger.recv(2000) == ask + b"\0\7"
        silent(stranger, packet(0, key=b"x" * 16, magic=b"AGP1"))
        silent(stranger, packet(1))                       # taken
        silent(stranger, packet(5, key=b"x" * 16))        # wrong invite
        silent(stranger, packet(17))
        silent(stranger, packet(4)[:9])
        silent(stranger, packet(4, 1, 9, 9, b"no seat"), one)
        silent(one, packet(4))                            # one seat each
        hello = packet(1, 2, 3658, 3658, b"hello")
        one.sendto(hello, where)
        assert two.recv(2000) == hello
        silent(one, packet(1, 2, 3658, 3658, bytes(1401)), two)
        full = packet(1, 2, 3658, 3658, bytes(1400))
        one.sendto(full, where)
        assert two.recv(2000) == full
        everyone = packet(1, 255, 15353, 15353, b"all")
        one.sendto(everyone, where)
        assert two.recv(2000) == three.recv(2000) == everyone

        def stream(sender, target=0, sport=20124, key=code, magic=b"AGT1"):
            s = socket.create_connection(where, 2)
            intro = packet(sender, target, sport, 20124 if target else 0, key=key, magic=magic)
            s.sendall(intro)
            return s, intro

        def read(s, count):
            data = b""
            while len(data) < count:
                part = s.recv(count - len(data))
                assert part, f"closed after {len(data)} of {count}"
                data += part
            return data

        def closed(s):
            try:
                assert s.recv(1) == b""
            except ConnectionResetError:
                pass

        listener, intro = stream(1)
        assert read(listener, 26) == intro
        for args in ((1,), (1, 1), (9, 1), (2, 3), (2, 1, 20124, b"b" * 16), (2, 1, 0), (2, 1, 20124, code, b"AGL1")):
            closed(stream(*args)[0])
        guest, request = stream(2, 1)
        assert read(guest, 26) == read(listener, 26) == request
        # Both directions at once, larger than any buffer on the way.
        import threading
        a, b = (bytes([k]) * 3_000_000 for k in (1, 2))
        senders = [threading.Thread(target=s.sendall, args=(d,)) for s, d in ((guest, a), (listener, b))]
        got = {}
        readers = [threading.Thread(target=lambda s=s, k=k: got.update({k: read(s, 3_000_000)})) for s, k in ((listener, "a"), (guest, "b"))]
        for t in senders + readers:
            t.start()
        for t in senders + readers:
            t.join(20)
        assert got == {"a": a, "b": b}
        guest.sendall(b"last")
        guest.shutdown(socket.SHUT_WR)
        assert read(listener, 4) == b"last"
        closed(listener)
        listener.sendall(b"reply after close")
        assert read(guest, 17) == b"reply after close"
        listener.close()
        closed(guest)
        again, intro = stream(1)                          # the same port can be offered again
        assert read(again, 26) == intro
        silent_start = socket.create_connection(where, 2)
        silent_start.settimeout(5)
        closed(silent_start)                              # says nothing for three seconds
        for _ in range(9):                                # keep two seats, let the host's expire
            for s, number in ((two, 2), (three, 3)):
                s.sendto(packet(number), where)
            time.sleep(1.5)
        again.settimeout(4)
        closed(again)
        late, _ = stream(2, 1)
        closed(late)
        one2 = seat(1)
        for s in (one2, two, three):
            s.sendto(packet(1 if s is one2 else 2 if s is two else 3), where)
        print("relay checks passed")
    finally:
        relay.terminate()
        relay.wait(5)


if __name__ == "__main__":
    main(sys.argv[1:])
