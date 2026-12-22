"""Pass a compiled tests/test_aot_lan.cpp binary, then optionally the command of another relay."""
import os
import subprocess as sp
import sys
from pathlib import Path


def main(binary, *relay_command):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARMGT_LAN")}
    sp.run([binary, "0"], env=env, check=True, timeout=5)
    for invalid in ("8.8.8.8:7891:" + "ab"*16, "127.0.0.1:7891:abc"):
        sp.run([binary, "0"], env=dict(env, ARMGT_LAN=invalid, ARMGT_LAN_SLOT="1"), check=True, timeout=5)
    jobs = []
    try:
        relay = sp.Popen(relay_command or [sys.executable, "-B", Path(__file__).with_name("lan.py"), "--port", "0"], stdout=sp.PIPE, text=True)
        jobs.append(relay)
        spec = relay.stdout.readline().strip().split("=", 1)[1]
        for slot in ("1", "2"):
            guest = sp.Popen([binary, slot], env=dict(env, ARMGT_LAN=spec, ARMGT_LAN_SLOT="auto" if slot == "2" else slot,
                             ARMGT_USER_NAME="Driver One" if slot == "1" else "0123456789abcdef"),
                             stdin=sp.PIPE, stdout=sp.PIPE, text=True)
            jobs.append(guest)
            if guest.stdout.readline() != "ready\n":
                raise RuntimeError(f"guest {slot} failed to bind")
        # A third runtime cannot take an occupied seat. It gives up after eight seconds, long
        # after the other two are done.
        third = sp.Popen([binary, "0"], env=dict(env, ARMGT_LAN=spec, ARMGT_LAN_SLOT="1"))
        jobs[1].stdin.write("s\n")
        jobs[1].stdin.flush()
        for guest in jobs[1:]:
            print(guest.communicate(timeout=5)[0], end="")
            if guest.returncode:
                raise RuntimeError("guest transport failed")
        if third.wait(timeout=12):
            raise RuntimeError("an occupied seat was reused")
    finally:
        for job in reversed(jobs + ([third] if "third" in locals() else [])):
            if job.poll() is None:
                job.terminate()
            job.wait(timeout=3)


if __name__ == "__main__":
    main(*sys.argv[1:])
