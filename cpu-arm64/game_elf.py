#!/usr/bin/env python3
"""Make the `elf` folder that armGT reads, from the executables in a player's own decrypted dump.

    game_elf.py GAME/elf

A decrypted dump usually keeps its code in Sony's SELF container. This copies the parts back into plain ELF files. It has no
keys: a file with encrypted or compressed parts is refused. The game's own files are only read, and an `elf` folder that
the player made is used as it is.
"""
import errno
import json
import os
import shutil
import struct
import sys
from pathlib import Path

ELF, SELF = b"\x7fELF", b"\x4f\x15\x3d\x1d"
ENCRYPTED, COMPRESSED, HAS_HEADER = 0x2, 0x8, 0x800  # SELF segment flags; the header's number is in bits 20-31
SCE_VERSION = 0x6FFFFF01  # Its bytes follow the SELF instead of being one of its segments.
MARKER, WORK = ".armgt-converted.json", ".armgt-new"
LIMIT = 1 << 30


class Unusable(ValueError):
    """The dump has to be made again, in contrast to a damaged file."""


def unwrap(data, name):
    """The plain ELF inside an unencrypted SELF. An ELF is returned unchanged."""
    if data[:4] == ELF:
        return data
    if data[:4] != SELF:
        raise Unusable(f"{name} is encrypted or damaged. armGT needs a decrypted dump of your game and can’t decrypt it.")
    damaged = ValueError(f"{name} is damaged or incomplete. Copy it from your dump again.")
    try:
        length, count = struct.unpack_from("<QH", data, 16)
        parts = [struct.unpack_from("<QQQQ", data, 32 + i * 32) for i in range(count)]
        start = 32 + count * 32
        table, = struct.unpack_from("<Q", data, start + 32)
        size, number = struct.unpack_from("<HH", data, start + 54)
        if data[start:start + 4] != ELF or table != 64 or size != 56 or not number:
            raise damaged
        headers = [struct.unpack_from("<IIQQQQQQ", data, start + table + i * size) for i in range(number)]
    except struct.error:
        raise damaged from None
    if any(flags & (ENCRYPTED | COMPRESSED) for flags, *_ in parts):
        raise Unusable(f"{name} is still encrypted. armGT needs a decrypted dump of your game and can’t decrypt it.")
    ranges = [(h[2], h[2] + h[5]) for h in headers]  # file offset, file size
    top = table + size * number
    total = max(top, *(end for _, end in ranges))
    if total > LIMIT:
        raise damaged
    out = bytearray(total)
    out[:top] = data[start:start + top]
    filled = [(0, top)]

    def put(index, offset, amount):
        low, high = ranges[index]
        if amount != high - low or offset + amount > len(data):
            raise damaged
        # The first part holds the ELF header again.
        out[low:high] = data[offset:offset + amount]
        filled.append((low, high))

    for flags, offset, stored, _ in parts:
        if flags & HAS_HEADER:
            index = flags >> 20 & 0xFFF
            if index >= number:
                raise damaged
            put(index, offset, stored)
    for index, header in enumerate(headers):
        low, high = ranges[index]
        if low == high or any(a <= low and high <= b for a, b in filled):
            continue
        if header[0] != SCE_VERSION:
            raise damaged
        put(index, length, high - low)
    return bytes(out)


def sources(game):
    """Relative names of the code to convert, and which of them the game can do without."""
    def modules(folder):
        # Drives formatted as exFAT keep Mac metadata in files named ._something.
        return sorted(p for p in folder.glob("*.prx") if p.is_file() and not p.name.startswith("."))
    needed = [p.relative_to(game).as_posix() for p in (game / "eboot.bin", *modules(game / "sce_module"))]
    return needed, [p.name for p in modules(game)]  # such as the wheel driver


def stamp(path):
    info = path.stat()
    return [info.st_size, int(info.st_mtime)]


def read_marker(elf):
    try:
        made = json.loads((elf / MARKER).read_text())["files"]
        # These names are replaced or removed later, so only accept the ones this script can write.
        return {n: v for n, v in made.items() if Path(n).suffix in (".bin", ".prx") and n in (Path(n).name, "sce_module/" + Path(n).name)}
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def prepare(elf, say=lambda text: None):
    """Make or refresh `elf` from the game folder around it. Does nothing if the player supplied it."""
    game, made = elf.parent, read_marker(elf)
    if made is None and (elf / "eboot.bin").exists():
        return False
    if not (game / "eboot.bin").is_file() or not (game / "sce_module").is_dir():
        if made and (elf / "eboot.bin").is_file():
            return False  # The originals are gone, but what was made from them still works.
        raise ValueError("The game folder needs eboot.bin and sce_module from a decrypted dump of your game.")
    needed, optional = sources(game)
    if len(needed) < 2:
        raise ValueError("The sce_module folder has no .prx files. Copy it from your dump again.")
    now = {name: stamp(game / name) for name in needed + optional}
    # A skipped optional file is listed, too, so that it isn't tried again.
    if made == now and all((elf / name).is_file() for name in needed):
        return False
    taken = [name for name in now if (elf / name).exists() and name not in (made or {})]
    if taken:
        raise ValueError(f"The elf folder already has {taken[0]} but is incomplete. Move the elf folder away and try again.")

    say("Converting the game’s code files…")
    new, work, ready = not elf.exists(), elf / WORK, []
    try:
        elf.mkdir(exist_ok=True)
        shutil.rmtree(work, ignore_errors=True)
        (work / "sce_module").mkdir(parents=True)
        for name in now:
            try:
                plain = unwrap((game / name).read_bytes(), name)
            except ValueError as error:
                if name in needed:
                    raise
                print(f"Skipped an optional file. {error}", file=sys.stderr)
                continue
            (work / name).write_bytes(plain)
            ready.append(name)
        # Until the marker lists every file again, an interruption means converting again.
        marker = work / MARKER
        marker.write_text(json.dumps({"files": {**{name: None for name in now}, **{name: None for name in made or {}}}}))
        os.replace(marker, elf / MARKER)
        (elf / "sce_module").mkdir(exist_ok=True)
        for name in set(made or {}) - set(ready):
            (elf / name).unlink(missing_ok=True)
        for name in ready:
            os.replace(work / name, elf / name)
        marker.write_text(json.dumps({"files": now}))
        os.replace(marker, elf / MARKER)
    except OSError as error:
        if error.errno == errno.ENOSPC:
            raise ValueError("The drive with the game is full. The converted code files need about 110 MB.") from None
        if error.errno in (errno.EACCES, errno.EPERM, errno.EROFS) and str(elf) in str(error.filename):
            raise ValueError("armGT can’t write to the game folder. It needs to add an elf folder with about 110 MB there.") from None
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
        if new:
            try:
                elf.rmdir()  # Only if nothing was made.
            except OSError:
                pass
    return True


def check(elf):
    """The converted or supplied files can be read."""
    for source in (elf / "eboot.bin", *sorted((elf / "sce_module").glob("*.prx"))):
        with source.open("rb") as f:
            start = f.read(4)
        if start == SELF:
            raise ValueError(f"{source.name} in the elf folder isn’t converted yet. Move the elf folder away, and armGT will make a new one from eboot.bin and sce_module in the game folder.")
        if start != ELF:
            raise ValueError(f"{source.name} in the elf folder isn’t a decrypted ELF file. armGT can’t decrypt game files.")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    elf = Path(sys.argv[1]).resolve()
    try:
        prepare(elf, lambda text: print(text, flush=True))
        check(elf)
    except (ValueError, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
