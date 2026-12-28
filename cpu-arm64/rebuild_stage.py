#!/usr/bin/env python3
"""Build a native stage from the player's own game files, for the launcher's Build and Rebuild Stage buttons.

    rebuild_stage.py ELF_FOLDER NEW_STAGE --compiler armgt-recompile --runtime runtime.a --font fonts.o --build N
                     [--old OLD_STAGE]

ELF_FOLDER is `elf` in the game folder. If it's missing, it is made from the game's own eboot.bin and modules, see game_elf.py.
An old stage is only read, to check that ELF_FOLDER is the game it was built from. NEW_STAGE appears only when it is complete. Prints "PROGRESS <0-1000> <text>" lines,
and "ERROR <text>" before a failed exit. SIGINT or SIGTERM cancels and removes everything it wrote.
"""
import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for folder in (HERE / "lib", HERE.parent, HERE.parent / "scripts"):  # launcher, then source tree
    if folder.is_dir():
        sys.path.append(str(folder))

NEEDED = 5 << 30  # temporary objects and the finished stage
WORK = ".armgt-stage-build-"
# Share of the time, measured on an M3 Pro. Discovery reports no counts.
PHASES = (("Native objects for module 1", 80, 430), ("Native objects", 430, 520), ("Vector objects", 520, 940))


def say(value, text):
    print(f"PROGRESS {value} {text}", flush=True)


def report(phase, count, total):
    for name, low, high in PHASES:
        if phase == name or (phase.startswith(name) and not phase.startswith(PHASES[0][0])):
            if count == total or count % 20 == 0:
                say(low + (high - low) * count // max(1, total), "Translating the game's code…")
            return


def workers():
    """Leave two cores free, and about 1.5 GB of memory for each worker."""
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (3 << 29)
    return max(1, min((os.cpu_count() or 4) - 2, memory))


def check(old, elf, new):
    """Everything that can be known before spending minutes on it."""
    import game_elf
    game_elf.check_version(elf)
    if new.exists() or new.is_symlink():
        raise ValueError(f"{new.name} already exists.")
    if not os.access(new.parent, os.W_OK):
        raise ValueError("The folder for the new stage can’t be written to.")
    if shutil.disk_usage(new.parent).free < NEEDED:
        raise ValueError("Not enough free space for the new stage. About 5 GB is needed.")
    if subprocess.run(["/usr/bin/xcrun", "--find", "clang++"], capture_output=True).returncode:
        raise ValueError("Install Apple’s command line tools first: run xcode-select --install in Terminal.")
    import armgt_runtime_update as runtime
    if not runtime.FREETYPE.is_file():
        raise ValueError("Install FreeType first: run brew install freetype in Terminal.")
    game_elf.prepare(elf, lambda text: say(5, text))
    if not any((elf / "sce_module").glob("*.prx")):
        raise ValueError("The elf folder needs eboot.bin and sce_module with the game’s .prx files.")
    game_elf.check(elf)
    if not old:
        return
    if not (old / "armgt-game").is_file() or not (old / "image-1-0.bin").is_file():
        raise ValueError("The current stage is incomplete.")
    from elf_image import Image
    segment = re.search(r'\{(\d+),(\d+),\d+,"image-1-0\.bin"\}', (old / "runtime/aot_image.inc").read_text())
    if not segment:
        raise ValueError("The current stage’s layout isn’t recognized.")
    start, size = map(int, segment.groups())
    base = 0x10000000000
    code = next((bytes(s.data) for s in Image(elf / "eboot.bin", base, 1).segments if base + s.start == start), b"")
    with (old / "image-1-0.bin").open("rb") as f:
        if not code or f.read(len(code)) != code[:size]:
            raise ValueError("The game files don’t match the game this stage was built from.")


def build(elf, new, compiler, archive, font, number, jobs):
    import armgt_runtime_update as runtime
    import stage_aot

    def supply(library):
        say(950, "Linking…")
        (library.parent / "obj").mkdir()
        copy = library.parent / "obj/font_data.o"
        shutil.copyfile(font, copy)
        runtime.link(archive, copy, (runtime.ABI, number >> 8, number & 255), library)

    say(10, "Reading the game’s code…")
    stage_aot.REPORT = report
    stage_aot.stage(elf, new, compiler, ["eboot.bin+0x33499a0"], 32768, jobs, None, True, supply, False)
    entries = subprocess.run(["/usr/bin/nm", "-gjU", new / "armgt-game"], capture_output=True, text=True, check=True)
    if entries.stdout.count("_armgt_guest_") < 1_000_000:
        raise ValueError("The new stage is incomplete.")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", new / "armgt-game"], check=True, capture_output=True)


def sweep(folder):
    """Remove what an interrupted build left behind, once its process is gone."""
    for left in folder.glob(WORK + "*"):
        number = left.name[len(WORK):]
        if number.isdigit() and left.is_dir() and not left.is_symlink():
            try:
                os.kill(int(number), 0)
            except ProcessLookupError:
                shutil.rmtree(left, ignore_errors=True)
            except PermissionError:
                pass


def supervise(command, new):
    """Run the build in its own process group, so that Cancel can stop every compiler at once."""
    sweep(new.parent)
    work = new.parent / f"{WORK}{os.getpid()}"
    child, cancelled = None, []

    def cancel(*_):
        cancelled.append(True)
        if child:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    signal.signal(signal.SIGINT, cancel)
    signal.signal(signal.SIGTERM, cancel)
    try:
        work.mkdir(mode=0o700)
        child = subprocess.Popen([*command, "--inside", work / "stage"], start_new_session=True)
        if cancelled:
            cancel()
        status = child.wait()
        if cancelled:
            return 130
        if status:
            return status
        if new.exists():
            print(f"ERROR {new.name} appeared while the stage was being built.", flush=True)
            return 1
        os.rename(work / "stage", new)
        say(1000, "Done")
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("elf", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--compiler", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--build", type=int, required=True)
    parser.add_argument("--old", type=Path)
    parser.add_argument("--jobs", type=int, default=workers())
    parser.add_argument("--inside", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    # Keep the compiler's own name: it is a link, and the name selects the tool.
    old, elf, compiler = args.old and args.old.resolve(), args.elf.resolve(), args.compiler.absolute()
    new = args.new.parent.resolve() / args.new.name
    try:
        if not args.inside:
            # Cancel also has to clean up while files are being converted.
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            check(old, elf, new)
            return supervise([sys.executable, *sys.orig_argv[1:]] if hasattr(sys, "orig_argv") else
                             [sys.executable, "-E", "-s", "-B", "-u", *sys.argv], new)
        build(elf, args.inside, compiler, args.runtime.resolve(), args.font.resolve(), args.build, args.jobs)
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.CalledProcessError as error:
        print(f"ERROR {Path(str(error.cmd[0])).name} failed while building the stage. Details are in stage.log.", flush=True)
    except (ValueError, OSError, StopIteration) as error:
        print(f"ERROR {error}", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
