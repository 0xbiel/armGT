"""Relink only the host runtime. Caller holds the launch lock and has checked for running games."""
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

NAME = 'libarmgt_runtime.dylib'
INSTALL_NAME = '@executable_path/runtime/' + NAME
FREETYPE = Path('/opt/homebrew/lib/libfreetype.dylib')
ABI = 1  # Bump when the executable's AotImageDesc / guest calling convention changes.


def output(*args):
    return subprocess.check_output(args, text=True, timeout=30)


def version(library):
    lines = output('/usr/bin/otool', '-L', library).splitlines()
    if len(lines) < 2 or not lines[1].strip().startswith(INSTALL_NAME + ' '):
        raise ValueError('not an armGT runtime')
    match = re.search(r'current version (\d+)\.(\d+)\.(\d+)\)', lines[1])
    if not match:
        raise ValueError('unrecognized runtime version')
    return tuple(map(int, match.groups()))


def link(archive, font, target, candidate):
    """Link and check the runtime. target is (ABI, build >> 8, build & 255)."""
    subprocess.run(['/usr/bin/xcrun', 'clang++', '-arch', 'arm64', '-dynamiclib',
                    '-install_name', INSTALL_NAME, '-current_version', '.'.join(map(str, target)),
                    '-Xlinker', '-force_load', '-Xlinker', archive, font, '-lz', '-framework', 'AudioToolbox',
                    '-framework', 'CoreAudio', '-framework', 'IOKit', '-framework', 'CoreFoundation', '-L/opt/homebrew/lib', '-lfreetype', '-o', candidate],
                   check=True, timeout=90)
    subprocess.run(['/usr/bin/codesign', '--verify', '--strict', candidate], check=True, timeout=30)
    if (version(candidate) != target or output('/usr/bin/lipo', '-archs', candidate).strip() != 'arm64'
            or '_armgt_aot_main' not in output('/usr/bin/nm', '-gjU', candidate).splitlines()):
        raise ValueError('runtime validation failed')


def update(stage, archive, build):
    runtime = stage / 'runtime'
    current = runtime / NAME
    binary = stage / 'armgt-game'
    if runtime.is_symlink() or binary.is_symlink() or current.is_symlink() or not current.is_file():
        return 'Skipped: not a standalone native stage.'
    if not 0 < build <= 65535:
        raise ValueError('invalid launcher build')
    # Store the ABI and monotonic launcher build in the dylib itself. A rollback or
    # manual replacement cannot leave a stale marker claiming the update succeeded.
    target = (ABI, build >> 8, build & 255)
    old = version(current)
    if old[0] != ABI and old != (0, 0, 0):
        return 'Skipped: different runtime ABI.'
    if old >= target:
        return 'Already current or newer.'
    marker = runtime / 'armgt-abi.txt'
    if marker.is_symlink() or (marker.exists() and marker.read_text().strip() != str(ABI)):
        return 'Skipped: different stage ABI.'
    if not marker.exists():
        # Pre-marker release stages used the same thin entry point and import layout.
        image = runtime / 'aot_image.inc'
        if image.is_symlink() or not image.is_file() or image.stat().st_size > 8 << 20:
            return 'Skipped: unknown legacy stage.'
        desc = image.read_bytes()
        if not all(token in desc for token in (b'extern "C" const Target targets[', b'constexpr Address executable_base',
                                                b'std::array<TlsTemplate,', b'std::array<Import,', b' imports = ')):
            return 'Skipped: unknown legacy stage layout.'
    if not any(line.strip().startswith(INSTALL_NAME + ' ') for line in output('/usr/bin/otool', '-L', binary).splitlines()[1:]):
        return 'Skipped: executable does not use a separate runtime.'
    font = runtime / 'obj/font_data.o'
    if font.parent.is_symlink() or font.is_symlink() or not font.is_file():
        return 'Skipped: stage has no local font object.'
    if not FREETYPE.is_file():
        return 'Skipped: Homebrew FreeType is missing.'
    backup = runtime / (NAME + '.previous')
    if backup.is_symlink() or (backup.exists() and not backup.is_file()):
        return 'Skipped: unsafe backup location.'
    original = current.stat()
    with tempfile.TemporaryDirectory(prefix='.armgt-update-', dir=runtime) as work:
        candidate = Path(work) / NAME
        link(archive, font, target, candidate)
        saved = Path(work) / 'previous'
        shutil.copy2(current, saved)
        if current.is_symlink() or not os.path.samestat(original, current.stat()):
            raise ValueError('stage changed during update')
        os.replace(saved, backup)
        os.replace(candidate, current)
    return f'Updated to launcher build {build}. Backup: {backup.name}'


def update_on_play(stage):
    resources = Path(__file__).resolve().parent
    try:
        archive = resources / 'runtime.a'
        if not archive.is_file() or archive.is_symlink():
            raise ValueError('no bundled runtime archive')
        if tuple(map(int, platform.mac_ver()[0].split('.')[:2])) < (14, 4):
            raise ValueError('runtime updates require macOS 14.4 or newer')
        info = plistlib.loads((resources.parent / 'Info.plist').read_bytes())
        if info['CFBundleIdentifier'] != 'org.armgt.player':
            raise ValueError('unexpected launcher')
        result = update(stage, archive, int(info['CFBundleVersion']))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError, plistlib.InvalidFileException) as exc:
        result = f'Keeping installed runtime: {exc}'
    print(f'[armGT runtime] {result}', flush=True)


def join_functions(stage, elf, enabled, progress=None):
    """Follow the player's choice: join the stage's busiest functions, or restore the original.

    The joined code is built here, on this Mac, from the player's own game files.
    """
    contents = Path(__file__).resolve().parents[1]
    tools = contents / 'Resources/cpu'
    marker = stage / 'runtime/fused.txt'
    if not enabled and not marker.exists():
        return
    try:
        if not (tools / 'fuse_stage.py').is_file():
            raise ValueError('this launcher has no joining tools')
        sys.path[:0] = [str(tools), str(tools / 'lib')]
        import fuse_stage
        if not enabled:
            fuse_stage.undo(stage)
            result = 'Restored the original game code.'
        elif fuse_stage.current(stage):
            result = 'Already done.'
        else:
            failed = stage / fuse_stage.FAILED
            if failed.is_file() and failed.read_text().split('\n')[0] == str(fuse_stage.VERSION):
                result = f'Skipped: it failed before. Delete {failed.name} to try again.'
            else:
                try:
                    count = fuse_stage.fuse(stage, elf, contents / 'Helpers/armgt-fuse',
                                            tools / 'hot-functions-1.71.inc', fuse_stage.worker_count(), progress)
                    result = f'Joined {count} functions.'
                except Exception as exc:
                    # Do not spend a minute failing the same way on every launch.
                    failed.write_text(f'{fuse_stage.VERSION}\n{exc}\n')
                    raise
    except Exception as exc:
        # Before the final swap nothing in the stage has changed, so it still plays.
        result = f'Keeping the current game code: {exc}'
    print(f'[armGT game code] {result}', flush=True)


# Raise it when cpu/jump_tables.py learns to find more.
SWITCHES = 2


def prepare_switches(binary, eboot):
    """Compile the game code that this stage's builder overlooked, once.

    Otherwise the game waits for each piece the first time it needs it, for example while a track loads.
    """
    env = {name: os.environ.get(f'ARMGT_JIT_{name}', '') for name in ('CACHE_DIR', 'PYTHON', 'SCRIPT')}
    if not all(env.values()) or not Path(env['SCRIPT']).with_name('jump_tables.py').is_file():
        return
    cache = Path(env['CACHE_DIR'])
    target = cache / f'switches-{SWITCHES}.dylib'
    failed = cache / f'switches-{SWITCHES}.failed'
    done = cache / f'switches-{SWITCHES}.done'
    if target.is_file() or failed.is_file() or done.is_file():
        return
    try:
        cache.mkdir(parents=True, exist_ok=True)
        # aot_image.inc names the address that the stage's code was built for.
        image = (binary.parent / 'runtime/aot_image.inc').read_text(errors='replace')
        base = re.search(r'constexpr Address executable_base\s*=\s*(0x[0-9a-fA-F]+|\d+)', image)
        if not base:
            raise ValueError('unrecognized stage')
        print('[armGT game code] Preparing code that this stage lacks, once…', flush=True)
        run = subprocess.run([env['PYTHON'], env['SCRIPT'], str(eboot), hex(int(base[1], 0)), 'switches', str(target),
                              '--stage', str(binary)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
        if run.returncode:
            raise ValueError(next(reversed(run.stderr.strip().splitlines()), 'unknown error')[:300])
        if not target.is_file():
            done.write_text('')
        result = next(reversed(run.stdout.strip().splitlines()), 'Done.')
    except Exception as exc:
        # The game still compiles each piece when it needs it.
        result = f'Skipped preparing code: {exc}'
        try:
            failed.write_text(f'{exc}\n')
        except OSError:
            pass
    print(f'[armGT game code] {result}', flush=True)
