"""Reject non-source files throughout the history reachable from a proposed release."""
import subprocess
import sys
from pathlib import PurePosixPath


def git(*args):
    return subprocess.check_output(['git', *args])


allowed = {'.c', '.cpp', '.mm', '.h', '.hpp', '.inc', '.S', '.metal', '.py', '.sh',
           '.zsh', '.cmake', '.in', '.patch', '.plist', '.md'}
blocked = {'assets', 'local', 'build', 'dist', 'launcher', '.codex', 'external'}
launcher_sources = {PurePosixPath('macos') / name for name in
                    ('Launcher.swift', 'LANPage.swift', 'Session.swift', 'StageBuild.swift', 'KeyMap.swift', 'Controls.swift', 'ShaderCache.swift', 'PackageImport.swift', 'LANRelay.swift', 'Tracks.swift', 'Icon.swift', 'SessionTests.swift')}
launcher_sources.add(PurePosixPath('docs/armgt-banner.svg'))
launcher_sources.update({PurePosixPath("server/index.html"), PurePosixPath("server/lap.swift")})
seen = set()
for rev in git('rev-list', *(sys.argv[1:] or ['HEAD'])).splitlines():
    for row in git('ls-tree', '-rz', rev).split(b'\0'):
        if not row or row in seen:
            continue
        seen.add(row)
        meta, name = row.split(b'\t', 1)
        mode, _, oid = meta.split()
        path = PurePosixPath(name.decode())
        if (mode not in (b'100644', b'100755') or blocked.intersection(path.parts)
                or path.name in ('package_app.py', 'extract_ps4_pkg.py')
                or (path not in launcher_sources and path.suffix not in allowed and path.name not in {'CMakeLists.txt', 'requirements.txt', 'LICENSE', 'VERSION', '.gitignore'})):
            sys.exit(f'Unexpected release entry: {path}')
        data = git('cat-file', 'blob', oid)
        if b'\0' in data or b'/Users/' + b'biel/' in data:
            sys.exit(f'Binary or private path: {path}')
print(f'Checked {len(seen)} source entries; manual rights review still required.')
