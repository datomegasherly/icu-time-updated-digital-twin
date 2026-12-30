#!/usr/bin/env python3
"""Standard-library release integrity audit; optional explicit Git index check.

No patient data, scientific module imports, experiments, commits or pushes.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'release_manifest.json'
TIE = 'extensions/tie_sensitivity/icu_tie_sensitivity_v8_1.py'
TIE_SHA = 'f97a491ccfeaaa49edbb41f6d310fcb82a611e00120ab1352d13b0bd0cb5243f'
ATTR = ['.gitattributes', 'extensions/temporal_compatibility/.gitattributes']
ALLOWED = {'.py', '.md', '.json', '.txt', '.cff', ''}
DENIED = {'.csv', '.tsv', '.parquet', '.arrow', '.feather', '.duckdb', '.db',
          '.sqlite', '.gz', '.zip', '.7z', '.rar', '.xlsx', '.xls', '.pkl',
          '.pickle', '.joblib', '.npy', '.npz', '.onnx', '.pt', '.pth', '.h5',
          '.bin', '.pdf', '.docx'}
SECRET_NAMES = {'.env', 'credentials.json', 'service-account.json', 'secrets.json'}
SECRET_PATTERNS = [
    r'(?i)-----BEGIN (RSA |EC |OPENSSH |)PRIVATE KEY-----',
    r'(?i)(?:AKIA|ASIA)[A-Z0-9]{16}',
    r'(?i)gh[pousr]_[A-Za-z0-9_]{30,}',
    r'(?i)sk-[A-Za-z0-9]{35,}',
]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(p):
    return (isinstance(p, str) and p and '\\' not in p and ':' not in p
            and not PurePosixPath(p).is_absolute()
            and p == PurePosixPath(p).as_posix()
            and all(x not in ('', '.', '..', '.git') for x in p.split('/')))


def git(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def audit_worktree():
    m = json.loads((ROOT / MANIFEST).read_text(encoding='utf-8'))
    expected = m['release_files']
    hashes = m['file_hashes_sha256']
    source = m['source_hashes_sha256']
    require(all(safe_path(p) for p in expected), 'UNSAFE_MANIFEST_PATH')
    require(len(set(p.casefold() for p in expected)) == len(expected),
            'DUPLICATE_MANIFEST_PATH')
    expected = set(expected)
    require(MANIFEST in expected and set(hashes) == expected - {MANIFEST},
            'FULL_HASH_INVENTORY_MISMATCH')
    actual = {}
    for directory, dirs, files in os.walk(ROOT, followlinks=False):
        d = Path(directory)
        for n in list(dirs):
            p = d / n
            if p == ROOT / '.git':
                dirs.remove(n)
                continue
            require(not p.is_symlink(), f'SYMLINK: {p.relative_to(ROOT)}')
        for n in files:
            p = d / n
            if p == ROOT / '.git':
                continue
            rel = p.relative_to(ROOT).as_posix()
            require(not p.is_symlink(), f'SYMLINK: {rel}')
            if '__pycache__' in p.relative_to(ROOT).parts and p.suffix == '.pyc':
                continue
            require(rel in expected, f'UNLISTED_FILE: {rel}')
            require(p.is_file(), f'NOT_REGULAR_FILE: {rel}')
            require(p.name.lower() not in SECRET_NAMES and p.suffix.lower() not in DENIED,
                    f'FORBIDDEN_FILE: {rel}')
            require(p.suffix.lower() in ALLOWED, f'UNREVIEWED_EXTENSION: {rel}')
            require(p.stat().st_size <= 1_500_000, f'OVERSIZE_FILE: {rel}')
            blob = p.read_bytes()
            require(not any(re.search(pat, blob.decode('utf-8', errors='replace'))
                            for pat in SECRET_PATTERNS), f'SECRET_LIKE_STRING: {rel}')
            actual[rel] = digest(blob)
            if rel != MANIFEST:
                require(actual[rel] == hashes[rel], f'FILE_HASH_MISMATCH: {rel}')
    require(set(actual) == expected, f'MISSING_FILES: {sorted(expected-set(actual))}')
    actual_source = {p: h for p, h in actual.items()
                     if p.startswith(('scripts/', 'extensions/'))}
    require(actual_source == source and len(source) == m['code_files'],
            'SOURCE_INVENTORY_OR_HASH_MISMATCH')
    stage8 = m['stage8f_locked_source_files']
    require(len(stage8) == 7, 'STAGE8F_GATE_COUNT')
    for row in stage8:
        name = 'scripts/' + row['file']
        require(actual.get(name) == row['sha256'], f'STAGE8F_SOURCE_GATE_FAILED: {name}')
    require(actual.get(TIE) == TIE_SHA, 'TIE_RUNNER_HASH_MISMATCH')
    # Read exact constants without loading or importing the scientific runner.
    tree = ast.parse((ROOT / TIE).read_bytes())
    locks = next(ast.literal_eval(n.value) for n in tree.body
                 if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'LOCKS' for t in n.targets))
    local_locks = {k: v for k, v in locks.items() if not k.startswith('outputs/')}
    require(len(local_locks) == 6, 'TIE_SOURCE_LOCK_COUNT')
    for name, sha in local_locks.items():
        p = ('extensions/temporal_compatibility/' if name == 'run_wave02.py'
             else 'scripts/') + name
        require(actual.get(p) == sha, f'TIE_SOURCE_LOCK_MISMATCH: {p}')
    print(f'RELEASE AUDIT PASS: {len(source)} source files; {len(stage8)} Stage8F hash gates; '
          f'{len(local_locks)} V8.1 source locks; {len(actual)} release files')
    print(f'FULL INVENTORY HASH PASS: {len(hashes)} files (manifest self-hash excluded)')
    return actual


def index_paths():
    require(Path(os.fsdecode(git('rev-parse', '--show-toplevel')).strip()).resolve() == ROOT,
            'NOT_REPOSITORY_ROOT')
    result = {}
    for row in git('ls-files', '--stage', '-z').split(b'\0'):
        if not row:
            continue
        meta, path = row.split(b'\t', 1)
        mode, oid, stage = meta.decode('ascii').split()
        name = os.fsdecode(path)
        require(stage == '0' and mode in ('100644', '100755'),
                f'UNMERGED_OR_NONREGULAR_INDEX_ENTRY: {name}')
        require(name not in result, f'DUPLICATE_INDEX_PATH: {name}')
        result[name] = oid
    return result


def audit_index(actual, stage=False):
    index = index_paths()
    require(set(index) <= set(actual), f'UNLISTED_INDEX_FILES: {sorted(set(index)-set(actual))}')
    if stage:
        # Explicit allowlist; do not stage unlisted paths or modify Git config.
        git('add', '--', *sorted(actual))
        git('add', '--renormalize', '--', *ATTR)
        index = index_paths()
    require(set(index) == set(actual), f'INDEX_INVENTORY_MISMATCH: {sorted(set(actual)-set(index))}')
    for path, oid in index.items():
        require(digest(git('cat-file', 'blob', oid)) == actual[path],
                f'INDEX_HASH_MISMATCH: {path}')
    print(f'GIT INDEX AUDIT PASS: {len(index)} exact staged files')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--staged', action='store_true', help='verify exact Git index bytes')
    modes.add_argument('--stage', action='store_true', help='explicitly stage verified release files, then verify index')
    args = parser.parse_args()
    try:
        actual = audit_worktree()
        if args.staged or args.stage:
            audit_index(actual, args.stage)
    except (ValueError, OSError, KeyError, StopIteration, subprocess.CalledProcessError) as exc:
        print(f'RELEASE AUDIT FAILED: {exc}', file=sys.stderr)
        return 1
    print('NOTE: static scanning found no forbidden files or known secret patterns; '
          'it cannot prove patient privacy or end-to-end reproducibility. Author review remains essential.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
