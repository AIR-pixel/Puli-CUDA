"""Verify all 55 packed weight files without importing any model Python code."""
import hashlib
import os
from pathlib import Path


def main():
    root = Path(os.environ.get('PULI_DIR') or Path(__file__).resolve().parent / 'Puli')
    names = ['embedding.st', 'head.st', 'scales.st'] + [f'layer-{i:02}.st' for i in range(52)]
    expected = {}
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        expected[name] = digest
    for name in names:
        with (root / name).open('rb') as f:
            actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected.get(name):
            raise SystemExit(f'Missing or mismatched checksum: {name}')
    print(f'OK: {len(names)} packed weight files match the local SHA256SUMS manifest.')


if __name__ == '__main__':
    main()
