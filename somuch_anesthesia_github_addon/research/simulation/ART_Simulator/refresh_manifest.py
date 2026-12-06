"""Regenerate checksums only when deliberately preparing a new release."""
import hashlib
import json
from pathlib import Path


def refresh(root):
    excluded = {'__pycache__', '.pytest_cache', '.git', 'server_checks', 'LOCAL_TEST_RESULTS'}
    manifest = {}
    for path in sorted(root.rglob('*')):
        rel = path.relative_to(root)
        if (not path.is_file() or any(x in excluded or x.startswith('.venv') for x in rel.parts)
                or path.suffix in {'.pyc', '.zip'} or path.name in {'PACKAGE_SHA256.json', 'server_original_comparison.json'}
                or rel.as_posix() == 'spi_bundle/integration_verification.json'):
            continue
        manifest[rel.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root/'PACKAGE_SHA256.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


if __name__ == '__main__':
    print('Checksummed files:', len(refresh(Path(__file__).resolve().parent)))
