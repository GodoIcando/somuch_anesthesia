"""Export, validate and package ART+SPI on the server containing the real checkpoint."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import zipfile
from export_spi import export, DEFAULT_RUN
from art_spi.core import Bundle, sha256
from art_sim import case_ids
from verify_spi import verify


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=DEFAULT_RUN)
    p.add_argument('--bundle', type=Path, default=Path('spi_bundle'))
    p.add_argument('--out', type=Path, default=Path('ART_SPI_BIS_W_HANDOFF.zip'))
    p.add_argument('--reuse-bundle', action='store_true')
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    if Path.cwd().resolve() != root:
        p.error('Run this script from the ART_Simulator directory')
    if args.bundle.resolve().parent != root:
        p.error('--bundle must be a direct subdirectory of ART_Simulator')
    if not args.reuse_bundle:
        export(args.run, args.bundle)
    bundle = Bundle(args.bundle)
    checkpoint = root/'checkpoint/B_drug/best.pt' if args.reuse_bundle else args.run/'best.pt'
    if bundle.meta['checkpoint_sha256'] != sha256(checkpoint):
        raise ValueError('Bundle differs from --run checkpoint')
    subprocess.run([sys.executable, 'verify.py'], check=True)
    subprocess.run([sys.executable, '-m', 'pytest', '-p', 'no:cacheprovider', '-q', 'tests'], check=True)
    report = verify(bundle, case_ids('train')+case_ids('dev'), 60,
                    args.bundle/'integration_verification.json')
    if not report['all_train_dev_passed']:
        raise RuntimeError('Integration failed; read spi_bundle/integration_verification.json')
    from packaging.requirements import Requirement
    packages = ['numpy','pandas','scipy','torch','gymnasium','pytest','stable-baselines3']
    visited = {}
    while packages:
        name = packages.pop()
        key = name.lower().replace('_', '-')
        if key in visited:
            continue
        distribution = importlib.metadata.distribution(name)
        visited[key] = distribution.version.split('+')[0]
        for requirement in distribution.requires or []:
            dependency = Requirement(requirement)
            if dependency.marker is None or dependency.marker.evaluate({'extra': ''}):
                packages.append(dependency.name)
    lock = '\n'.join(f'{name}=={version}' for name, version in sorted(visited.items()))+'\n'
    (root/'requirements.team.lock.txt').write_text(lock)
    (root/'team_runtime.json').write_text(json.dumps(dict(
        python=sys.version, device='cpu', model_sha256=bundle.meta['model_sha256'],
        note='Install CPU PyTorch first when using the +cpu distribution. Same seed is reproducible in the verified runtime; cross-version bitwise equivalence is not promised.'),indent=2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    from refresh_manifest import refresh
    manifest = refresh(root)
    with zipfile.ZipFile(args.out, 'w', zipfile.ZIP_DEFLATED) as z:
        for name in sorted([*manifest, 'PACKAGE_SHA256.json',
                            'spi_bundle/integration_verification.json']):
            z.write(root/name, Path('ART_Simulator')/name)
    print(f'REAL TRAINED MODEL INCLUDED: {args.out.resolve()}')


if __name__ == '__main__':
    main()
