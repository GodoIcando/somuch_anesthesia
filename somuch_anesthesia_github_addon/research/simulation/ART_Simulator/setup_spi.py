"""Create a portable CPU environment, verify the package, then run a demo."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Verify all train/dev episodes for 3000 s')
    args = parser.parse_args()
    if sys.version_info[:2] not in ((3, 11), (3, 12)):
        parser.error('Use Python 3.11 or 3.12. Windows: py -3.12 setup_spi.py')
    target = ROOT / '.venv_spi'
    executable = target / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not executable.is_file():
        venv.EnvBuilder(with_pip=True).create(target)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

    def run(*command):
        subprocess.run([str(executable), *command], cwd=ROOT, env=env, check=True)

    run('-c', 'import sys; assert sys.version_info[:2] in ((3,11),(3,12)), "Remove .venv_spi and recreate with Python 3.11/3.12"')
    run('-m', 'pip', 'install', '--upgrade', 'pip')
    run('-m', 'pip', 'install', 'torch==2.5.1', '--index-url', 'https://download.pytorch.org/whl/cpu')
    run('-m', 'pip', 'install', '-r', str(ROOT / 'requirements.spi.txt'))
    run('-u', str(ROOT / 'verify_server.py'), *(['--full'] if args.full else []))
    print('TEAM_SETUP_PASS', flush=True)
    print('Example CSV files are in the latest server_checks subdirectory.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except (subprocess.CalledProcessError, OSError) as exc:
        print(f'SETUP_FAILED: {exc}', file=sys.stderr)
        raise SystemExit(1)
