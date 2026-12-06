"""Self-contained CPU verification of the shipped ART + SPI package."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='Check all 96 train/dev cases for 3000 seconds each')
    args = parser.parse_args()
    os.chdir(ROOT)
    out = ROOT/'server_checks'/time.strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)
    report = dict(passed=False, python=sys.version, platform=platform.platform(), checks=[])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')

    def run(name, *command):
        print(f'\n[{name}]', flush=True)
        process = subprocess.Popen([sys.executable, '-u', *command], cwd=ROOT, env=env,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with (out/f'{name}.log').open('w') as log:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
        code = process.wait()
        report['checks'].append(dict(name=name, returncode=code))
        if code:
            raise RuntimeError(f'{name} failed; read {out/name}.log')

    try:
        manifest = json.loads((ROOT/'PACKAGE_SHA256.json').read_text())
        for name, expected in manifest.items():
            path = ROOT/name
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f'Package file changed: {name}')
        report['checks'].append(dict(name='package_checksums', files=len(manifest), returncode=0))
        run('base_art', 'verify.py')
        run('unit_tests', '-m', 'pytest', '-p', 'no:cacheprovider', '-q', 'tests')
        run('real_model_96_cases', 'verify_spi.py', '--all-train-dev', '--steps',
            '300' if args.full else '60', '--out', str(out/'real_model_96_cases.json'))
        # PPO requires the checked report for the current bundle.
        import shutil
        shutil.copy2(out/'real_model_96_cases.json', ROOT/'spi_bundle/integration_verification.json')
        if not args.full:
            run('two_full_episodes', 'verify_spi.py', '--cases', '3732', '2863', '--steps', '300',
                '--out', str(out/'two_full_episodes.json'))
        run('real_model_ppo', 'smoke_real_ppo.py', '--out', str(out/'ppo_smoke.json'))
        run('example_csv', 'simulate_spi.py', '--case', '3732', '--out', str(out/'case3732_spi.csv'))
        report['passed'] = True
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        (out/'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(f'RESULT_DIRECTORY={out}', flush=True)
    print('ALL_SOFTWARE_CHECKS_PASS', flush=True)
    print('Original server train.py parity is a separate check: compare_original.py', flush=True)


if __name__ == '__main__':
    main()
