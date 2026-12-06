"""Compare the bundled model against the actual, trusted server train.py.

Run with the original training interpreter if train.py imports training packages.
This is the decisive check for the reconstructed deployment model definition.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent



def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=ROOT/'server_original_comparison.json')
    args = parser.parse_args()
    report = {'passed': False, 'scope': 'Original server forward vs bundled TorchScript; not SPI accuracy'}
    try:
        source = args.run.parent/'train.py'
        checkpoint = args.run/'best.pt'
        for path in (source, checkpoint):
            if not path.is_file():
                raise FileNotFoundError(f'Original file missing: {path}')
        meta = json.loads((ROOT/'spi_bundle/metadata.json').read_text())
        if digest(checkpoint) != meta['checkpoint_sha256']:
            raise ValueError('Server best.pt differs from the attached checkpoint used in this ZIP')
        sys.path.insert(0, str(source.parent))
        spec = importlib.util.spec_from_file_location('server_original_bdrug', source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        original = module.RolloutModel(ck['config']).cpu().eval()
        original.load_state_dict(ck['model'], strict=True)
        if digest(ROOT/'spi_bundle/model.ts') != meta['model_sha256']:
            raise ValueError('Bundled model checksum mismatch')
        portable = torch.jit.load(str(ROOT/'spi_bundle/model.ts'), map_location='cpu').eval()
        torch.set_num_threads(1)
        rng = np.random.default_rng(20261202)
        inputs = []
        with np.load(ROOT/'spi_bundle/parity_reference.npz', allow_pickle=False) as ref:
            inputs.append(ref['inputs'])
        for scale in (0., .5, 2.):
            x = rng.normal(0, scale, (16, 24, 28)).astype('float32')
            x[:, :, 3:6] = 1
            x[:, :, 6:12] = 0
            x[:, :, 16:20] = (1, 1, 0, 0)
            x[:, :, 20:24] = 0
            x[:, :, 24:28] = (0, 0, 1, 1)
            inputs.append(x)
        rollout_inputs = ROOT/'validation/real_art_inputs.npz'
        if rollout_inputs.exists():
            with np.load(rollout_inputs, allow_pickle=False) as ref:
                inputs.append(ref['inputs'])
        maximum = 0.
        count = 0
        with torch.inference_mode():
            for values in inputs:
                x = torch.from_numpy(values.copy())
                expected, actual = original(x)[0], portable(x)
                if expected.shape != actual.shape or not torch.isfinite(expected).all():
                    raise ValueError('Original model output is invalid')
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                maximum = max(maximum, float((actual-expected).abs().max()))
                count += len(x)
        report.update(passed=True, checkpoint_sha256=digest(checkpoint),
                      original_train_sha256=digest(source), model_sha256=meta['model_sha256'],
                      input_windows=count, max_abs_error_normalized=maximum,
                      max_abs_error_ppga=maximum*ck['norm']['target_std'],
                      torch_version=str(torch.__version__))
    except Exception as exc:
        report['error'] = repr(exc)
        raise
    finally:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(report, indent=2), flush=True)
    print('ORIGINAL_MODEL_MATCH_PASS', flush=True)


if __name__ == '__main__':
    main()
