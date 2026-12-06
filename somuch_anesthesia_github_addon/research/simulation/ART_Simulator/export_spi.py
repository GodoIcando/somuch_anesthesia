"""Export the real server B_drug model, then verify eager/TorchScript parity."""
import argparse
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np
import torch
from art_spi.core import sha256, validate_metadata




class PredictionOnly(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)[0]


def export(run, out):
    run, out = Path(run).resolve(), Path(out).resolve()
    ckpt, source = run/'best.pt', run.parent/'train.py'
    for path in (ckpt, source):
        if not path.is_file():
            raise FileNotFoundError(f'Required original server file: {path}')
    if out.exists():
        raise FileExistsError(f'Refusing to replace an existing bundle: {out}')
    # User-supplied training code/checkpoint are trusted local executable assets.
    sys.path.insert(0, str(run.parent))
    spec = importlib.util.spec_from_file_location('original_bdrug_train', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    checkpoint = torch.load(ckpt, map_location='cpu', weights_only=True)
    config, norm = checkpoint['config'], checkpoint['norm']
    metadata = dict(schema='art-spi-bdrug-v1', config=config, norm=norm,
                    test_fixture=bool(checkpoint.get('test_fixture', False)), source_checkpoint=str(ckpt),
                    model_definition_provenance='train.py supplied to exporter; see checkpoint/PROVENANCE.json when bundled',
                    checkpoint_sha256=sha256(ckpt), train_source_sha256=sha256(source),
                    torch_version=str(torch.__version__), python_version=platform.python_version(),
                    input_contract='core 12 + drug 16; log1p pump equivalent mL/h',
                    cold_start='ART 600 s; 430 s fixed burn-in; Continuous Fixed policy starts 1030 s')
    validate_metadata(metadata)
    # Report overlap; do not claim ART held-out cases were unseen by the PPGA model.
    manifest = Path(config.get('data_root', ''))/'split_manifest.csv'
    metadata['ppga_training_overlap_with_art'] = {'status': 'unknown'}
    if manifest.is_file():
        import pandas as pd
        from art_sim import case_ids
        split = pd.read_csv(manifest)
        if {'caseid', 'split'}.issubset(split.columns):
            trained = set(split.loc[split['split'].eq('train'), 'caseid'].astype(int))
            metadata['ppga_training_overlap_with_art'] = {
                'status': 'checked', 'manifest_sha256': sha256(manifest),
                **{name: sorted(set(case_ids(name)) & trained) for name in ('train','dev','test')}
            }
    if (run.parent/'ab_features.py').exists():
        metadata['ab_features_sha256'] = sha256(run.parent/'ab_features.py')
    model = module.RolloutModel(config).cpu().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    model.requires_grad_(False)
    wrapper = PredictionOnly(model).eval()
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261202)
    examples = []
    for batch in (1, 4, 7):
        x = rng.normal(0, .5, (batch, 24, 28)).astype('float32')
        x[:, :, 3:6] = 1; x[:, :, 6:12] = 0
        x[:, :, 16:20] = 1; x[:, :, 20:28] = 0
        examples.append(torch.from_numpy(x))
    # Preserve the legacy transformer's explicit causal-mask execution path.
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        with torch.inference_mode():
            traced = torch.jit.trace(wrapper, examples[0],
                                     check_inputs=[(x,) for x in examples[1:]], strict=True)
            maximum = 0.
            for x in examples:
                eager, portable = wrapper(x), traced(x)
                if eager.shape != (len(x), 6) or not torch.isfinite(eager).all():
                    raise ValueError('Original B_drug returned invalid predictions')
                torch.testing.assert_close(portable, eager, rtol=1e-5, atol=1e-6)
                maximum = max(maximum, float((portable-eager).abs().max()))
            out.mkdir(parents=True)
            traced.save(str(out/'model.ts'))
            loaded = torch.jit.load(str(out/'model.ts')).eval()
            for x in examples:
                torch.testing.assert_close(loaded(x), wrapper(x), rtol=1e-5, atol=1e-6)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    metadata['model_sha256'] = sha256(out/'model.ts')
    with torch.inference_mode():
        parity_x = torch.cat(examples, dim=0)
        parity_y = traced(parity_x).numpy()
    np.savez(out/'parity_reference.npz', inputs=parity_x.numpy(), predictions=parity_y)
    metadata['parity_reference_sha256'] = sha256(out/'parity_reference.npz')
    metadata['export_parity'] = dict(passed=True, max_abs_error_normalized=maximum,
                                    inputs='12 synthetic windows, batch sizes 1/4/7',
                                    scope='serialization equivalence, not prediction accuracy')
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metadata['export_parity'], indent=2))
    print(f'Exported trained bundle: {out}')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('spi_bundle'))
    args = parser.parse_args()
    export(args.run, args.out)
