import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest
import torch
from art_spi.core import Bundle, DRUGS, sha256


class FixtureNetwork(torch.nn.Module):
    """Deterministic test double: never a trained clinical or PPGA model."""
    def forward(self, x):
        last = x[:, -1]
        value = .2*last[:, 0] + .1*last[:, 1] - .15*last[:, 2] + .03*last[:, 12]
        return value[:, None] + torch.arange(6, dtype=x.dtype, device=x.device)[None]*.01


@pytest.fixture(scope='session')
def bundle(tmp_path_factory):
    torch.set_num_threads(1)
    path = tmp_path_factory.mktemp('TEST_FIXTURE_NOT_TRAINED')
    model = torch.jit.trace(FixtureNetwork().eval(), torch.zeros(1,24,28))
    model.save(str(path/'model.ts'))
    config = dict(input_dim=28,bin_s=5,steps=24,horizon=6,include_drug=True,
                  include_patient=False,use_missingness=True,input_policy='limited_locf',
                  min_input_coverage=.8,drug_coverage=.8)
    norm = dict(input_mean=[80.,70.,50.],input_std=[20.,15.,20.],target_mean=2.,target_std=.1,
                extra_statistics={k:dict(mean=2.,std=1.) for k in DRUGS})
    metadata = dict(schema='art-spi-bdrug-v1',test_fixture=True,config=config,norm=norm,
                    checkpoint_sha256='TEST_FIXTURE_NO_TRAINED_CHECKPOINT',
                    model_sha256=sha256(path/'model.ts'))
    (path/'metadata.json').write_text(json.dumps(metadata))
    return Bundle(path, allow_test_fixture=True)
