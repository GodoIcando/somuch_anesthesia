"""Causal B_drug preprocessing and notebook-compatible SPI; no patient I/O."""
from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import ndtr

NORMALIZATION = 'continuous_fixed'
CALIBRATION_SECONDS = 300
MIN_CALIBRATION_POINTS = 20
CONTROL_START_SEC = 1030
WARMUP_SECONDS = CONTROL_START_SEC - 600
CONTROL_SECONDS = 3600 - CONTROL_START_SEC

CORE = ['map', 'hr', 'bis']
DRUGS = ['propofol_20_rate', 'remifentanil_20_rate',
         'remifentanil_50_rate', 'rocuronium_rate']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def drug_rates(prop_mg_s, remi_ug_s):
    """Equivalent mL/h at 20 mg/mL propofol and 20 ug/mL remifentanil.

    No observation is invented for the 50 ug/mL or rocuronium channel.
    """
    rates = np.asarray([prop_mg_s, remi_ug_s], dtype=float)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError('Drug rates must be finite and nonnegative')
    out = np.array([rates[0] * 180., rates[1] * 180., np.nan, np.nan])
    if (out[:2] > 1200).any():
        raise ValueError('Rate exceeds the notebook input limit: 1200 equivalent mL/h')
    return out


class Histogram:
    """Strictly lower-bin percentile, with the notebook SafeHistogram clamp."""
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.bins = np.zeros(1000, dtype=np.int64)
        self.total = 0

    def index(self, x):
        return min(999, max(0, math.floor((x-self.lo)/(self.hi-self.lo)*1000)))

    def percentile(self, x):
        return float(self.bins[:self.index(x)].sum()) / self.total * 100 if self.total else 0.

    def learn(self, x):
        self.bins[self.index(x)] += 1
        self.total += 1


class SPIState:
    """Causal equivalent of notebook cell 21 (Continuous Fixed).

    The inclusive first 300 s of valid PPGA/HBI calibrate a fixed median.
    Up to and including the boundary, use the original normalization. Only
    subsequent samples use the fixed mapping. HBI and smoothing are unchanged.
    """
    def __init__(self, normalization=NORMALIZATION):
        if normalization not in ('continuous_fixed', 'original'):
            raise ValueError('normalization must be continuous_fixed or original')
        self.normalization = normalization
        self.calibration_start = self.calibration_end = None
        self.calibration_values = []
        self.reference = None
        self.calibration_error = None
        self.normalization_active = False
        self.hp, self.hh = Histogram(0, 100), Histogram(240, 2000)
        self.queue = deque()
        self.previous = self.state = None

    def update(self, t, ppga, hbi):
        valid = np.isfinite([ppga, hbi]).all() and ppga >= 0 and 240 <= hbi <= 2000
        if not valid:
            self.queue.clear()
            self.previous = self.state = None
            return (np.nan,) * 4
        pn = .70 * self.hp.percentile(ppga) + 30 * ndtr((ppga-1)/.2)
        hn = .70 * self.hh.percentile(hbi) + 30 * ndtr((hbi-700)/100)
        self.hp.learn(ppga)
        self.hh.learn(hbi)
        if self.normalization == 'continuous_fixed':
            if self.calibration_start is None:
                self.calibration_start = float(t)
                self.calibration_end = float(t) + CALIBRATION_SECONDS
            if t <= self.calibration_end:
                self.calibration_values.append(float(ppga))
            else:
                if self.reference is None:
                    if len(self.calibration_values) < MIN_CALIBRATION_POINTS:
                        self.calibration_error = 'Insufficient calibration points (need >=20 in first 300 s)'
                    else:
                        median = float(np.median(self.calibration_values))
                        if not np.isfinite(median) or median <= 0:
                            self.calibration_error = 'Invalid PPGA calibration median (must be positive)'
                        else:
                            self.reference = median
                    if self.calibration_error:
                        self.queue.clear()
                        self.previous = self.state = None
                        return (np.nan,) * 4
                pn = 100.0 * ppga / (ppga + self.reference)
                self.normalization_active = True
        raw = float(np.clip(100-.7*pn-.3*hn, 0, 100))
        if self.previous is not None and t-self.previous > 5+1e-6:
            self.queue.clear()
            self.previous = self.state = None
        self.queue.append((t, raw))
        while self.queue and self.queue[0][0] < t-5:
            self.queue.popleft()
        median = float(np.median([x[1] for x in self.queue]))
        if self.state is None:
            self.state = median
        else:
            self.state += -np.expm1(-(t-self.previous)/5) * (median-self.state)
        self.previous = t
        return raw, float(self.state), float(pn), float(hn)


def encode_block(a, observed, age, mean, std, *, log=False):
    a = np.asarray(a, dtype=float)
    valid = np.isfinite(a)
    if log:
        a = np.log1p(np.where(valid, a, 0))
    mean, std = np.asarray(mean), np.asarray(std)
    z = np.where(valid, (a-mean)/std, 0)
    never = ~np.isfinite(age)
    log_age = np.log1p(np.maximum(np.where(never, 0, age), 0))
    return np.concatenate([z, observed, log_age, never.astype(float)]).astype(np.float32)


def validate_metadata(m):
    if m.get('schema') != 'art-spi-bdrug-v1':
        raise ValueError('Unsupported bundle schema')
    c, n = m['config'], m['norm']
    expected = dict(input_dim=28, bin_s=5, steps=24, horizon=6,
                    include_drug=True, include_patient=False,
                    use_missingness=True, input_policy='limited_locf')
    for key, value in expected.items():
        if c.get(key) != value:
            raise ValueError(f'Unsupported B_drug configuration: {key}={c.get(key)!r}')
    for key in ['min_input_coverage', 'drug_coverage']:
        if not 0 <= c[key] <= 1:
            raise ValueError(f'Invalid {key}')
    mu = list(n['input_mean']) + [n['extra_statistics'][k]['mean'] for k in DRUGS]
    sd = list(n['input_std']) + [n['extra_statistics'][k]['std'] for k in DRUGS]
    if len(mu) != 7 or len(sd) != 7 or not np.isfinite(mu+sd).all() or min(sd) <= 0:
        raise ValueError('Invalid training normalization')
    if not np.isfinite([n['target_mean'], n['target_std']]).all() or n['target_std'] <= 0:
        raise ValueError('Invalid target normalization')


class Bundle:
    def __init__(self, path, *, allow_test_fixture=False):
        import torch
        self.path = Path(path)
        self.meta = json.loads((self.path/'metadata.json').read_text())
        self.metadata_sha256 = sha256(self.path/'metadata.json')
        validate_metadata(self.meta)
        if self.meta.get('test_fixture') and not allow_test_fixture:
            raise ValueError('Test fixture is not a trained SPI model')
        if sha256(self.path/'model.ts') != self.meta['model_sha256']:
            raise ValueError('Model checksum mismatch')
        with (self.path/'model.ts').open('rb') as model:
            self.model = torch.jit.load(model, map_location='cpu').eval()
        self.config, self.norm = self.meta['config'], self.meta['norm']
        if not self.meta.get('test_fixture'):
            refpath = self.path/'parity_reference.npz'
            if sha256(refpath) != self.meta['parity_reference_sha256']:
                raise ValueError('Parity reference checksum mismatch')
            with np.load(refpath, allow_pickle=False) as reference, torch.inference_mode():
                actual = self.model(torch.from_numpy(reference['inputs'])).numpy()
                np.testing.assert_allclose(actual, reference['predictions'], rtol=1e-5, atol=1e-6)

    def predict(self, history):
        import torch
        x = np.asarray(history, dtype=np.float32)
        if x.shape != (24, 28) or not np.isfinite(x).all():
            raise ValueError('Expected finite history [24,28]')
        with torch.inference_mode():
            y = self.model(torch.from_numpy(x[None].copy())).cpu().numpy()
        if y.shape != (1, 6) or not np.isfinite(y).all():
            raise RuntimeError('Invalid B_drug model output')
        return y[0] * self.norm['target_std'] + self.norm['target_mean']


@dataclass(frozen=True)
class SPIResult:
    time_s: float
    ppga: float
    hbi_ms: float
    spi_raw: float
    spi: float
    valid: bool
    origin_time_s: float
    reason: str
    normalization: str = NORMALIZATION
    normalization_active: bool = False
    ppga_reference: float = np.nan
    calibration_end_s: float = np.nan
    calibration_points: int = 0
    ppga_norm: float = np.nan
    hbi_norm: float = np.nan


class OnlineSPI:
    """Consumes complete 1 s samples; forecasts at t and uses that PPGA at t+5.

    No future physiology is fed into the predictor. Current HR is used only at
    the target time to compute HBI. Histograms are separate for every episode.
    """
    def __init__(self, bundle, start_time=600, *, normalization=NORMALIZATION):
        self.bundle, self.cfg, self.norm = bundle, bundle.config, bundle.norm
        self.last_time = start_time
        self.seconds = []
        self.history = deque(maxlen=self.cfg['steps'])
        self.coverage = deque(maxlen=self.cfg['steps'])
        self.last_value = np.full(7, np.nan)
        self.last_observed = np.full(7, np.nan)
        self.last_hr = self.last_hr_time = np.nan
        self.pending = None
        self.state = SPIState(normalization=normalization)
        self.last = SPIResult(start_time, np.nan, np.nan, np.nan, np.nan, False, np.nan, 'warming_up', normalization=normalization)

    def push(self, time_s, bis, map_mmhg, hr_bpm, prop_mg_s, remi_ug_s):
        if not np.isfinite(time_s) or time_s != self.last_time+1:
            raise ValueError('SPI requires consecutive 1 s samples; reset at episode boundaries')
        rates = drug_rates(prop_mg_s, remi_ug_s)
        core = np.array([map_mmhg, hr_bpm, bis], dtype=float)
        # No additional clipping: the notebook feeds numeric physiology as recorded.
        if np.isfinite(hr_bpm) and 30 <= hr_bpm <= 250:
            self.last_hr, self.last_hr_time = hr_bpm, time_s
        h = self.last_hr if time_s-self.last_hr_time <= 30 else np.nan
        self.seconds.append((time_s, np.r_[core, rates], h))
        self.last_time = time_s
        if len(self.seconds) < 5:
            return None
        values = np.stack([x[1] for x in self.seconds])
        raw = np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else np.nan
                        for v in values[:, :3].T] + values[-1, 3:].tolist())
        observed = np.isfinite(raw)
        self.last_value[observed] = raw[observed]
        self.last_observed[observed] = time_s
        # Unknown last pump sample blocks forward filling, as in resample(method='last').
        self.last_value[3:][~observed[3:]] = np.nan
        age = time_s-self.last_observed
        a = np.where(age <= 30, self.last_value, np.nan)
        support = np.isfinite(a)
        n = self.norm
        xc = encode_block(a[:3], observed[:3], age[:3], n['input_mean'], n['input_std'])
        extra = n['extra_statistics']
        xd = encode_block(a[3:], observed[3:], age[3:],
                          [extra[k]['mean'] for k in DRUGS],
                          [extra[k]['std'] for k in DRUGS], log=True)
        self.history.append(np.r_[xc, xd])
        self.coverage.append(support)
        hrs = np.array([x[2] for x in self.seconds])
        hbi = 60000/hrs.mean() if np.isfinite(hrs).all() and hrs.mean() > 0 else np.nan
        ppga, origin = np.nan, np.nan
        reason = 'warming_up' if len(self.history) < self.cfg['steps'] else 'no_eligible_forecast'
        if self.pending is not None:
            target, ppga, origin = self.pending
            if target != time_s:
                raise RuntimeError('Forecast timestamp mismatch')
            reason = 'invalid_ppga_or_hbi'
        raw_spi, spi, pn, hn = self.state.update(time_s, ppga, hbi)
        valid = bool(np.isfinite(spi))
        if self.state.calibration_error:
            reason = 'invalid_calibration: ' + self.state.calibration_error
        st = self.state
        self.last = SPIResult(time_s, ppga, hbi, raw_spi, spi, valid, origin,
                              'ok' if valid else reason, st.normalization,
                              st.normalization_active,
                              st.reference if st.reference is not None else np.nan,
                              st.calibration_end if st.calibration_end is not None else np.nan,
                              len(st.calibration_values), pn, hn)
        self.pending = None
        if len(self.history) == self.cfg['steps']:
            coverage = np.array(self.coverage)
            nc = math.ceil(self.cfg['min_input_coverage']*self.cfg['steps']-1e-9)
            nd = math.ceil(self.cfg['drug_coverage']*self.cfg['steps']-1e-9)
            both = coverage[:, 3] & (coverage[:, 4] | coverage[:, 5])
            if (coverage[:, :3].sum(0) >= nc).all() and both.sum() >= nd:
                prediction = float(self.bundle.predict(np.stack(self.history))[0])
                self.pending = (time_s+5, prediction if prediction >= 0 else np.nan, time_s)
        self.seconds.clear()
        return self.last
