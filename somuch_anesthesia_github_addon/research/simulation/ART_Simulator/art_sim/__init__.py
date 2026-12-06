"""Public interface for the ART maintenance-phase research simulator."""
from dataclasses import dataclass
from functools import lru_cache
import math
from numbers import Integral
from pathlib import Path

import pandas as pd

from .replay import Replay

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED = 20261202


@lru_cache(maxsize=1)
def _cases():
    return pd.read_csv(ROOT / "cases.csv").set_index("caseid")


def case_ids(split=None):
    cases = _cases()
    if split is not None:
        if split not in {"train", "dev", "test"}:
            raise ValueError("split must be train, dev or test")
        cases = cases[cases.split == split]
    return cases.index.to_list()


@dataclass(frozen=True)
class Observation:
    maintenance_sec: int
    bis: float
    map_mmhg: float
    hr_bpm: float


class Simulator:
    """One episode, initialized at maintenance second 600. step advances 10 seconds."""
    def __init__(self, caseid, *, seed=DEFAULT_SEED, attenuation=0.10, bis_w=None, bis_w_gain=1.0,
                 spi_warmup_seconds=0):
        if not isinstance(caseid, Integral) or caseid not in _cases().index:
            raise ValueError("Select an integrated case ID from cases.csv")
        if attenuation not in (0, 0.05, 0.10, 0.15):
            raise ValueError("attenuation must be 0, 0.05, 0.10 or 0.15")
        if not math.isfinite(bis_w_gain) or bis_w_gain < 0:
            raise ValueError("BIS residual gain must be finite and nonnegative")
        self._replay = Replay(int(caseid), seed=seed, rate=attenuation,
                              bis_w=bis_w, bis_w_gain=bis_w_gain, spi_warmup_seconds=spi_warmup_seconds)
        state = self._replay.s
        self.handoff_rates = (state["last_prop_rate"], state["last_remi_rate"])
        self.observation = Observation(600, self._replay.bis_output(), *self._replay.last_y)

    @property
    def done(self):
        return self.observation.maintenance_sec == 3600

    def step(self, *, prop_mg_s, remi_ug_s, samples=None):
        if self.done:
            raise RuntimeError("Episode finished at maintenance second 3600")
        prop, remi = float(prop_mg_s), float(remi_ug_s)
        if not all(math.isfinite(x) and x >= 0 for x in (prop, remi)):
            raise ValueError("Rates must be finite and nonnegative")
        values = self._replay.step(prop, remi, samples=samples)
        self.observation = Observation(self._replay.t, *values)
        return self.observation
