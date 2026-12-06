"""ART facade that preserves its 10 s actions and adds 5 s SPI estimates."""
from dataclasses import asdict, dataclass
import numpy as np
from art_sim import Simulator, DEFAULT_SEED
from art_sim.bis_w import default_joint_bank
from .core import Bundle, OnlineSPI, drug_rates, CONTROL_START_SEC, WARMUP_SECONDS


@dataclass(frozen=True)
class Observation:
    maintenance_sec: int
    bis: float
    map_mmhg: float
    hr_bpm: float
    spi: float
    spi_raw: float
    ppga: float
    hbi_ms: float
    spi_valid: bool
    spi_origin_sec: float
    normalization: str
    normalization_active: bool
    ppga_reference: float
    calibration_end_s: float
    calibration_points: int


class SPISimulator:
    def __init__(self, caseid, bundle, *, seed=DEFAULT_SEED, attenuation=.10, bis_w=True):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.base = Simulator(caseid, seed=seed, attenuation=attenuation,
                              bis_w=default_joint_bank() if bis_w else None,
                              spi_warmup_seconds=WARMUP_SECONDS if bis_w else 0)
        self.engine = OnlineSPI(self.bundle)
        self.handoff_rates = self.base.handoff_rates
        drug_rates(*self.handoff_rates)
        self.last_bins = []
        self.observation = self._observation()

    def _observation(self):
        b, s = self.base.observation, self.engine.last
        return Observation(b.maintenance_sec, b.bis, b.map_mmhg, b.hr_bpm,
                           s.spi, s.spi_raw, s.ppga, s.hbi_ms, s.valid, s.origin_time_s,
                           s.normalization, s.normalization_active, s.ppga_reference,
                           s.calibration_end_s, s.calibration_points)

    @property
    def done(self):
        return self.base.done

    def step(self, *, prop_mg_s, remi_ug_s):
        drug_rates(prop_mg_s, remi_ug_s)  # Reject before mutating ART.
        samples = []
        self.base.step(prop_mg_s=prop_mg_s, remi_ug_s=remi_ug_s, samples=samples)
        self.last_bins = []
        for t, bis, mp, hr in samples:
            result = self.engine.push(t, bis, mp, hr, prop_mg_s, remi_ug_s)
            if result is not None:
                self.last_bins.append(asdict(result))
        self.observation = self._observation()
        return self.observation

    def warmup(self):
        # 120 s input history + 5 s forecast + inclusive 300 s calibration.
        # First continuous-fixed output at 1030 s. Do not extend on failure.
        if self.base.observation.maintenance_sec != 600:
            raise RuntimeError('warmup must be called exactly once at episode start')
        for _ in range(WARMUP_SECONDS // 10):
            self.step(prop_mg_s=self.handoff_rates[0], remi_ug_s=self.handoff_rates[1])
        if not self.observation.spi_valid or not self.observation.normalization_active:
            raise RuntimeError(f'Continuous Fixed is not ready at {CONTROL_START_SEC} s; '
                               f'{self.engine.last.reason}; inspect PPGA/calibration inputs')
        return self.observation
