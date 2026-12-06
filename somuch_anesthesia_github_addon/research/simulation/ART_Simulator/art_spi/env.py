"""Gymnasium environment. Action limits and research reward are explicit inputs."""
from dataclasses import dataclass, asdict
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from art_sim import case_ids
from .core import Bundle, drug_rates, CONTROL_START_SEC, WARMUP_SECONDS, CONTROL_SECONDS, NORMALIZATION
from .simulator import SPISimulator


@dataclass(frozen=True)
class RewardConfig:
    bis_target: float
    spi_target: float
    map_floor: float
    bis_scale: float
    spi_scale: float
    map_scale: float
    bis_weight: float
    spi_weight: float
    map_weight: float
    action_change_weight: float
    invalid_penalty: float

    def __post_init__(self):
        if not np.isfinite(list(asdict(self).values())).all():
            raise ValueError('Reward parameters must be finite')
        if min(self.bis_scale, self.spi_scale, self.map_scale) <= 0:
            raise ValueError('Reward scales must be positive')
        if min(self.bis_weight, self.spi_weight, self.map_weight,
               self.action_change_weight, self.invalid_penalty) < 0:
            raise ValueError('Reward weights and penalty must be nonnegative')


class ARTSPEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, bundle, *, action_high, reward, split='train', ids=None,
                 attenuation=.10, max_episode_steps=None):
        self.bundle = bundle if isinstance(bundle, Bundle) else Bundle(bundle)
        self.ids = list(case_ids(split) if ids is None else ids)
        if not self.ids or not set(self.ids).issubset(set(case_ids(split))):
            raise ValueError('Case IDs must belong to the requested split')
        self.split = split
        self.high = np.asarray(action_high, dtype=np.float64)
        if self.high.shape != (2,) or not np.isfinite(self.high).all() or (self.high <= 0).any():
            raise ValueError('Supply positive action_high [prop mg/s, remi ug/s]')
        drug_rates(*self.high)
        self.reward_config = reward if isinstance(reward, RewardConfig) else RewardConfig(**reward)
        self.attenuation = attenuation
        if max_episode_steps is not None and (not isinstance(max_episode_steps, int) or max_episode_steps < 1):
            raise ValueError('max_episode_steps must be a positive integer')
        self.max_episode_steps = max_episode_steps
        self.action_space = spaces.Box(0., 1., shape=(2,), dtype=np.float32)
        # BIS, MAP, HR, SPI, SPI-valid, elapsed, last two rates, all scaled.
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(8,), dtype=np.float32)
        self.sim = None
        self.finished = True

    def _obs(self):
        o = self.sim.observation
        x = np.array([o.bis/100, o.map_mmhg/100, o.hr_bpm/100,
                      o.spi/100 if o.spi_valid else 0., float(o.spi_valid),
                      (o.maintenance_sec-CONTROL_START_SEC)/CONTROL_SECONDS, *self.previous_action], dtype=np.float32)
        if not np.isfinite(x).all():
            raise FloatingPointError('Nonfinite simulator physiology')
        return x

    def _info(self):
        return dict(caseid=self.caseid, split=self.split,
                    observation=asdict(self.sim.observation),
                    applied_rates=self.rates.tolist(), spi_bins=self.sim.last_bins,
                    checkpoint_sha256=self.bundle.meta['checkpoint_sha256'],
                    warmup_seconds=WARMUP_SECONDS, control_start_sec=CONTROL_START_SEC,
                    normalization=NORMALIZATION)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        self.caseid = int(options['caseid']) if 'caseid' in options else int(self.np_random.choice(self.ids))
        if self.caseid not in self.ids:
            raise ValueError('Requested case is outside this environment split')
        simulator_seed = int(self.np_random.integers(0, 2**31-1))
        self.sim = SPISimulator(self.caseid, self.bundle, seed=simulator_seed, attenuation=self.attenuation)
        self.sim.warmup()
        self.rates = np.asarray(self.sim.handoff_rates)
        # Handoff infusion during burn-in is prescribed by ART, not the policy.
        self.previous_action = self.rates/self.high
        self.steps = 0
        self.finished = False
        return self._obs(), self._info()

    def step(self, action):
        if self.finished:
            raise RuntimeError('Call reset before stepping a new/finished episode')
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (2,) or not np.isfinite(action).all() or ((action < 0) | (action > 1)).any():
            raise ValueError('Action must be finite [2] in [0,1]')
        self.rates = action*self.high
        self.sim.step(prop_mg_s=self.rates[0], remi_ug_s=self.rates[1])
        o, r = self.sim.observation, self.reward_config
        valid = all(b['valid'] for b in self.sim.last_bins)
        if valid:
            spi_loss = np.mean([((b['spi']-r.spi_target)/r.spi_scale)**2 for b in self.sim.last_bins])
            reward = -(r.bis_weight*((o.bis-r.bis_target)/r.bis_scale)**2
                       + r.spi_weight*spi_loss
                       + r.map_weight*(max(0., r.map_floor-o.map_mmhg)/r.map_scale)**2
                       + r.action_change_weight*float(np.mean((action-self.previous_action)**2)))
        else:
            reward = -r.invalid_penalty
        self.previous_action = action.copy()
        self.steps += 1
        # 3600 s is data-horizon exhaustion, not a physiological terminal event.
        terminated = not valid
        truncated = bool(self.sim.done or (self.max_episode_steps is not None and self.steps >= self.max_episode_steps))
        self.finished = terminated or truncated
        info = self._info()
        info['stop_reason'] = 'invalid_spi' if terminated else ('time_limit' if truncated else None)
        return self._obs(), float(reward), terminated, truncated, info
