import numpy as np
import pytest
from art_spi.core import SPIState, OnlineSPI, CONTROL_START_SEC
from art_spi.env import ARTSPEnv
from art_sim import case_ids
from tests.reference import notebook as original
from tests.reference import continuous_notebook as reference
from tests.test_spi import research_reward


def test_continuous_matches_uploaded_notebook_with_gaps():
    rng = np.random.default_rng(59)
    times = np.arange(0, 1000, 5, dtype=float)
    ppga = rng.uniform(.1, 4, len(times))
    hbi = rng.uniform(300, 1800, len(times))
    ppga[:4] = np.nan
    ppga[12:18] = np.nan
    ppga[130:134] = np.nan
    hbi[150] = 2100
    raw0, pn0, hn = original.calculate_spi(ppga, hbi)
    valid = np.isfinite(raw0)
    cal_start = times[np.flatnonzero(valid)[0]]
    cal_end = cal_start + 300
    median = np.median(ppga[valid & (times >= cal_start) & (times <= cal_end)])
    pn = reference.continuous_normalization(ppga, median)
    pn[~valid] = np.nan
    pn = np.where(times > cal_end, pn, pn0)
    raw = reference.calculate_spi_from_norm(pn, hn)
    smooth = reference.smooth_spi(times, raw)
    state = SPIState()
    actual = np.array([state.update(t, p, h) for t, p, h in zip(times, ppga, hbi)])
    np.testing.assert_allclose(actual, np.c_[raw, smooth, pn, hn], atol=1e-12, rtol=0, equal_nan=True)
    assert state.reference == median
    assert state.calibration_end == cal_end


def test_reference_frozen_and_no_future_calibration():
    a, b = SPIState(), SPIState()
    for t in range(0, 301, 5):
        np.testing.assert_array_equal(a.update(t, 2, 800), b.update(t, 2, 800))
    assert a.reference is None and not a.normalization_active
    assert len(a.calibration_values) == 61
    assert a.update(305, .5, 800)[2] == 20
    assert b.update(305, 8, 800)[2] == 80
    for t in range(310, 1001, 5):
        a.update(t, .1, 800)
        b.update(t, 100, 800)
    assert a.reference == b.reference == 2
    assert len(a.calibration_values) == len(b.calibration_values) == 61
    fresh = SPIState()
    assert fresh.reference is None and fresh.calibration_values == []


@pytest.mark.parametrize('kind', ['too_few', 'zero_reference'])
def test_bad_calibration_fails_without_extension(kind):
    state = SPIState()
    for t in range(0, 301, 5):
        p = (1 if t < 50 else np.nan) if kind == 'too_few' else 0
        state.update(t, p, 800)
    assert np.isnan(state.update(305, 2, 800)).all()
    assert state.calibration_error and not state.normalization_active
    assert np.isnan(state.update(900, 2, 800)).all()
    assert state.calibration_end == 300


def test_rl_starts_after_calibration_and_resets_per_episode(bundle):
    env = ARTSPEnv(bundle, action_high=[.5,.5], reward=research_reward(),
                   ids=[case_ids('train')[0]], max_episode_steps=1)
    obs, info = env.reset(seed=123)
    state = env.sim.engine.state
    assert env.sim.observation.maintenance_sec == CONTROL_START_SEC == 1030
    assert info['warmup_seconds'] == 430 and info['normalization'] == 'continuous_fixed'
    assert state.normalization_active and state.reference > 0
    assert state.calibration_end == 1025 and len(state.calibration_values) == 61
    assert obs[5] == 0
    fixed = state.reference
    obs, reward, terminated, truncated, info = env.step(np.array([.3,.2]))
    assert not terminated and truncated and np.isfinite(reward)
    assert env.sim.engine.state.reference == fixed
    assert [x['time_s'] for x in info['spi_bins']] == [1035,1040]
    env.reset(seed=123)
    assert env.sim.engine.state is not state
    assert env.sim.engine.state.reference == fixed
    env.close()
