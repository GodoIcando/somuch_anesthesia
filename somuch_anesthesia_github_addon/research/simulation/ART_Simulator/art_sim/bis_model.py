"""BIS update equations from the pinned RLexp5 revision (2026-10-09)."""


import math
from types import SimpleNamespace

import numpy as np


FIT_PARAMS = ["ke0","V1","Ce50"]
PARAM_NAMES = ["V1","V2","V3","CL","Q2","Q3","ke0","Ce50"]
SURFACE_BETA = 0.0
BOUILLON_REMI_C50_BIS = 19.3
CFG = SimpleNamespace(sigma_bis=8.03, jitter_log_sd=0.02)


def clip_params(pars, pop):
    pars['V1'] = np.clip(pars['V1'], pop['V1'] * 0.1, pop['V1'] * 10)
    pars['ke0'] = np.clip(pars['ke0'], 0.01, 5.0)
    pars['Ce50'] = np.clip(pars['Ce50'], 0.25, 15.0)


def pk_coefficients(pars, dt=1):
    # Per-second mass-transfer rates. Explicit substeps preserve nonnegative mass.
    a = (pars['CL'] + pars['Q2'] + pars['Q3']) / pars['V1'] / 60
    b = pars['Q2'] / pars['V2'] / 60
    d = pars['Q3'] / pars['V3'] / 60
    e = pars['Q2'] / pars['V1'] / 60
    f = pars['Q3'] / pars['V1'] / 60
    ke = pars['ke0'] / 60
    nsub = max(1, int(np.ceil(dt * max(np.max(x) for x in [a, b, d, ke]) / 0.5)))
    return a, b, d, e, f, ke, nsub


def advance_mass(x, u, pars, coeff, dt=1):
    a, b, d, e, f, ke, nsub = coeff
    ds = dt / nsub
    for _ in range(nsub):
        a1, a2, a3 = x[0], x[1], x[2]
        new1 = a1 + ds * (u - a * a1 + b * a2 + d * a3)
        new2 = a2 + ds * (e * a1 - b * a2)
        new3 = a3 + ds * (f * a1 - d * a3)
        x[0], x[1], x[2] = new1, new2, new3
        x[3] += ds * ke * (new1 / pars['V1'] - x[3])
    if not np.isfinite(x).all() or np.min(x) < -1e-8:
        raise FloatingPointError('PK state nonfinite/negative; do not mask numerical failure.')


def bis_surface(ce_prop, ce_remi, pars, pop):
    # Preserve PFexp3's normalized interaction surface; beta=0.
    up = np.maximum(ce_prop, 0) / pars['Ce50']
    ur = max(float(ce_remi), 0) / BOUILLON_REMI_C50_BIS
    total = up + ur
    theta = np.divide(up, total, out=np.zeros_like(up), where=total > 1e-12)
    U = total / np.maximum(1 - SURFACE_BETA*theta + SURFACE_BETA*theta**2, 1e-9)
    gamma = np.where(ce_prop < pars['Ce50'], pop['gamma_low'], pop['gamma_high'])
    return pop['E0'] / (1 + np.power(U, gamma))


def delayed_output(state):
    steps = state['delay_steps']
    lo = int(math.floor(steps))
    frac = steps-lo
    return ((1-frac)*state['ring'][(state['ptr']-lo) % len(state['ring'])]
            + frac*state['ring'][(state['ptr']-lo-1) % len(state['ring'])])


def step_state(state, u, remi_ce, pop, dt=1):
    advance_mass(state['x'], u, state['params'], state['coeff'], dt)
    state['ptr'] = (state['ptr']+1) % len(state['ring'])
    state['ring'][state['ptr']] = bis_surface(state['x'][3], remi_ce, state['params'], pop)
    return delayed_output(state)


def assimilate(state, obs, pop, rng, c):
    y = delayed_output(state)
    lw = np.log(np.maximum(state['weights'], 1e-300)) - 0.5*((obs-y)/c.sigma_bis)**2
    lw -= np.max(lw)
    w = np.exp(lw)
    w /= w.sum()
    ess = 1 / np.sum(w*w)
    n = len(w)
    ix = rng.choice(n, n, replace=True, p=w)
    state['x'] = state['x'][:, ix].copy()
    state['ring'] = state['ring'][:, ix].copy()
    for p in PARAM_NAMES:
        state['params'][p] = state['params'][p][ix].copy()
    # Amount coordinates conserve drug mass when V1 changes; concentration adjusts.
    for p in FIT_PARAMS:
        state['params'][p] *= np.exp(rng.normal(0, c.jitter_log_sd, n))
    clip_params(state['params'], pop)
    state['coeff'] = pk_coefficients(state['params'])
    state['weights'] = np.full(n, 1/n)
    return float(ess)


def dyn_theta_at(traj, t_sec):
    """Offline linear interpolation; t refers to Phase-C elapsed *simulator* time."""
    times = traj.time_sec.to_numpy(float)
    tt = float(np.clip(t_sec, times[0], times[-1]))
    return {p: float(np.interp(tt, times, traj[p].to_numpy(float))) for p in FIT_PARAMS}


def apply_hidden_theta(state, theta, pop):
    # Maintain PK amount states and delayed BIS ring: ONLY change parameters + coefficients.
    assert state["x"].shape[1] == 1, "Hidden plant must have exactly one particle"
    for p in FIT_PARAMS:
        state["params"][p][0] = float(theta[p])
    state["coeff"] = pk_coefficients(state["params"])
