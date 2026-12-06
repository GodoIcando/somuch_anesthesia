"""Su 2023 mechanism-based haemodynamic model, implemented the AReS way.

Inputs are plasma concentrations from the same PK state used for BIS:
Cp_prop [ug/mL] and Cp_remi [ng/mL].

Project decisions:
- 2026-11-03: structure follows AReS / Su 2023, propofol-remifentanil interaction kept.
- 2026-11-17 / 11-24 (stage 0-d): the default follows the AReS implementation that the
  HemoPKPD Exp2 notebook verified (cells 6 and 10):
    * the time-dependent effect (TDE) does NOT decay: TDE_HR = base_hr * LTDE_HR and
      TDE_SV = base_sv * LTDE_SV stay constant;
    * I2 initialisation: base_hr = hr0 / (1 + LTDE_HR), base_sv = sv0 / (1 + LTDE_SV),
      base_tpr = map0 / (hr0 * sv0), so the drug-free state is an exact equilibrium;
    * the AReS one-sided clipping of drug effects (propofol effects >= -0.999,
      remifentanil effects <= 0.999);
    * 4th-order Runge-Kutta with a 1-s step.
  The 2026-11-03 Su 2023 variant (TDE decays from propofol onset, symmetric clipping,
  Euler step) is kept for reproduction: HemodynamicModel(..., **SU2023_1103).
- Three GPDI coefficients can be changed per patient (the Exp2 PF2 parameters):
  emax_remi_tpr, sl_remi_hr, emax_prop_tpr (keys of `params`).

References: Su H, et al. Br J Anaesth 2023;131:222-233.
AReS: github.com/ManuMerlo/AReS-Anesthesia-Response-Simulator (python/AReS).
"""
import math

import numpy as np

SU2023 = {
    "kout": 0.072,            # 1/min
    "k_tde": 0.067,           # 1/min
    "base_sv": 82.2,          # mL
    "base_hr": 56.1,          # beats/min
    "base_tpr": 0.0163,       # mmHg min/mL
    "fb": 0.661,
    "hr_sv": 0.312,
    "ltde_sv": 0.0899,
    "ltde_hr": 0.121,
    "ec50_prop_tpr": 3.21,    # ug/mL
    "emax_prop_tpr": -0.778,
    "gamma_prop_tpr": 1.83,
    "ec50_prop_sv": 0.44,     # ug/mL
    "emax_prop_sv": -0.154,
    "age_emax_sv": 0.0333,
    "ec50_remi_tpr": 4.59,    # ng/mL
    "emax_remi_tpr": -1.0,
    "sl_remi_hr": 0.0327,
    "sl_remi_sv": 0.0581,
    "int_tpr": 1.0,
    "int_hr": -0.119,
    "ec50_int_hr": 0.196,     # ug/mL
    "int_sv": -0.212,
}

# Settings that reproduce the 2026-11-03 validation (experiments/2026-11-03_bis_hemo_validation).
SU2023_1103 = {"tde_decay": True, "clip": "symmetric", "integrator": "euler"}

_LIMIT = 0.999


class HemodynamicModel:
    """One patient. State: TPR, SV*, HR*, TDE_SV, TDE_HR.

    hr0, map0 and sv0 are the apparent pre-drug baselines (I2 initialisation). When they
    are omitted, the Su 2023 population values are used.

    tde_decay  : False (AReS, default) keeps TDE constant; True lets it decay from propofol onset.
    clip       : "ares" (default, one-sided as in AReS) or "symmetric" (+-0.999, 11-03 variant).
    integrator : "rk4" (default) or "euler".
    """

    def __init__(self, age, hr0=None, map0=None, sv0=None, params=None,
                 interaction=True, tde_decay=False, clip="ares", integrator="rk4"):
        self.p = dict(SU2023)
        if params is not None:
            self.p.update(params)
        if clip not in ("ares", "symmetric"):
            raise ValueError("clip must be 'ares' or 'symmetric'")
        if integrator not in ("rk4", "euler"):
            raise ValueError("integrator must be 'rk4' or 'euler'")
        self.age = float(age)
        self.interaction = 1.0 if interaction else 0.0
        self.tde_decay = bool(tde_decay)
        self.clip = clip
        self.integrator = integrator
        p = self.p

        a_hr = p["base_hr"] * (1 + p["ltde_hr"]) if hr0 is None else float(hr0)
        a_sv = p["base_sv"] * (1 + p["ltde_sv"]) if sv0 is None else float(sv0)
        self.base_hr = a_hr / (1 + p["ltde_hr"])
        self.base_sv = a_sv / (1 + p["ltde_sv"])
        if map0 is None:
            self.base_tpr = p["base_tpr"]
        else:
            self.base_tpr = float(map0) / (a_hr * a_sv)

        self.a_hr = a_hr
        self.a_sv = a_sv
        self.a_map = a_hr * a_sv * self.base_tpr
        self.emax_prop_sv = p["emax_prop_sv"] * math.exp(
            p["age_emax_sv"] * (self.age - 35.0)
        )
        self.state = np.array(
            [
                self.base_tpr,
                self.base_sv,
                self.base_hr,
                self.base_sv * p["ltde_sv"],
                self.base_hr * p["ltde_hr"],
            ],
            dtype=float,
        )

    def effects(self, cp_prop, cp_remi):
        """Return E_prop,TPR, E_prop,SV, E_remi,TPR, E_remi,SV, E_remi,HR."""
        p = self.p
        cp_prop = max(float(cp_prop), 0.0)
        cp_remi = max(float(cp_remi), 0.0)
        f = self.interaction
        hill_prop = cp_prop ** p["gamma_prop_tpr"] / (
            p["ec50_prop_tpr"] ** p["gamma_prop_tpr"]
            + cp_prop ** p["gamma_prop_tpr"]
        )
        remi_frac = cp_remi / (p["ec50_remi_tpr"] + cp_remi)
        prop_sv_frac = cp_prop / (p["ec50_prop_sv"] + cp_prop)
        prop_hr_frac = cp_prop / (p["ec50_int_hr"] + cp_prop)

        e_prop_tpr = (p["emax_prop_tpr"] + f * p["int_tpr"] * remi_frac) * hill_prop
        e_prop_sv = self.emax_prop_sv * prop_sv_frac
        e_remi_tpr = p["emax_remi_tpr"] * remi_frac
        e_remi_sv = (p["sl_remi_sv"] + f * p["int_sv"] * prop_sv_frac) * cp_remi
        e_remi_hr = (p["sl_remi_hr"] + f * p["int_hr"] * prop_hr_frac) * cp_remi
        if self.clip == "ares":
            return (max(e_prop_tpr, -_LIMIT), max(e_prop_sv, -_LIMIT),
                    min(e_remi_tpr, _LIMIT), min(e_remi_sv, _LIMIT), min(e_remi_hr, _LIMIT))
        return tuple(
            float(np.clip(x, -_LIMIT, _LIMIT))
            for x in (e_prop_tpr, e_prop_sv, e_remi_tpr, e_remi_sv, e_remi_hr)
        )

    def _observe(self, state):
        tpr, sv_star, hr_star, tde_sv, tde_hr = state
        hr = hr_star + tde_hr
        if hr <= 0:
            raise FloatingPointError("haemodynamic state became invalid")
        sv = (sv_star + tde_sv) * (1.0 - self.p["hr_sv"] * math.log(hr / self.a_hr))
        map_ = hr * sv * tpr
        return hr, sv, map_, tpr, map_ / self.a_map

    def output(self):
        """Return HR, SV, MAP, TPR, RMAP from the current state."""
        return self._observe(self.state)

    def _rhs(self, state, effects, decay):
        p = self.p
        kout = p["kout"] / 60.0
        rmap = self._observe(state)[4]
        fb = max(rmap, 1e-6) ** (-p["fb"])
        e_prop_tpr, e_prop_sv, e_remi_tpr, e_remi_sv, e_remi_hr = effects
        tpr, sv_star, hr_star, tde_sv, tde_hr = state
        return np.array([
            kout * (self.base_tpr * fb * (1 + e_prop_tpr) - tpr * (1 - e_remi_tpr)),
            kout * (self.base_sv * fb * (1 + e_prop_sv) - sv_star * (1 - e_remi_sv)),
            kout * (self.base_hr * fb - hr_star * (1 - e_remi_hr)),
            decay * tde_sv,
            decay * tde_hr,
        ])

    def step(self, cp_prop, cp_remi, dt_sec=1.0, propofol_started=True):
        """Advance dt_sec with the concentrations held constant over the step."""
        effects = self.effects(cp_prop, cp_remi)
        decay = -self.p["k_tde"] / 60.0 if (self.tde_decay and propofol_started) else 0.0
        y = self.state
        if self.integrator == "euler":
            y = y + dt_sec * self._rhs(y, effects, decay)
        else:
            k1 = self._rhs(y, effects, decay)
            k2 = self._rhs(y + 0.5 * dt_sec * k1, effects, decay)
            k3 = self._rhs(y + 0.5 * dt_sec * k2, effects, decay)
            k4 = self._rhs(y + dt_sec * k3, effects, decay)
            y = y + dt_sec * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if not np.isfinite(y).all() or np.min(y[:3]) <= 0:
            raise FloatingPointError("haemodynamic state became invalid")
        self.state = y
        return self.output()

    def simulate(self, cp_prop, cp_remi, dt_sec=1.0):
        """Run over arrays. With tde_decay=True, TDE starts to decay once Cp_prop > 0.

        Output at index k uses input from index k-1, matching population_run.
        """
        cp_prop = np.asarray(cp_prop, float)
        cp_remi = np.asarray(cp_remi, float)
        out = np.zeros((len(cp_prop), 5))
        out[0] = self.output()
        started = bool(cp_prop[0] > 0)
        for k in range(1, len(cp_prop)):
            started = started or bool(cp_prop[k - 1] > 0)
            out[k] = self.step(cp_prop[k - 1], cp_remi[k - 1], dt_sec, started)
        return {
            "HR": out[:, 0],
            "SV": out[:, 1],
            "MAP": out[:, 2],
            "TPR": out[:, 3],
            "RMAP": out[:, 4],
        }
