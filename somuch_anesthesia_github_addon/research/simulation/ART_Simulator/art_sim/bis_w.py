"""Read the release's BIS residuals on the existing hemodynamic donor clock."""

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from .bis_model import advance_mass
from .hemodynamics import HemodynamicModel


DATA = Path(__file__).resolve().parents[1] / "data"
MODE = "joint_bis_map_hr"
ROWS_PER_WINDOW = 60


class JointBISBank:
    def __init__(self, path):
        with Path(path).open("rb") as handle:
            self.sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            self.values = {}
            self.starts = {}
            with np.load(handle, allow_pickle=False) as bank, np.load(
                DATA / "training_W.npz", allow_pickle=False
            ) as hemo:
                for donor in bank["donors"]:
                    donor = int(donor)
                    residuals = bank[f"{donor}_values"]
                    starts = bank[f"{donor}_starts"]
                    original = hemo[f"{donor}_w"]
                    original_starts = hemo[f"{donor}_starts"]
                    if (residuals.shape != (len(original),) or starts.ndim != 1 or not len(starts)
                            or starts.dtype.kind not in "iu"
                            or not np.isin(starts, original_starts).all()):
                        raise ValueError(f"Invalid BIS/MAP/HR row alignment for donor {donor}")
                    if not np.isfinite(residuals[starts[:, None] + np.arange(ROWS_PER_WINDOW)]).all():
                        raise ValueError(f"Missing BIS residual in a selected window for donor {donor}")
                    residuals.setflags(write=False)
                    starts.setflags(write=False)
                    self.values[donor] = residuals
                    self.starts[donor] = starts
        if not self.starts:
            raise ValueError("No joint BIS/MAP/HR donors are available")


@lru_cache(maxsize=1)
def default_joint_bank():
    return JointBISBank(DATA / "training_BIS_W.npz")


def warmup_hr(state, seconds):
    """Propagate the known fixed-infusion prefix without touching episode state."""
    hemo = HemodynamicModel(*state["hemo_init"])
    hemo.state = state["hemo_state"].copy()
    nominal = state["nominal_state"]
    prop = nominal["x"].copy()
    remi = state["remi_x"].copy()
    prefix = []
    for elapsed in range(1, seconds + 1):
        cp_prop = prop[0, 0] / state["pop"]["V1"]
        cp_remi = remi[0, 0] / state["remi_pars"]["V1"][0]
        hemo.step(cp_prop, cp_remi, 1)
        advance_mass(prop, state["last_prop_rate"], nominal["params"], nominal["coeff"])
        advance_mass(remi, state["last_remi_rate"], state["remi_pars"], state["remi_coeff"])
        if elapsed >= seconds - 34:
            hr = state["B_HR"] * hemo.output()[0] / state["hemo_ref"][1]
            prefix.append((elapsed, hr, remi[3, 0]))
    return np.asarray(prefix).T


def warmup_donor(hemo_bank, candidates, chosen, state, seconds, rate):
    """Keep the usual matching draw when its predicted HBI can start control."""
    elapsed, baseline, ce = warmup_hr(state, seconds)
    offsets = elapsed.astype(int) // 10
    required = elapsed >= seconds - 4

    def supported(donor, start):
        rows = offsets + start
        hr_residual = hemo_bank[f"{donor}_w"][rows, 1]
        donor_ce = hemo_bank[f"{donor}_ce"][rows]
        magnitude = hemo_bank[f"{donor}_s"][rows]
        hr = baseline + hr_residual - rate * np.tanh(ce - donor_ce) / np.tanh(1) * magnitude
        last_valid = np.maximum.accumulate(np.where((30 <= hr) & (hr <= 250), elapsed, -np.inf))
        return np.all((elapsed - last_valid)[required] <= 30)

    if supported(*chosen):
        return chosen
    alternatives = sorted((error, int(donor), int(start))
                          for donor, starts, errors in candidates
                          for start, error in zip(starts, errors, strict=True))
    for _, donor, start in alternatives:
        if supported(donor, start):
            return donor, start
    raise RuntimeError("No joint donor supports target-time HBI at the end of the fixed SPI warmup")
