"""Run one case to CSV. Optionally supply a schedule instead of holding initial rates."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from art_sim import DEFAULT_SEED, Simulator


def rollout(caseid, seed=DEFAULT_SEED, attenuation=0.10, actions=None):
    sim = Simulator(caseid, seed=seed, attenuation=attenuation)
    if actions is None:
        schedule = [sim.handoff_rates] * 300
    else:
        required = ["start_maintenance_sec", "prop_mg_s", "remi_ug_s"]
        if not set(required).issubset(actions.columns) or not 1 <= len(actions) <= 300:
            raise ValueError(f"Supply 1 to 300 rows with columns {required}")
        if not np.array_equal(actions.start_maintenance_sec, np.arange(len(actions))*10 + 600):
            raise ValueError("Action start times must be 600, 610, ... in order")
        rates = actions[required[1:]].to_numpy(dtype=float)
        if not np.isfinite(rates).all() or (rates < 0).any():
            raise ValueError("Rates must be finite and nonnegative")
        schedule = rates
    rows = [dict(caseid=caseid, **asdict(sim.observation), applied_prop_mg_s=None, applied_remi_ug_s=None)]
    for prop, remi in schedule:
        state = sim.step(prop_mg_s=prop, remi_ug_s=remi)
        rows.append(dict(caseid=caseid, **asdict(state), applied_prop_mg_s=prop, applied_remi_ug_s=remi))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, default=3732)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--attenuation", type=float, default=.10)
    parser.add_argument("--actions", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output.csv"))
    args = parser.parse_args()
    actions = pd.read_csv(args.actions) if args.actions else None
    frame = rollout(args.case, args.seed, args.attenuation, actions)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, index=False)
    print(f"{len(frame)} rows saved to {args.out.resolve()}")
