"""Recalculate report Table 8 from stored test outputs, without the simulator.
Input is the original test archive; only policy-level aggregates are written.
"""
import argparse
import io
from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

POLICIES = ["C-s0", "BIS10-s0", "hold_handoff", "drugs_off"]
BANDS = {"bis": (40, 60), "map": (65, 100), "hr": (50, 100), "spi": (25, 50)}

def summarize(path):
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith("/eval_test/episodes.csv") or n == "eval_test/episodes.csv"]
        if len(names) != 1:
            raise ValueError("Expected one eval_test/episodes.csv")
        prefix = names[0][:-len("episodes.csv")]
        ep = pd.read_csv(io.BytesIO(z.read(names[0])))
        if set(ep.policy) != set(POLICIES) or ep.duplicated(["policy", "caseid", "seed"]).any():
            raise ValueError("Unexpected or duplicate policies/episodes")
        expected = set(map(tuple, ep[["caseid", "seed"]].drop_duplicates().to_numpy()))
        if len(expected) != 42 or ep.caseid.nunique() != 14 or set(ep.seed) != {0, 1, 2}:
            raise ValueError("Expected 14 cases x 3 seeds")
        result = []
        for policy in POLICIES:
            x = ep.loc[ep.policy == policy]
            if set(map(tuple, x[["caseid", "seed"]].to_numpy())) != expected or not x.steps.eq(257).all():
                raise ValueError(f"Unexpected test coverage: {policy}")
            rows = []
            for row in x.itertuples():
                n = f"{prefix}traj/{policy}_{row.caseid}_s{row.seed}.csv"
                t = pd.read_csv(io.BytesIO(z.read(n)))
                if len(t) != 257 or not t.step.is_unique or not t.policy.eq(policy).all() or not t.caseid.eq(row.caseid).all() or not t.seed.eq(row.seed).all():
                    raise ValueError(f"Invalid trajectory: {n}")
                if not np.isfinite(t[list(BANDS)].to_numpy()).all():
                    raise ValueError(f"Nonfinite trajectory: {n}")
                r = {"bis_mae": (t.bis-50).abs().mean()}
                inside = []
                for k, (lo, hi) in BANDS.items():
                    v = t[k]
                    mask = v.between(lo,hi)
                    inside.append(mask.to_numpy())
                    r[f"{k}_in_band_pct"] = 100*mask.mean()
                    r[f"{k}_below_pct"] = 100*(v<lo).mean()
                    r[f"{k}_above_pct"] = 100*(v>hi).mean()
                    if k != "bis":
                        r[f"{k}_mean_outside_distance"] = np.maximum(np.maximum(lo-v, v-hi), 0).mean()
                r["all_four_in_band_pct"] = 100*np.logical_and.reduce(inside).mean()
                rows.append(r)
            summary = pd.DataFrame(rows).mean().to_dict()
            # The report uses episode means, not medians across patients.
            for k in BANDS:
                if not np.isclose(summary[f"{k}_in_band_pct"], 100*x[f"all_{k}_in_band"].mean(), atol=1e-6):
                    raise ValueError(f"Episode and trajectory band metrics disagree: {policy}, {k}")
            result.append({"policy":policy, "episodes":len(x), "patients":x.caseid.nunique(), "steps_per_episode":257, **summary})
        return pd.DataFrame(result)

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("outputs/test_metrics.csv"))
    a = ap.parse_args()
    result = summarize(a.archive)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.out,index=False,float_format="%.8f")
    print(result.to_string(index=False))

if __name__ == "__main__":
    main()
