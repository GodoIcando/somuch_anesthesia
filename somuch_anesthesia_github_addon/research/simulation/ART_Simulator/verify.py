"""Compare this extracted runtime with the archived development-case runs."""
from pathlib import Path

import numpy as np
import pandas as pd
from art_sim import case_ids
from simulate import rollout

ROOT = Path(__file__).resolve().parent
SIGNALS = ["bis","map_mmhg","hr_bpm"]


def main():
    assert [len(case_ids(s)) for s in ("train","dev","test")] == [77,19,19]
    saved = pd.read_csv(ROOT/"outputs/constant_infusion_train_dev.csv")
    assert set(saved.caseid) == set(case_ids("train")+case_ids("dev"))
    for cid, frame in saved.groupby("caseid"):
        np.testing.assert_array_equal(frame.maintenance_sec,np.arange(600,3601,10))
        assert np.isfinite(frame[SIGNALS]).all().all()
    maximum = 0.0
    for cid in (3732,2863):
        actual = rollout(cid)
        reference = pd.read_csv(ROOT/"reference"/f"constant_infusion_check_{cid}.csv")
        np.testing.assert_array_equal(actual.maintenance_sec,reference.elapsed_sec)
        target = reference[["BIS","MAP","HR"]].to_numpy()
        for data in (actual, saved[saved.caseid.eq(cid)]):
            values = data[SIGNALS].to_numpy()
            np.testing.assert_allclose(values,target,rtol=0,atol=1e-8)
            maximum = max(maximum,float(np.abs(values-target).max()))
    actions = pd.read_csv(ROOT/"examples/actions_3732.csv")
    reference = pd.read_csv(ROOT/"examples/expected_actions_3732.csv")
    actual = rollout(3732, actions=actions)
    np.testing.assert_allclose(actual[["maintenance_sec",*SIGNALS]],
                               reference[["maintenance_sec",*SIGNALS]],rtol=0,atol=1e-8)
    print(f"Verified {len(saved)} saved rows, two full reference episodes and a changed-input schedule.")
    print(f"Maximum absolute difference in full reference episodes: {maximum:.3g}")


if __name__ == "__main__":
    main()
