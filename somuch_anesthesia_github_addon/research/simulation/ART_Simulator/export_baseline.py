"""Recreate ready-to-process outputs for training and development patients only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from art_sim import case_ids
from simulate import rollout


def export(workers, destination):
    parts = []
    for split in ("train", "dev"):
        ids = case_ids(split)
        with ProcessPoolExecutor(workers) as pool:
            for frame in pool.map(rollout, ids):
                frame.insert(1, "split", split)
                parts.append(frame)
    data = pd.concat(parts, ignore_index=True)
    assert len(data) == 96*301
    assert not data[["bis","map_mmhg","hr_bpm"]].isna().any().any()
    destination.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(destination, index=False)
    print(f"{data.caseid.nunique()} cases, {len(data)} rows: {destination}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("outputs/constant_infusion_train_dev.csv"))
    args = p.parse_args()
    export(args.workers, args.out)
