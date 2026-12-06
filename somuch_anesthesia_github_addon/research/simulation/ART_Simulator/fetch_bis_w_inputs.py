"""Fetch public VitalDB tracks for the existing ART training-donor intersection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import json
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

from art_sim import ROOT

BASE = "https://api.vitaldb.net/"
TRACKS = {"BIS/BIS": "bis", "BIS/SQI": "sqi", "Orchestra/PPF20_RATE": "prop",
          "Orchestra/RFTN20_RATE": "remi"}


def fetch(endpoint):
    for attempt in range(3):
        try:
            with urlopen(BASE + endpoint, timeout=35) as response:
                payload = response.read()
            return gzip.decompress(payload) if payload.startswith(b"\x1f\x8b") else payload
        except OSError:
            if attempt == 2:
                raise


def donor_candidates():
    cases = pd.read_csv(ROOT / "cases.csv")
    hemo = pd.read_csv(ROOT / "data" / "training_W_index.csv")
    return sorted(set(cases.loc[cases.split.eq("train"), "caseid"]) & set(hemo.caseid))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    candidates = donor_candidates()
    tracks = pd.read_csv(io.BytesIO(fetch("trks")))
    tracks = tracks.loc[tracks.caseid.isin(candidates) & tracks.tname.isin(TRACKS),
                        ["caseid", "tname", "tid"]]
    exclusions = {}
    ready = []
    for case in candidates:
        entries = tracks.loc[tracks.caseid.eq(case)]
        if sorted(entries.tname) != sorted(TRACKS):
            exclusions[case] = "Missing or ambiguous BIS, SQI or infusion track"
            continue
        ready.extend(entries.itertuples(index=False, name=None))

    def download(entry):
        case, name, tid = entry
        path = args.out / f"{case}_{TRACKS[name]}.csv"
        if path.is_file() and path.stat().st_size > 0:
            return case, None
        try:
            payload = fetch(tid)
            stage = path.with_suffix(".part")
            stage.write_bytes(payload)
            stage.replace(path)
            return case, None
        except OSError as exc:
            return case, f"{name}: {exc}"

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, (case, error) in enumerate(pool.map(download, ready), 1):
            if error:
                exclusions[case] = error
            if i % 40 == 0 or i == len(ready):
                print(f"VitalDB tracks: {i}/{len(ready)}", flush=True)

    available = sorted(set(candidates) - exclusions.keys())
    tracks.loc[tracks.caseid.isin(available)].to_csv(args.out / "tracks.csv", index=False)
    report = {"candidates": candidates, "available": available, "excluded": exclusions}
    (args.out / "download_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Candidates: {len(candidates)}, available: {len(available)}, excluded: {len(exclusions)}")


if __name__ == "__main__":
    main()
