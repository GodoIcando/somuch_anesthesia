"""Construct joint BIS/MAP/HR replay windows from raw VitalDB numeric tracks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from art_sim import ROOT
from art_sim import bis_model
from fetch_bis_w_inputs import donor_candidates

HANDOFF, END = 600, 3600
BLOCK_SECONDS, WINDOW_ROWS = 10, 60


def held_track(inputs, case, track, grid, max_age):
    raw = pd.read_csv(inputs / f"{case}_{track}.csv").iloc[:, :2]
    raw = raw.dropna(subset=[raw.columns[0]]).sort_values(raw.columns[0], kind="stable")
    raw = raw.drop_duplicates(raw.columns[0], keep="last")
    time, value = raw.to_numpy(dtype=float).T
    index = np.searchsorted(time, grid, side="right") - 1
    safe = np.maximum(index, 0)
    sampled = value[safe].copy()
    sampled[(index < 0) | (grid - time[safe] > max_age)] = np.nan
    return sampled


def recordings(inputs, case, t0):
    seconds = np.arange(-14, END + 1)
    grid = t0 + seconds
    prop = held_track(inputs, case, "prop", grid, 60) / 180
    remi = held_track(inputs, case, "remi", grid, 60) / 180
    bis = held_track(inputs, case, "bis", grid, 2)
    sqi = held_track(inputs, case, "sqi", grid, 2)
    quality = (bis > 0) & (bis <= 100) & (sqi >= 50)
    observed = pd.Series(np.where(quality, bis, np.nan)).rolling(15, min_periods=8).median()
    frame = pd.DataFrame({"prop": prop, "remi": remi, "observed": observed.where(quality)}, index=seconds)
    frame = frame.loc[0:].copy()
    if not np.isfinite(frame[["prop", "remi"]]).to_numpy().all():
        raise ValueError(f"Missing drug rates in case {case}")
    warm = pd.read_csv(ROOT / "data" / f"case_{case}" / "BIS_warmup.csv").iloc[:HANDOFF]
    np.testing.assert_allclose(frame.loc[:HANDOFF-1, ["prop", "remi"]], warm[["u_prop_mg_s", "u_remi_ug_s"]],
                               atol=1e-9, rtol=1e-7)
    return frame


def replay_bis(folder, frame):
    with gzip.open(folder / "integrated_handoff.pkl.gz", "rb") as handle:
        state = pickle.load(handle)
    knots = pd.read_csv(folder / "A2.csv")
    rates = frame[["prop", "remi"]].to_numpy()[HANDOFF:END]
    times = np.arange(HANDOFF, END)
    theta = {key: np.interp(times, knots.time_sec, knots[key]) for key in bis_model.FIT_PARAMS}
    pop, plant, history = state["pop"], state["true_state"], state["bis_history"]
    remi = state["remi_x"]
    output = [float(np.median(history))]
    for row, (p, r) in enumerate(rates):
        bis_model.apply_hidden_theta(plant, {key: path[row] for key, path in theta.items()}, pop)
        bis_model.advance_mass(remi, r, state["remi_pars"], state["remi_coeff"])
        raw = bis_model.step_state(plant, p, float(remi[3, 0]), pop)[0]
        history.append(float(np.clip(raw, 0, 100)))
        output.append(float(np.median(history)))
    return pd.Series(output, index=np.arange(HANDOFF, END + 1))


def donor_rows(original, folder, case, t0, residual):
    # Archived times refer to midpoints of 10 rows [start, start+9].
    # The stage-1 series keeps bins with strictly more than 5 maintenance seconds.
    times = pd.read_csv(folder / "hemo_warmup.csv").case_time_sec.to_numpy()
    np.testing.assert_array_equal(np.diff(times), BLOCK_SECONDS)
    first_complete = int(times[0] - 4.5) - t0
    if not 0 <= first_complete < BLOCK_SECONDS:
        raise ValueError(f"Could not align original hemodynamic rows for {case}")
    offset = first_complete - BLOCK_SECONDS if first_complete > 5 else first_complete
    hemo = original[f"{case}_w"]
    row_starts = offset + np.arange(len(hemo)) * BLOCK_SECONDS
    samples = row_starts[:, None] + np.arange(BLOCK_SECONDS)
    values = residual.reindex(samples.ravel()).to_numpy().reshape(samples.shape)
    counts = np.isfinite(values).sum(axis=1)
    supported = (counts >= 8) & np.isfinite(hemo).all(axis=1)
    full_blocks = (samples[:, 0] >= HANDOFF) & (samples[:, -1] <= END)
    w = np.divide(np.nansum(values, axis=1), counts, out=np.full(len(hemo), np.nan),
                  where=supported & full_blocks)
    base_starts = original[f"{case}_starts"]
    np.testing.assert_array_less(1199.9, row_starts[base_starts] + 4.5)
    starts = base_starts[np.isfinite(w[base_starts[:, None] + np.arange(WINDOW_ROWS)]).all(axis=1)]
    if starts.size == 0:
        raise ValueError(f"No complete joint BIS/MAP/HR windows for donor {case}")
    used = np.unique(starts[:, None] + np.arange(WINDOW_ROWS))
    center = float(np.median(w[used]))
    w -= center
    audit = {
        "donor": case, "row_0_start_sec": int(offset), "original_windows": int(len(base_starts)),
        "joint_windows": int(len(starts)), "used_rows": int(len(used)),
        "median_removed_bis": center, "centered_bis_sd": float(np.std(w[used])),
        "joint_first_sec": int(row_starts[used.min()]), "joint_last_sec": int(row_starts[used.max()] + 9),
        "joint_correlation": np.corrcoef(np.column_stack((w[used], hemo[used])).T).tolist(),
    }
    return w, starts, row_starts, audit


def build_donor(task):
    inputs, case, t0 = task
    folder = ROOT / "data" / f"case_{case}"
    try:
        frame = recordings(inputs, case, t0)
        residual = frame.observed - replay_bis(folder, frame)
        with np.load(ROOT / "data" / "training_W.npz", allow_pickle=False) as original:
            w, starts, rows, details = donor_rows(original, folder, case, t0, residual)
        return case, (w, starts, rows, details), None
    except (ValueError, FileNotFoundError, AssertionError) as exc:
        return case, None, str(exc).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "training_BIS_W.npz")
    parser.add_argument("--donors", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    candidates = donor_candidates()
    requested = args.donors if args.donors is not None else candidates
    if len(set(requested)) != len(requested) or not set(requested).issubset(candidates):
        parser.error("Use distinct ART train donors present in the hemodynamic bank")
    if args.workers < 1:
        parser.error("--workers must be positive")
    download_manifest = args.inputs / "download_summary.json"
    download_exclusions = (json.loads(download_manifest.read_text(encoding="utf-8"))["excluded"]
                           if download_manifest.is_file() else {})
    excluded = {case: download_exclusions[str(case)] for case in requested if str(case) in download_exclusions}
    cases = pd.read_csv(ROOT / "cases.csv").set_index("caseid")
    tasks = [(args.inputs, case, int(cases.loc[case, "maintenance_start_case_sec"]))
             for case in requested if case not in excluded]
    product = {}
    audit = []

    def collect(results):
        for case, result, error in results:
            if error is not None:
                excluded[case] = error
                print(f"Donor {case}: excluded: {error.splitlines()[0] if error else 'calibration mismatch'}",
                      flush=True)
                continue
            w, starts, row_starts, details = result
            product.update({f"{case}_values": w, f"{case}_starts": starts, f"{case}_row_sec": row_starts})
            audit.append(details)
            print(f"Donor {case}: {len(starts)} joint windows, residual SD {details['centered_bis_sd']:.2f}", flush=True)

    if args.workers == 1:
        collect(map(build_donor, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            collect(pool.map(build_donor, tasks))
    if not audit:
        raise RuntimeError("No candidate has eligible joint BIS/MAP/HR windows")
    product["donors"] = np.array([record["donor"] for record in audit], dtype=int)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **product)
    args.out.with_suffix(".json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    coverage = {
        "hemodynamic_donors": len(pd.read_csv(ROOT / "data" / "training_W_index.csv")),
        "train_with_bis_handoff": len(candidates),
        "requested_donors": requested,
        "qualified_donors": [record["donor"] for record in audit],
        "eligible_10min_window_starts": sum(record["joint_windows"] for record in audit),
        "exclusions": excluded,
    }
    args.out.with_name(f"{args.out.stem}_coverage.json").write_text(
        json.dumps(coverage, indent=2), encoding="utf-8")
    print(f"Qualified: {len(audit)}/{len(requested)}; window starts: {coverage['eligible_10min_window_starts']}")


if __name__ == "__main__":
    main()
