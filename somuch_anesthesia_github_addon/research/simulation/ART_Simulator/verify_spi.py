"""Verify real-model ART integration; writes an auditable bundle-specific report."""
import argparse
import json
from pathlib import Path
import platform
import time
import numpy as np
import torch
from art_sim import Simulator, case_ids
from art_sim.bis_w import MODE, default_joint_bank
from art_spi import Bundle, SPISimulator
from art_spi.core import MIN_CALIBRATION_POINTS, NORMALIZATION, CONTROL_START_SEC, WARMUP_SECONDS


def verify(bundle, ids, steps=60, output=None):
    if steps < 44 or steps > 300:
        raise ValueError('Verification steps must be between 44 and 300')
    start = time.monotonic()
    torch.set_num_threads(1)
    bis_bank = default_joint_bank()
    train_ids = set(case_ids('train'))
    if not set(bis_bank.starts).issubset(train_ids):
        raise ValueError('All BIS residual donors must be in the training split')
    rows, errors, max_error = [], [], 0.
    for index, cid in enumerate(ids, 1):
        try:
            plain = Simulator(cid, seed=20261202, bis_w=bis_bank, bis_w_gain=0,
                              spi_warmup_seconds=WARMUP_SECONDS)
            linked = SPISimulator(cid, bundle, seed=20261202)
            plain_replay, linked_replay = plain._replay, linked.base._replay
            donor = linked_replay.donor
            assert donor in train_ids and donor != cid
            valid_count = 0
            max_case_error = 0.
            max_bis_residual = 0.
            frozen_reference = None
            calibration_ppga = []
            missing_calibration_bins = 0
            for j in range(steps):
                # Change inputs only after the fixed 430 s initialization.
                factor = 1. if j < 43 else (0.8, 1.2, 1.)[(j-43)//3 % 3]
                prop, remi = np.asarray(plain.handoff_rates)*factor
                expected = plain.step(prop_mg_s=prop, remi_ug_s=remi)
                actual = linked.step(prop_mg_s=prop, remi_ug_s=remi)
                assert (plain_replay.donor, plain_replay.index) == (donor, linked_replay.index)
                residual = bis_bank.values[donor][linked_replay.index]
                a = np.array([actual.bis, actual.map_mmhg, actual.hr_bpm])
                b = np.array([np.clip(expected.bis + residual, 0, 100), expected.map_mmhg, expected.hr_bpm])
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
                max_case_error = max(max_case_error, float(abs(a-b).max()))
                max_bis_residual = max(max_bis_residual, float(abs(residual)))
                for bin_ in linked.last_bins:
                    when = bin_['time_s']
                    if when < 725:
                        assert not bin_['valid'] and not bin_['normalization_active']
                        continue
                    if not bin_['valid']:
                        if 725 < when < CONTROL_START_SEC:
                            missing_calibration_bins += 1
                            continue
                        raise AssertionError(f'Invalid SPI at {when}: {bin_["reason"]}')
                    assert 0 <= bin_['spi'] <= 100
                    assert bin_['origin_time_s'] == when-5
                    valid_count += 1
                    if when < CONTROL_START_SEC:
                        assert not bin_['normalization_active']
                        calibration_ppga.append(bin_['ppga'])
                    else:
                        assert bin_['normalization_active'] and bin_['ppga_reference'] > 0
                        assert bin_['calibration_end_s'] == 1025
                        assert bin_['calibration_points'] == len(calibration_ppga) >= MIN_CALIBRATION_POINTS
                        if frozen_reference is None:
                            frozen_reference = float(np.median(calibration_ppga))
                        assert bin_['ppga_reference'] == frozen_reference
                        expected_pn = 100 * bin_['ppga'] / (bin_['ppga'] + frozen_reference)
                        np.testing.assert_allclose(bin_['ppga_norm'], expected_pn, rtol=0, atol=1e-12)
            max_error = max(max_error, max_case_error)
            rows.append(dict(caseid=cid, passed=True, steps=steps, last_time_s=actual.maintenance_sec,
                             bis_w_donor=donor, max_abs_bis_residual=max_bis_residual,
                             calibration_points=len(calibration_ppga), missing_calibration_bins=missing_calibration_bins,
                             ppga_reference=frozen_reference, valid_spi_bins=valid_count, max_base_signal_error=max_case_error))
        except Exception as exc:
            errors.append(dict(caseid=cid, error=repr(exc)))
            print(f'Case {cid} failed: {exc!r}', flush=True)
        if index % 12 == 0 or index == len(ids):
            print(f'ART + SPI: {index}/{len(ids)}, failed={len(errors)}', flush=True)
    expected_ids = set(case_ids('train')+case_ids('dev'))
    report = dict(normalization=NORMALIZATION, control_start_sec=CONTROL_START_SEC,
                  bis_w_mode=MODE, bis_w_bank_sha256=bis_bank.sha256, bis_w_donors=sorted(bis_bank.starts),
                  warmup_seconds=WARMUP_SECONDS, test_fixture=bool(bundle.meta.get('test_fixture')),
                  model_sha256=bundle.meta['model_sha256'], metadata_sha256=bundle.metadata_sha256,
                  checkpoint_sha256=bundle.meta['checkpoint_sha256'],
                  passed=not errors, all_train_dev_passed=(not errors and set(ids)==expected_ids),
                  scope=f'Each case: {steps*10} simulated seconds, including fixed 430 s burn-in. '
                        'Checks joint BIS residuals, the matched MAP/HR trajectory, and SPI software integration.',
                  cases_passed=len(rows), cases_failed=len(errors), cases=rows, errors=errors,
                  max_base_signal_error=max_error, elapsed_seconds=time.monotonic()-start,
                  python_version=platform.python_version(), torch_version=str(torch.__version__))
    if output is not None:
        Path(output).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent/'spi_bundle')
    parser.add_argument('--all-train-dev', action='store_true')
    parser.add_argument('--cases', type=int, nargs='+', default=[3732, 2863])
    parser.add_argument('--steps', type=int, default=60)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    bundle = Bundle(args.bundle)
    ids = case_ids('train')+case_ids('dev') if args.all_train_dev else args.cases
    report = verify(bundle, ids, args.steps, args.out or args.bundle/'integration_verification.json')
    print(json.dumps({k:v for k,v in report.items() if k not in ('cases',)}, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
