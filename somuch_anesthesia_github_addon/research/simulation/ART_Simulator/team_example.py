"""Standalone API example; holds the supplied handoff rates after calibration."""
from dataclasses import asdict
from pathlib import Path
import pandas as pd
import torch
from art_spi import SPISimulator


def main():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(1)
    sim = SPISimulator(3732, root / 'spi_bundle')
    initial = sim.warmup()
    print('Control starts:', initial.maintenance_sec,
          'PPGA reference:', initial.ppga_reference)
    rows, bins = [asdict(initial)], []
    while not sim.done:
        # Replace these rates with your controller outputs (mg/s, ug/s).
        prop, remi = sim.handoff_rates
        observation = sim.step(prop_mg_s=prop, remi_ug_s=remi)
        rows.append(asdict(observation))
        bins.extend(sim.last_bins)
    out = root / 'outputs'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'team_example_10s.csv', index=False)
    pd.DataFrame(bins).to_csv(out / 'team_example_5s.csv', index=False)
    print('Saved:', out)


if __name__ == '__main__':
    main()
