"""Run a genuine deployed SPI model with ART and save all 5 s SPI estimates."""
import argparse
from dataclasses import asdict
from pathlib import Path
import pandas as pd
import torch
from art_spi import SPISimulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, default=3732)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent/'spi_bundle')
    parser.add_argument('--out', type=Path, default=Path('spi_case_3732.csv'))
    parser.add_argument('--without-bis-residual', action='store_true',
                        help='Use the supplied Continuous Fixed package before the joint BIS update')
    args = parser.parse_args()
    torch.set_num_threads(1)
    sim = SPISimulator(args.case, args.bundle, bis_w=not args.without_bis_residual)
    rows, bins = [asdict(sim.observation)], []
    while not sim.done:
        rows.append(asdict(sim.step(prop_mg_s=sim.handoff_rates[0], remi_ug_s=sim.handoff_rates[1])))
        bins.extend(sim.last_bins)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    pd.DataFrame(bins).to_csv(args.out.with_name(args.out.stem+'_5s.csv'), index=False)
    print('Saved', args.out)


if __name__ == '__main__':
    main()
