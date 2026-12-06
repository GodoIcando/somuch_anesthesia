"""Train PPO on ART train cases using a verified, real B_drug deployment bundle."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from art_sim.bis_w import MODE, default_joint_bank
from art_spi.core import Bundle, NORMALIZATION, CONTROL_START_SEC, CONTROL_SECONDS
from art_spi.env import ARTSPEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=Path(__file__).resolve().parent/'spi_bundle')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=100000)
    parser.add_argument('--seed', type=int, default=20261202)
    parser.add_argument('--out', type=Path, default=Path('ppo_spi_run'))
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    config = json.loads(args.config.read_text())
    if config.get('action_high') is None:
        parser.error('Set action_high [prop_mg_s, remi_ug_s] in your research config')
    torch.set_num_threads(1)
    bundle = Bundle(args.bundle)  # Rejects synthetic test bundles.
    report_path = args.bundle/'integration_verification.json'
    if not report_path.exists():
        raise RuntimeError('Run verify_spi.py --bundle spi_bundle --all-train-dev first')
    report = json.loads(report_path.read_text())
    bis_bank = default_joint_bank()
    if (report.get('normalization') != NORMALIZATION
            or report.get('control_start_sec') != CONTROL_START_SEC
            or report.get('bis_w_mode') != MODE
            or report.get('bis_w_bank_sha256') != bis_bank.sha256
            or report.get('test_fixture') or not report.get('all_train_dev_passed')
            or report.get('model_sha256') != bundle.meta['model_sha256']
            or report.get('metadata_sha256') != bundle.metadata_sha256):
        raise RuntimeError('Run verify_spi.py --all-train-dev for this SPI and BIS residual bundle')
    args.out.mkdir(parents=True, exist_ok=False)
    env = Monitor(ARTSPEnv(bundle, action_high=config['action_high'], reward=config['reward']),
                  filename=str(args.out/'monitor.csv'))
    audit = dict(normalization=NORMALIZATION, config=config, seed=args.seed, split='train', case_ids=env.unwrapped.ids,
                 bis_w_mode=MODE, bis_w_bank_sha256=bis_bank.sha256,
                 model_sha256=bundle.meta['model_sha256'], metadata_sha256=bundle.metadata_sha256,
                 checkpoint_sha256=bundle.meta['checkpoint_sha256'],
                 observation='BIS/100, MAP/100, HR/100, SPI/100, valid, elapsed/2570, last_action[2]',
                 simulator_action_seconds=10, spi_update_seconds=5, control_start_sec=CONTROL_START_SEC)
    (args.out/'run_config.json').write_text(json.dumps(audit, indent=2))
    agent = PPO('MlpPolicy', env, n_steps=512, batch_size=64, learning_rate=3e-4,
                seed=args.seed, device='cpu', verbose=1)
    agent.learn(total_timesteps=args.steps)
    agent.save(args.out/'ppo_spi')
    env.close()
    print('Saved', args.out/'ppo_spi.zip')


if __name__ == '__main__':
    main()
