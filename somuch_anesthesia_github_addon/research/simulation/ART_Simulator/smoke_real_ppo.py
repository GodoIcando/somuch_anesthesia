"""Exercise PPO with the real checkpoint. Bounds are test settings only."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from art_sim import case_ids
from art_spi.core import Bundle
from art_spi.env import ARTSPEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    bundle = Bundle('spi_bundle')
    reward = dict(bis_target=50, spi_target=35, map_floor=65, bis_scale=10, spi_scale=15,
                  map_scale=10, bis_weight=1, spi_weight=1, map_weight=1,
                  action_change_weight=.01, invalid_penalty=100)
    env = ARTSPEnv(bundle, action_high=[.5, .5], reward=reward,
                   ids=[case_ids('train')[0]], max_episode_steps=8)
    obs, _ = env.reset(seed=7)
    assert np.isfinite(obs).all() and env.sim.observation.spi_valid
    agent = PPO('MlpPolicy', env, n_steps=8, batch_size=4, n_epochs=1,
                seed=7, device='cpu', verbose=0)
    before = {key: value.detach().clone() for key, value in agent.policy.state_dict().items()}
    agent.learn(total_timesteps=16)
    changed = any(not torch.equal(before[key], value) for key, value in agent.policy.state_dict().items())
    assert agent.num_timesteps == 16 and changed
    assert all(torch.isfinite(value).all() for value in agent.policy.state_dict().values())
    result = dict(passed=True, timesteps=16, policy_parameters_changed=changed,
                  real_checkpoint_sha256=bundle.meta['checkpoint_sha256'],
                  scope='PPO software smoke test only; no policy performance claim')
    args.out.write_text(json.dumps(result, indent=2), encoding='utf-8')
    env.close()
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
