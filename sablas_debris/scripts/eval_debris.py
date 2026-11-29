"""Quick post-training evaluation.

    python scripts/eval_debris.py [--episodes 200] [--seed 42]

Loads ./data/debris_controller_weights.pth and ./data/debris_cbf_weights.pth,
runs N episodes, and prints the collision rate and mean minimum separation.
"""
import os, sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
import torch
from envs.env_debris import Debris
from envs.env_orbit import OrbitEnv
from envs import cw_env as E
from modules.network import CBF, NNController


def main(episodes=200, seed=42, ctrl_path='./data/debris_controller_weights.pth',
         cbf_path='./data/debris_cbf_weights.pth', env_name='debris'):
    env = OrbitEnv(seed=seed) if env_name == 'orbit' else Debris(seed=seed)
    n, k, m = env.n_state, env.k_obstacle, env.m_control

    ctrl = NNController(n_state=n, k_obstacle=k, m_control=m)
    cbf  = CBF(n_state=n, k_obstacle=k, m_control=m)

    for path, net, label in [(ctrl_path, ctrl, 'controller'), (cbf_path, cbf, 'cbf')]:
        if not os.path.exists(path):
            sys.exit(f'weights not found: {path}  — has training completed at least one update?')
        net.load_state_dict(torch.load(path, map_location='cpu'))
        net.eval()
        print(f'loaded {label} from {path}')

    collisions = 0
    min_seps = []
    state_error = np.zeros(n, dtype=np.float32)

    for ep in range(episodes):
        state, obstacle, goal = env.reset()
        state_error[:] = 0
        done = False
        while not done:
            u_nom = env.nominal_controller(state, goal)
            with torch.no_grad():
                u = ctrl(
                    torch.from_numpy(state.reshape(1, n)),
                    torch.from_numpy(obstacle.reshape(1, k, n)),
                    torch.from_numpy(u_nom.reshape(1, m)),
                    torch.from_numpy(state_error.reshape(1, n)),
                ).numpy().squeeze()
            state_next, state_nominal_next, obstacle, goal, done = env.step(u)
            state_error = (state_next - state_nominal_next) / env.dt
            state = state_next
        min_seps.append(env.min_sep_m)
        collisions += int(env.min_sep_m < E.D_SAFE)

    col_rate = collisions / episodes
    mean_sep = np.mean(min_seps)
    print(f'\nepisodes: {episodes}  |  collision rate: {col_rate:.3f}  '
          f'|  mean min-sep: {mean_sep:.0f} m  (D_SAFE = {E.D_SAFE} m)')
    print(f'min-sep histogram (m):')
    bins = [0, 1000, 2000, E.D_SAFE, 5000, 10000, np.inf]
    labels = ['<1km', '1-2km', '2-2.5km(dang)', '2.5-5km(mid)', '5-10km(safe)', '>10km']
    counts, _ = np.histogram(min_seps, bins=bins)
    for lbl, cnt in zip(labels, counts):
        bar = '#' * int(30 * cnt / episodes)
        print(f'  {lbl:20s} {cnt:4d}  {bar}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ctrl', default='./data/debris_controller_weights.pth')
    ap.add_argument('--cbf',  default='./data/debris_cbf_weights.pth')
    ap.add_argument('--env', default='debris', choices=['debris', 'orbit'],
                    help='which environment to evaluate (must match training)')
    a = ap.parse_args()
    main(a.episodes, a.seed, a.ctrl, a.cbf, a.env)
