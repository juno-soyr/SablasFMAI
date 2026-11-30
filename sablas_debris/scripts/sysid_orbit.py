"""System identification for the black-box orbit environment.

Runs rollouts with the ECI-based real dynamics (model_error=True), observes
(s, u) -> ds/dtau pairs in scaled LVLH, and fits A_est (6x6), B_est (6x3) by
least squares.  The gap between the fitted matrices and the analytic CW model
(A_S, B_S) comes from J2, Euler-vs-ECI integration, and thruster errors.

Usage:
    python scripts/sysid_orbit.py [--steps 50000]

Output:
    data/estimated_model_orbit.npz  (keys: A, B)
"""
import os
import sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
from envs.env_orbit import OrbitEnv


def main(id_steps=50000):
    env = OrbitEnv(seed=42, model_error=True)
    state, obstacle, goal = env.reset()

    dt = env.dt
    sdot_data = []   # (N, 6)
    su_data   = []   # (N, 9)  [s, u]

    for i in range(id_steps):
        u_nominal = env.nominal_controller(state, goal)
        # add small random exploration so the fit covers the full control range
        u = np.clip(u_nominal + np.random.normal(size=u_nominal.shape) * 0.3, -1.0, 1.0)

        state_next, state_nominal_next, obstacle_next, goal_next, done = env.step(u)

        # only collect samples where the spacecraft is not moving too fast
        if np.abs(state_next[3:]).max() < env.max_speed * 1.5:
            sdot_data.append((state_next - state) / dt)
            su_data.append(np.concatenate([state, u]))

        state    = state_next
        obstacle = obstacle_next
        goal     = goal_next

        if done:
            state, obstacle, goal = env.reset()

    sdot_data = np.array(sdot_data, dtype=np.float64)   # (N, 6)
    su_data   = np.array(su_data,   dtype=np.float64)   # (N, 9)

    mat = np.linalg.lstsq(su_data, sdot_data, rcond=None)[0].T   # (6, 9)
    A_est = mat[:, :6]   # (6, 6)
    B_est = mat[:, 6:]   # (6, 3)

    os.makedirs('./data', exist_ok=True)
    np.savez('./data/estimated_model_orbit.npz', A=A_est, B=B_est)

    # report how far the fit is from the analytic CW model
    from envs.env_orbit import A_S, B_S
    print(f'Collected {len(sdot_data)} samples from {id_steps} steps.')
    print(f'||A_est - A_CW|| = {np.linalg.norm(A_est - A_S):.4f}')
    print(f'||B_est - B_CW|| = {np.linalg.norm(B_est - B_S):.4f}')
    print('Saved to data/estimated_model_orbit.npz')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=50000,
                    help='environment steps for sysid rollout')
    a = ap.parse_args()
    main(a.steps)
