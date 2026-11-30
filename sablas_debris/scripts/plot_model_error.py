"""Plot the per-step model error (real − nominal) seen by SABLAS over one episode,
black-box dynamics (model_error=True) vs the CW-only env (model_error=False).

The model error is the trainer's state_error = (s_next − s_nominal_next) / dt; its velocity
rows are the acceleration the nominal model gets wrong, shown here in m/s². Both modes run
the same episode layout (same seed) with the nominal go-to-goal controller.

    python scripts/plot_model_error.py [--static] [--seed 0]
"""
import os
import sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
from envs.env_orbit import OrbitEnv, TIME_UNIT, VEL_SCALE
from envs.env_orbit_moving import MovingDebrisOrbitEnv
from envs import cw_env as E

ACC = VEL_SCALE / TIME_UNIT          # scaled vel / scaled time -> m/s²
COLORS = {True: '#257de0', False: '#f47230'}
LABELS = {True: 'Black box (ECI + J2 + thruster errors)', False: 'CW + random disturbance'}
AXES = ['Radial (x)', 'Along-track (y)', 'Cross-track (z)']


def run(env_cls, seed, model_error):
    env = env_cls(seed=seed, model_error=model_error)
    s, obs, g = env.reset()
    err, u_hist, done = [], [], False
    while not done:
        u = env.nominal_controller(s, g)
        s_next, s_nom, obs, g, done = env.step(u)
        err.append((s_next - s_nom)[3:] / env.dt * ACC)
        u_hist.append(np.clip(u, -1, 1) * E.U_MAX)
        s = s_next
    t = np.arange(1, len(err) + 1) * E.DT / 60.0
    return t, np.array(err), np.array(u_hist)


def main(moving=True, seed=0, out='./data/model_error_plot.png'):
    import matplotlib.pyplot as plt
    env_cls = MovingDebrisOrbitEnv if moving else OrbitEnv
    runs = {me: run(env_cls, seed, me) for me in (True, False)}

    fig, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True,
                            gridspec_kw={'height_ratios': [1.4, 1, 1, 1]})
    for me in (False, True):
        t, err, _ = runs[me]
        axs[0].plot(t, np.linalg.norm(err, axis=1), color=COLORS[me], lw=2, label=LABELS[me])
        for i in range(3):
            axs[i + 1].plot(t, err[:, i], color=COLORS[me], lw=2)

    t, _, u = runs[True]
    axs[0].plot(t, (1 - E.ETA) * np.linalg.norm(u, axis=1), color='#6b6b6b', lw=1.2, ls='--',
                label=f'{1 - E.ETA:.0%} of commanded thrust (efficiency loss alone)')
    axs[0].set_ylabel('|acceleration error| (m/s²)')
    axs[0].legend(frameon=False, loc='upper left')
    for i, name in enumerate(AXES):
        axs[i + 1].axhline(0, color='#9c9c9c', lw=0.8)
        axs[i + 1].set_ylabel(f'{name}\n(m/s²)')
    axs[-1].set_xlabel('Time (min)')

    for ax in axs:
        ax.grid(axis='y', color='#e6e6e6', lw=0.8)
        ax.spines[['top', 'right']].set_visible(False)

    fig.suptitle(f'Model error, real − nominal ({"moving" if moving else "static"} debris, seed {seed})',
                 fontsize=12)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f'plot saved → {out}')

    for me in (True, False):
        t, err, u = runs[me]
        mag = np.linalg.norm(err, axis=1)
        print(f'{LABELS[me]:42s} mean {mag.mean():.2e} m/s², max {mag.max():.2e} m/s² '
              f'({mag.mean() / E.U_MAX:.0%} / {mag.max() / E.U_MAX:.0%} of U_MAX), {len(t)} steps')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--static', action='store_true', help='static debris field instead of moving')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='./data/model_error_plot.png')
    a = ap.parse_args()
    main(moving=not a.static, seed=a.seed, out=a.out)
