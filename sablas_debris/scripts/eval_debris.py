"""Quick post-training evaluation.

    python scripts/eval_debris.py [--episodes 200] [--seed 42] [--plot]

Loads ./data/debris_controller_weights.pth and ./data/debris_cbf_weights.pth,
runs N episodes, and prints the collision rate and mean minimum separation.

With --plot the script also saves ./data/trajectory_plot.png showing the last
episode's trajectory against the nominal reference and obstacles.

Nominal reference shown in the plot:
  orbit  — the closed CW ellipse the spacecraft would trace with zero thrust;
            computed analytically from x0 = initial radial position.
  debris — the slot-holding trajectory obtained by re-running the same episode
            with the nominal controller only (SABLAS disabled).
"""
import os, sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
import torch
from envs.env_debris import Debris, POS_SCALE
from envs.env_orbit import OrbitEnv
from envs import cw_env as E
from modules.network import CBF, NNController, NNDynamics


# ------------------------------------------------------------------ plotting

def _plot_orbit(states, obs_hist, u_hist, dang_km, safe_km, out_path):
    """Trajectory plot for the orbit environment — four panels.

    Panel 1 (top-left)   — min-sep heat-map: SABLAS path green→red by proximity.
    Panel 2 (top-right)  — displacement view: path coloured by distance from the
        nominal ellipse; arrows mark the three moments of largest deviation.
    Panel 3 (bot-left)   — min separation and thrust vs time.
    Panel 4 (bot-right)  — displacement from nominal vs time; peak steps marked.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from envs.env_orbit import N_S as _N_S

    pos  = states[:, :3]                          # (T+1, 3) scaled km
    obs0 = obs_hist[0, :, :3]                     # (k, 3) — static
    dt   = 0.1                                    # E.DT / TIME_UNIT

    # per-step minimum separation to nearest obstacle (km)
    rel     = obs_hist[:, :, :3] - pos[:, None, :]
    seps_km = np.linalg.norm(rel, axis=-1).min(axis=-1)   # (T+1,)

    # nominal CW ellipse (analytic: zero thrust from initial state)
    x0    = states[0, 0]
    theta = np.linspace(0, 2 * np.pi, 600)
    nom_x = x0 * np.cos(theta)
    nom_y = -2 * x0 * np.sin(theta)

    # nominal position at each actual time step
    t_steps  = np.arange(len(pos))
    nom_step = np.column_stack([
        x0 * np.cos(_N_S * t_steps * dt),
        -2 * x0 * np.sin(_N_S * t_steps * dt),
        np.zeros(len(pos)),
    ])

    # displacement from nominal ellipse at each step (km)
    disp = np.linalg.norm(pos - nom_step, axis=1)   # (T+1,)

    # top-3 peak-displacement steps (must be separated by at least 10 steps)
    peaks = []
    remaining = np.argsort(disp)[::-1]
    for idx in remaining:
        if all(abs(idx - p) > 10 for p in peaks):
            peaks.append(idx)
        if len(peaks) == 3:
            break

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    def _add_obstacles(ax):
        for op in obs0:
            ax.add_patch(mpatches.Circle((op[0], op[1]), dang_km,
                                         color='red', alpha=0.18, zorder=1))
            ax.add_patch(mpatches.Circle((op[0], op[1]), dang_km,
                                         color='red', fill=False, lw=1.5,
                                         alpha=0.8, zorder=2))
            ax.add_patch(mpatches.Circle((op[0], op[1]), safe_km,
                                         color='orange', fill=False, lw=1,
                                         ls='--', alpha=0.5, zorder=2))
            ax.plot(op[0], op[1], 'rx', ms=8, zorder=3)

    # ── Panel 1: min-sep heat-map ──────────────────────────────────────
    _add_obstacles(ax1)
    ax1.plot(nom_x, nom_y, 'k--', lw=1.0, alpha=0.5, label='Nominal orbit', zorder=2)
    seps_clipped = np.clip(seps_km[:-1], 0, safe_km)
    sc1 = ax1.scatter(pos[:-1, 0], pos[:-1, 1], c=seps_clipped,
                      cmap='RdYlGn', vmin=0, vmax=safe_km, s=5, zorder=4)
    plt.colorbar(sc1, ax=ax1, label='Min sep (km)')
    ax1.plot(pos[0, 0], pos[0, 1], 'go', ms=8, zorder=5, label='Start')
    ax1.set_xlabel('Radial x (km)'); ax1.set_ylabel('Along-track y (km)')
    ax1.set_aspect('equal'); ax1.legend(fontsize=8)
    ax1.set_title('Trajectory (coloured by min separation)')
    ax1.grid(True, alpha=0.3)

    # ── Panel 2: displacement from nominal ────────────────────────────
    _add_obstacles(ax2)
    ax2.plot(nom_x, nom_y, 'k--', lw=1.5, alpha=0.6, label='Nominal orbit', zorder=2)
    sc2 = ax2.scatter(pos[:, 0], pos[:, 1], c=disp,
                      cmap='plasma', vmin=0, vmax=disp.max(), s=5, zorder=4)
    plt.colorbar(sc2, ax=ax2, label='Displacement from nominal (km)')
    ax2.plot(pos[0, 0], pos[0, 1], 'go', ms=8, zorder=5, label='Start')
    # arrows: nominal point → actual position at the three peak-deviation steps
    peak_colors = ['#e63946', '#f4a261', '#2a9d8f']
    for rank, (idx, col) in enumerate(zip(peaks, peak_colors)):
        ax2.annotate('',
            xy=(pos[idx, 0], pos[idx, 1]),
            xytext=(nom_step[idx, 0], nom_step[idx, 1]),
            arrowprops=dict(arrowstyle='->', color=col, lw=2.0))
        ax2.plot(pos[idx, 0], pos[idx, 1], 'o', color=col, ms=8, zorder=6,
                 label=f'Peak {rank+1} (step {idx}, {disp[idx]:.2f} km)')
        ax2.plot(nom_step[idx, 0], nom_step[idx, 1], '+', color=col,
                 ms=10, mew=2, zorder=6)
    ax2.set_xlabel('Radial x (km)'); ax2.set_ylabel('Along-track y (km)')
    ax2.set_aspect('equal'); ax2.legend(fontsize=7)
    ax2.set_title('Displacement from nominal (arrows = peak deviations)')
    ax2.grid(True, alpha=0.3)

    # ── Panel 3: min-sep + thrust timeline ────────────────────────────
    steps = np.arange(len(seps_km))
    ax3.plot(steps, seps_km, 'b-', lw=1.5, label='Min separation')
    ax3.axhline(dang_km, color='red',    ls='--', lw=1.2, label=f'Danger {dang_km:.1f} km')
    ax3.axhline(safe_km, color='orange', ls='--', lw=1.2, label=f'Safe {safe_km:.1f} km')
    ax3.fill_between(steps, 0, dang_km, color='red', alpha=0.10)
    if u_hist is not None:
        thrust = np.linalg.norm(u_hist, axis=-1)
        ax3b = ax3.twinx()
        ax3b.bar(np.arange(len(thrust)), thrust, color='purple', alpha=0.25, width=1.0)
        ax3b.set_ylabel('Thrust magnitude', color='purple', fontsize=8)
        ax3b.tick_params(axis='y', labelcolor='purple')
    ax3.set_xlabel('Step'); ax3.set_ylabel('Min separation (km)')
    ax3.set_title('Min separation and thrust vs time')
    ax3.legend(fontsize=8, loc='upper right')
    ax3.set_ylim(bottom=0); ax3.grid(True, alpha=0.3)

    # ── Panel 4: displacement vs time ────────────────────────────────
    ax4.plot(t_steps, disp, color='steelblue', lw=1.5, label='Displacement from nominal')
    ax4.fill_between(t_steps, 0, disp, alpha=0.15, color='steelblue')
    for rank, (idx, col) in enumerate(zip(peaks, peak_colors)):
        ax4.axvline(idx, color=col, ls='--', lw=1.2)
        ax4.plot(idx, disp[idx], 'o', color=col, ms=8, zorder=5,
                 label=f'Peak {rank+1}: step {idx} ({disp[idx]:.2f} km)')
    ax4.set_xlabel('Step'); ax4.set_ylabel('Displacement (km)')
    ax4.set_title('Displacement from nominal CW orbit over time')
    ax4.legend(fontsize=8)
    ax4.set_ylim(bottom=0); ax4.grid(True, alpha=0.3)

    fig.suptitle('Orbit env — SABLAS controller evaluation', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'plot saved → {out_path}')
    plt.show()


def _plot_debris(states, nom_states, obs_hist, u_hist, dang_km, safe_km, out_path):
    """Trajectory plot for the debris environment.

    Left panel  — x-y (radial / along-track) plane:
        • dashed black line     : nominal slot-holding trajectory
        • solid blue line       : SABLAS controller trajectory
        • red lines             : each debris piece trajectory (start marked ▲)
        • black star            : slot / origin
    Right panel — minimum separation to nearest debris piece vs time step.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    pos = states[:, :3]
    nom_pos = nom_states[:, :3]
    k = obs_hist.shape[1]

    # per-step minimum separation (km)
    rel = obs_hist[:, :, :3] - pos[:, None, :]
    seps_km = np.linalg.norm(rel, axis=-1).min(axis=-1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # --- debris trajectories ---
    colors = plt.cm.Reds(np.linspace(0.4, 0.9, k))
    for j in range(k):
        deb = obs_hist[:, j, :3]
        ax1.plot(deb[:, 0], deb[:, 1], '-', color=colors[j], lw=1, alpha=0.7,
                 label='Debris' if j == 0 else None)
        ax1.plot(deb[0, 0], deb[0, 1], '^', color=colors[j], ms=6)
        ax1.add_patch(mpatches.Circle((deb[0, 0], deb[0, 1]), dang_km,
                                      color='red', fill=False, lw=0.8, alpha=0.3))

    # --- slot ---
    ax1.plot(0, 0, 'k*', ms=14, zorder=5, label='Slot (origin)')

    # --- nominal trajectory ---
    ax1.plot(nom_pos[:, 0], nom_pos[:, 1], 'k--', lw=1.2, alpha=0.6,
             label='Nominal (slot-holding)')

    # --- SABLAS trajectory, coloured by min-sep ---
    seps_clipped = np.clip(seps_km[:-1], 0, safe_km)
    sc = ax1.scatter(pos[:-1, 0], pos[:-1, 1], c=seps_clipped,
                     cmap='RdYlGn', vmin=0, vmax=safe_km, s=6, zorder=4)
    plt.colorbar(sc, ax=ax1, label='Min sep (km)')
    ax1.plot(pos[0, 0], pos[0, 1], 'go', ms=8, zorder=5, label='Start')

    ax1.set_xlabel('Radial x (km)')
    ax1.set_ylabel('Along-track y (km)')
    ax1.set_aspect('equal')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.set_title('Debris env trajectory (x-y plane)')
    ax1.grid(True, alpha=0.3)

    # --- min-sep panel ---
    ax2.plot(seps_km, 'b-', lw=1.5, label='Min separation')
    ax2.axhline(dang_km, color='red', ls='--', lw=1.2, label=f'Dang dist {dang_km:.1f} km')
    ax2.axhline(safe_km, color='orange', ls='--', lw=1.2, label=f'Safe dist {safe_km:.1f} km')
    ax2.fill_between(range(len(seps_km)), 0, dang_km,
                     color='red', alpha=0.07, label='Danger zone')
    if u_hist is not None:
        thrust = np.linalg.norm(u_hist, axis=-1)
        ax2b = ax2.twinx()
        ax2b.plot(thrust, color='purple', lw=0.8, alpha=0.5)
        ax2b.set_ylabel('Thrust magnitude (norm)', color='purple', fontsize=8)
        ax2b.tick_params(axis='y', labelcolor='purple')
    ax2.set_xlabel('Step')
    ax2.set_ylabel('Min separation (km)')
    ax2.set_title('Min separation vs time')
    ax2.legend(fontsize=8)
    ax2.set_ylim(bottom=0)
    ax2.grid(True, alpha=0.3)

    fig.suptitle('Debris env — SABLAS controller evaluation', fontsize=11)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'plot saved → {out_path}')
    plt.show()


# ------------------------------------------------------------------ main eval

def main(episodes=200, seed=42, ctrl_path='./data/debris_controller_weights.pth',
         cbf_path='./data/debris_cbf_weights.pth', env_name='debris', plot=False):
    env = OrbitEnv(seed=seed) if env_name == 'orbit' else Debris(seed=seed)
    n, k, m = env.n_state, env.k_obstacle, env.m_control
    dang_km = env.dang_dist   # already in scaled km
    safe_km = env.safe_dist

    ctrl = NNController(n_state=n, k_obstacle=k, m_control=m)
    cbf  = CBF(n_state=n, k_obstacle=k, m_control=m)

    for path, net, label in [(ctrl_path, ctrl, 'controller'), (cbf_path, cbf, 'cbf')]:
        if not os.path.exists(path):
            sys.exit(f'weights not found: {path}  — has training completed at least one update?')
        net.load_state_dict(torch.load(path, map_location='cpu'))
        net.eval()
        print(f'loaded {label} from {path}')

    # orbit: load learned dynamics model for consistent state_error computation
    dyn_model = None
    if env_name == 'orbit':
        dyn_path = './data/orbit_dynamics_weights.pth'
        if os.path.exists(dyn_path):
            dyn_model = NNDynamics(n_state=n, m_control=m)
            dyn_model.load_state_dict(torch.load(dyn_path, map_location='cpu'))
            dyn_model.eval()
            print(f'loaded dynamics model from {dyn_path}')
        else:
            print('orbit_dynamics_weights.pth not found — using Euler CW fallback for state_error')

    collisions = 0
    min_seps = []
    state_error = np.zeros(n, dtype=np.float32)

    # For the plot we record the last episode in full detail.
    rec_states, rec_obs, rec_u = [], [], []

    for ep in range(episodes):
        state, obstacle, goal = env.reset()
        state_error[:] = 0
        done = False
        recording = plot and (ep == episodes - 1)
        if recording:
            rec_states = [state.copy()]
            rec_obs    = [obstacle.copy()]
            rec_u      = []

        while not done:
            u_nom = env.nominal_controller(state, goal)
            with torch.no_grad():
                u = ctrl(
                    torch.from_numpy(state.reshape(1, n).astype(np.float32)),
                    torch.from_numpy(obstacle.reshape(1, k, n).astype(np.float32)),
                    torch.from_numpy(u_nom.reshape(1, m).astype(np.float32)),
                    torch.from_numpy(state_error.reshape(1, n).astype(np.float32)),
                ).numpy().squeeze()
            state_next, state_nominal_next_euler, obstacle, goal, done = env.step(u)
            if dyn_model is not None:
                with torch.no_grad():
                    s_t = torch.from_numpy(state.reshape(1, n).astype(np.float32))
                    u_t = torch.from_numpy(u.reshape(1, m).astype(np.float32))
                    ds_pred = dyn_model(s_t, u_t).numpy().squeeze()
                state_nominal_next = state + env.dt * ds_pred
            else:
                state_nominal_next = state_nominal_next_euler
            state_error = (state_next - state_nominal_next) / env.dt
            state = state_next
            if recording:
                rec_states.append(state.copy())
                rec_obs.append(obstacle.copy())
                rec_u.append(u.copy())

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

    if not plot:
        return

    states_arr = np.array(rec_states)    # (T+1, 6)
    obs_arr    = np.array(rec_obs)       # (T+1, k, 6)
    u_arr      = np.array(rec_u)         # (T, 3)
    os.makedirs('./data', exist_ok=True)
    out = './data/trajectory_plot.png'

    if env_name == 'orbit':
        _plot_orbit(states_arr, obs_arr, u_arr, dang_km, safe_km, out)

    else:
        # Debris: show the nominal slot-holding trajectory on the SAME episode.
        # We saved the recorded states from a SABLAS run; now replay the identical
        # initial state through the nominal controller by re-using the recorded
        # obstacle sequence (obs_arr already contains the debris positions at each
        # step, so we can simulate forward from states_arr[0] using CW + nominal).
        from envs.env_debris import A_S, B_S, TIME_UNIT as TU, VEL_SCALE as VS
        dt = env.dt
        nom_states = [states_arr[0].copy()]
        s_nom = states_arr[0].astype(np.float64)
        for t in range(len(states_arr) - 1):
            u_n = env.nominal_controller(s_nom.astype(np.float32), None).astype(np.float64)
            s_nom = s_nom + dt * (s_nom @ A_S.T + u_n @ B_S.T)
            nom_states.append(s_nom.astype(np.float32).copy())
        nom_arr = np.array(nom_states)
        _plot_debris(states_arr, nom_arr, obs_arr, u_arr, dang_km, safe_km, out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ctrl', default='./data/debris_controller_weights.pth')
    ap.add_argument('--cbf',  default='./data/debris_cbf_weights.pth')
    ap.add_argument('--env', default='debris', choices=['debris', 'orbit'],
                    help='which environment to evaluate (must match training)')
    ap.add_argument('--plot', action='store_true',
                    help='save trajectory plot of the last episode to ./data/trajectory_plot.png')
    a = ap.parse_args()
    main(a.episodes, a.seed, a.ctrl, a.cbf, a.env, a.plot)
