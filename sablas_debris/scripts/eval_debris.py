"""Quick post-training evaluation.

    python scripts/eval_debris.py [--moving] [--model-error | --sysid] [--episodes 200] [--seed 42] [--plot]

Loads the best weights trained for the same variant (see modules/debris_variants.py),
runs N episodes in that variant, and prints the collision rate and mean minimum separation.

With --plot the script also saves ./data/trajectory_plot_<field>_<mode>.png showing the last
episode's trajectory against the nominal reference and obstacles.

Nominal reference shown in the plot: the go-to-goal trajectory of the nominal
controller alone, from the same start and goal (SABLAS disabled).  Four panels:
overview zoomed to the debris the path comes near, close-up of the avoidance
manoeuvre, min-sep / thrust vs time, displacement from nominal vs time.
A second figure, ./data/trajectory_3d_<field>_<mode>.png, shows the same episode in 3-D with the
debris keep-out spheres (the 2-D panels drop the cross-track coordinate z).
"""
import os, sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
import torch
from envs import cw_env as E
from modules.network import CBF, NNController
from modules.debris_variants import add_variant_args, variant, make_env, weight_paths, describe


# ------------------------------------------------------------------ plotting

def _plot_orbit(states, nom_states, goal, obstacles, u_hist, dang_km, safe_km, out_path):
    """Trajectory plot for the orbit environment — four panels (go-to-goal version).

    Panel 1 (top-left)  — min-sep heat-map, zoomed to the debris the path interacts with
        (SABLAS and nominal paths, start, goal).  x-y projection.
    Panel 2 (top-right) — close-up of the avoidance manoeuvre: the steps where the
        spacecraft is inside the safe radius of a debris piece.  Debris is drawn as its
        cross-section at the spacecraft's z at closest approach; path coloured by
        displacement from the nominal trajectory, arrows mark the largest deviations.
    Panel 3 (bot-left)  — min separation and thrust vs time, avoidance window shaded.
    Panel 4 (bot-right) — displacement from nominal vs time, avoidance window shaded.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    pos, nom_pos = states[:, :3], nom_states[:, :3]
    obs = obstacles[:, :3]
    seps_all = np.linalg.norm(obs[None, :, :] - pos[:, None, :], axis=-1)   # (T+1, N)
    seps_km = seps_all.min(axis=-1)
    disp = np.linalg.norm(pos - nom_pos, axis=1)
    t_steps = np.arange(len(pos))

    # avoidance window: contiguous steps around closest approach inside the safe radius
    i_ca = int(np.argmin(seps_km))
    lo = hi = i_ca
    while lo > 0 and seps_km[lo - 1] < safe_km:
        lo -= 1
    while hi < len(pos) - 1 and seps_km[hi + 1] < safe_km:
        hi += 1
    has_window = seps_km[i_ca] < safe_km

    def _peaks(idx_pool, n=3, gap=10):
        out = []
        for idx in idx_pool[np.argsort(disp[idx_pool])[::-1]]:
            if all(abs(idx - p) > gap for p in out):
                out.append(int(idx))
            if len(out) == n:
                break
        return out
    peak_colors = ['#e63946', '#f4a261', '#2a9d8f']
    win_idx = np.arange(lo, hi + 1)
    peaks_win = _peaks(win_idx)
    peaks_all = _peaks(t_steps)

    def _limits(pts, margin, min_half):
        c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        half = max(0.5 * (pts.max(axis=0) - pts.min(axis=0)).max() + margin, min_half)
        return (c[0] - half, c[0] + half), (c[1] - half, c[1] + half)

    def _debris(ax, xlim, ylim, z_slice=None):
        for op in obs:
            r_d, r_s = dang_km, safe_km
            if z_slice is not None:            # cross-section of the spheres at z_slice
                dz = abs(op[2] - z_slice)
                if dz >= r_s:
                    continue
                r_s = np.sqrt(r_s**2 - dz**2)
                r_d = np.sqrt(max(dang_km**2 - dz**2, 0.0))
            if not (xlim[0] - r_s < op[0] < xlim[1] + r_s and ylim[0] - r_s < op[1] < ylim[1] + r_s):
                continue
            if r_d > 0:
                ax.add_patch(mpatches.Circle((op[0], op[1]), r_d, color='red', alpha=0.18, zorder=1))
                ax.add_patch(mpatches.Circle((op[0], op[1]), r_d, color='red', fill=False,
                                             lw=1.5, alpha=0.8, zorder=2))
            ax.add_patch(mpatches.Circle((op[0], op[1]), r_s, color='orange', fill=False,
                                         lw=1, ls='--', alpha=0.5, zorder=2))
            ax.plot(op[0], op[1], 'rx', ms=8, zorder=3)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # ── Panel 1: zoomed overview (debris the path comes near) ─────────
    near = seps_km < 2 * safe_km
    focus = np.vstack([nom_pos[:, :2], goal[None, :2], pos[near, :2], pos[:1, :2]])
    xl, yl = _limits(focus, safe_km, 2 * safe_km)
    _debris(ax1, xl, yl)
    ax1.plot(nom_pos[:, 0], nom_pos[:, 1], 'k--', lw=1.2, alpha=0.6, label='Nominal (go-to-goal)', zorder=3)
    sc1 = ax1.scatter(pos[:, 0], pos[:, 1], c=np.clip(seps_km, 0, safe_km),
                      cmap='RdYlGn', vmin=0, vmax=safe_km, s=6, zorder=4)
    plt.colorbar(sc1, ax=ax1, label='Min sep (km)')
    if has_window:
        wx, wy = _limits(np.vstack([pos[win_idx, :2], nom_pos[win_idx, :2]]), dang_km, safe_km)
        ax1.add_patch(mpatches.Rectangle((wx[0], wy[0]), wx[1] - wx[0], wy[1] - wy[0], fill=False,
                                         ec='blue', lw=1.2, ls=':', zorder=5, label='Avoidance close-up'))
    ax1.plot(pos[0, 0], pos[0, 1], 'go', ms=8, zorder=5, label='Start')
    ax1.plot(goal[0], goal[1], 'k*', ms=14, zorder=5, label='Goal')
    ax1.set_xlim(xl); ax1.set_ylim(yl); ax1.set_aspect('equal')
    ax1.set_xlabel('Radial x (km)'); ax1.set_ylabel('Along-track y (km)')
    ax1.set_title('Trajectory near debris (x-y projection, coloured by min sep)')
    ax1.legend(fontsize=8, loc='best'); ax1.grid(True, alpha=0.3)

    # ── Panel 2: avoidance close-up ──────────────────────────────────
    if has_window:
        wx, wy = _limits(np.vstack([pos[win_idx, :2], nom_pos[win_idx, :2]]), dang_km, safe_km)
        z_ca = pos[i_ca, 2]
        _debris(ax2, wx, wy, z_slice=z_ca)
        ax2.plot(nom_pos[:, 0], nom_pos[:, 1], 'k--', lw=1.5, alpha=0.6, label='Nominal', zorder=3)
        sc2 = ax2.scatter(pos[:, 0], pos[:, 1], c=disp, cmap='plasma',
                          vmin=0, vmax=max(disp[win_idx].max(), 1e-6), s=10, zorder=4)
        plt.colorbar(sc2, ax=ax2, label='Displacement from nominal (km)')
        ax2.plot(pos[i_ca, 0], pos[i_ca, 1], 'o', mfc='none', mec='blue', ms=14, mew=2, zorder=6,
                 label=f'Closest approach (step {i_ca}, {seps_km[i_ca]:.2f} km)')
        for rank, (idx, col) in enumerate(zip(peaks_win, peak_colors)):
            ax2.annotate('', xy=(pos[idx, 0], pos[idx, 1]), xytext=(nom_pos[idx, 0], nom_pos[idx, 1]),
                         arrowprops=dict(arrowstyle='->', color=col, lw=2.0))
            ax2.plot(pos[idx, 0], pos[idx, 1], 'o', color=col, ms=8, zorder=6,
                     label=f'Peak {rank+1} (step {idx}, {disp[idx]:.2f} km)')
            ax2.plot(nom_pos[idx, 0], nom_pos[idx, 1], '+', color=col, ms=10, mew=2, zorder=6)
        ax2.set_xlim(wx); ax2.set_ylim(wy); ax2.set_aspect('equal')
        ax2.set_title(f'Avoidance close-up, steps {lo}-{hi} (debris sliced at z = {z_ca:.1f} km)')
        ax2.legend(fontsize=7, loc='best')
    else:
        ax2.text(0.5, 0.5, f'No debris within safe radius ({safe_km:.1f} km)\n'
                 f'closest approach {seps_km[i_ca]:.2f} km at step {i_ca}',
                 ha='center', va='center', transform=ax2.transAxes)
        ax2.set_title('Avoidance close-up')
    ax2.set_xlabel('Radial x (km)'); ax2.set_ylabel('Along-track y (km)'); ax2.grid(True, alpha=0.3)

    # ── Panel 3: min-sep + thrust timeline ────────────────────────────
    ax3.plot(t_steps, seps_km, 'b-', lw=1.5, label='Min separation')
    ax3.axhline(dang_km, color='red', ls='--', lw=1.2, label=f'Danger {dang_km:.1f} km')
    ax3.axhline(safe_km, color='orange', ls='--', lw=1.2, label=f'Safe {safe_km:.1f} km')
    ax3.fill_between(t_steps, 0, dang_km, color='red', alpha=0.10)
    if u_hist is not None and len(u_hist):
        ax3b = ax3.twinx()
        ax3b.bar(np.arange(len(u_hist)), np.linalg.norm(u_hist, axis=-1),
                 color='purple', alpha=0.25, width=1.0)
        ax3b.set_ylabel('Thrust magnitude (norm)', color='purple', fontsize=8)
        ax3b.tick_params(axis='y', labelcolor='purple')
    ax3.set_xlabel('Step'); ax3.set_ylabel('Min separation (km)')
    ax3.set_title('Min separation and thrust vs time')
    ax3.set_ylim(0, max(3 * safe_km, 1.1 * seps_km[:max(hi, 1) + 1].max()))

    # ── Panel 4: displacement vs time ────────────────────────────────
    ax4.plot(t_steps, disp, color='steelblue', lw=1.5, label='Displacement from nominal')
    ax4.fill_between(t_steps, 0, disp, alpha=0.15, color='steelblue')
    for rank, (idx, col) in enumerate(zip(peaks_all, peak_colors)):
        ax4.axvline(idx, color=col, ls='--', lw=1.2)
        ax4.plot(idx, disp[idx], 'o', color=col, ms=8, zorder=5,
                 label=f'Peak {rank+1}: step {idx} ({disp[idx]:.2f} km)')
    ax4.set_xlabel('Step'); ax4.set_ylabel('Displacement (km)')
    ax4.set_title('Displacement from nominal go-to-goal trajectory')
    ax4.set_ylim(bottom=0)

    for ax in (ax3, ax4):
        if has_window:
            ax.axvspan(lo, hi, color='blue', alpha=0.08, label='Avoidance window')
        ax.legend(fontsize=8, loc='upper right'); ax.grid(True, alpha=0.3)

    fig.suptitle('Orbit env — SABLAS controller evaluation', fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'plot saved → {out_path}')
    plt.show()


def _plot_orbit_3d(states, nom_states, goal, obstacles, dang_km, safe_km, out_path):
    """3-D view of the same episode in the LVLH frame (x radial, y along-track, z cross-track).

    Every debris piece is drawn as its keep-out sphere (radius dang_km); pieces the path
    comes within safe_km of are drawn darker. The SABLAS path is coloured by the true 3-D
    minimum separation, as in panel 1 of the 2-D plot; the dashed line is the nominal path.
    A segment joins the closest-approach point to the debris piece it is closest to.
    Drag the axes in the interactive window to rotate.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    pos, nom_pos, obs = states[:, :3], nom_states[:, :3], obstacles[:, :3]
    seps_all = np.linalg.norm(obs[None, :, :] - pos[:, None, :], axis=-1)   # (T+1, N)
    seps_km = seps_all.min(axis=-1)
    i_ca = int(np.argmin(seps_km))
    j_ca = int(np.argmin(seps_all[i_ca]))
    near = seps_all.min(axis=0) < safe_km                                    # pieces the path passes near

    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(projection='3d')

    # keep-out spheres
    uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 24), np.linspace(0, np.pi, 12))
    sx, sy, sz = np.cos(uu) * np.sin(vv), np.sin(uu) * np.sin(vv), np.cos(vv)
    for j, op in enumerate(obs):
        ax.plot_surface(op[0] + dang_km * sx, op[1] + dang_km * sy, op[2] + dang_km * sz,
                        color='red', alpha=0.30 if near[j] else 0.07, linewidth=0, shade=False)
        ax.scatter(*op, color='red', marker='x', s=30, alpha=1.0 if near[j] else 0.4)

    # view: equal-scale cube around the debris field, start and goal (3-D axes do not clip,
    # so path points outside the cube are hidden instead)
    pts = np.vstack([obs, pos[:1], goal[None, :3]])
    c = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    half = 0.5 * (pts.max(axis=0) - pts.min(axis=0)).max() + dang_km
    inside = lambda p: np.all(np.abs(p - c) <= half, axis=-1)
    left_view = not inside(pos).all()

    # nominal and SABLAS paths
    nom_vis = np.where(inside(nom_pos)[:, None], nom_pos, np.nan)
    ax.plot(nom_vis[:, 0], nom_vis[:, 1], nom_vis[:, 2], 'k--', lw=1.2, alpha=0.7, label='Nominal (go-to-goal)')
    keep = inside(pos[:-1]) & inside(pos[1:])
    segs = np.stack([pos[:-1], pos[1:]], axis=1)[keep]
    lc = Line3DCollection(segs, cmap='RdYlGn', norm=plt.Normalize(0, safe_km), linewidths=2.5)
    lc.set_array(np.clip(seps_km[:-1][keep], 0, safe_km))
    ax.add_collection3d(lc)
    fig.colorbar(lc, ax=ax, shrink=0.6, pad=0.08, label='Min separation, 3-D (km)')

    # markers
    ax.scatter(*pos[0], color='green', s=60, label='Start', depthshade=False)
    ax.scatter(*goal[:3], color='black', marker='*', s=150, label='Goal', depthshade=False)
    ax.scatter(*pos[i_ca], facecolors='none', edgecolors='blue', s=150, linewidths=2, depthshade=False,
               label=f'Closest approach (step {i_ca}, {seps_km[i_ca]:.2f} km)')
    ax.plot(*np.stack([pos[i_ca], obs[j_ca]]).T, color='blue', lw=1, ls=':')

    ax.set_xlim(c[0] - half, c[0] + half); ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_zlim(c[2] - half, c[2] + half); ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel('Radial x (km)'); ax.set_ylabel('Along-track y (km)'); ax.set_zlabel('Cross-track z (km)')
    title = f'Episode in 3-D (keep-out spheres r = {dang_km:.1f} km; darker = passed within {safe_km:.1f} km)'
    if left_view:
        title += (f'\npath leaves the debris field (up to {np.abs(pos - c).max():.0f} km from its centre); '
                  'the part outside the view is not drawn')
    ax.set_title(title)
    ax.legend(fontsize=8, loc='upper left')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'plot saved → {out_path}')
    plt.show()


# ------------------------------------------------------------------ main eval

def main(episodes=200, seed=42, ctrl_path=None, cbf_path=None, plot=False, moving=False, mode='cw'):
    env = make_env(moving, mode, seed)
    paths = weight_paths(moving, mode)
    ctrl_path, cbf_path = ctrl_path or paths['ctrl'], cbf_path or paths['cbf']
    print(describe(moving, mode))
    if plot and moving:
        print('--plot draws debris at fixed positions, so it is skipped with --moving')
        plot = False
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
            state_next, state_nominal_next, obstacle, goal, done = env.step(u)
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
    u_arr      = np.array(rec_u)         # (T, 3)
    os.makedirs('./data', exist_ok=True)
    tag = '{}_{}'.format('moving' if moving else 'static', mode)
    out = f'./data/trajectory_plot_{tag}.png'

    # nominal go-to-goal trajectory from the same start (nominal model, no SABLAS)
    nom_states = [states_arr[0].astype(np.float64)]
    for _ in range(len(states_arr) - 1):
        s_nom = nom_states[-1]
        u_n = env.nominal_controller(s_nom, env.goal).astype(np.float64)
        nom_states.append(s_nom + env.dt * env.nominal_dynamics_np(s_nom, u_n))
    _plot_orbit(states_arr, np.array(nom_states), env.goal, env.obstacle,
                u_arr, dang_km, safe_km, out)
    _plot_orbit_3d(states_arr, np.array(nom_states), env.goal, env.obstacle,
                   dang_km, safe_km, f'./data/trajectory_3d_{tag}.png')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--episodes', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--ctrl', default=None, help='controller weights (default: best weights of this variant)')
    ap.add_argument('--cbf',  default=None, help='CBF weights (default: best weights of this variant)')
    add_variant_args(ap)
    ap.add_argument('--plot', action='store_true',
                    help='save trajectory plots of the last episode to ./data/trajectory_{plot,3d}_<field>_<mode>.png')
    a = ap.parse_args()
    moving, mode = variant(a)
    main(a.episodes, a.seed, a.ctrl, a.cbf, a.plot, moving, mode)
