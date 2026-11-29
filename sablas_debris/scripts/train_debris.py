"""Train SABLAS (repo code, moving-obstacle patch) on the debris-avoidance environment.
Same loop as scripts/train_drone.py, with obstacle_next stored and used.

    python scripts/train_debris.py [--steps 1000000] [--horizon 5] [--seed 0]

--horizon 1 runs the repo's one-step Trainer unchanged; --horizon K > 1 uses the chained K-step
loss of modules/trainer_multistep.py.
"""
import os
import sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
import torch
from envs.env_debris import Debris, TIME_UNIT, VEL_SCALE
from envs.env_orbit import OrbitEnv
from modules import config
from modules import utils
from modules.dataset import Dataset
from modules.trainer import Trainer
from modules.trainer_multistep import WindowDataset, MultiStepTrainer
from modules.network import CBF, NNController, NNDynamics
from envs import cw_env as E

np.set_printoptions(4)


def cpu_state_dict(model):
    """Weights as CPU tensors, so checkpoints load on any machine."""
    return {k_: v.detach().cpu() for k_, v in model.state_dict().items()}


_DYN_INTERVAL = 100    # steps between dynamics model training calls
_DYN_ITERS    = 10     # gradient steps per dynamics training call
_DYN_BATCH    = 256    # transitions per dynamics training batch
_DYN_BUF_MAX  = 20000  # max transitions in dynamics replay buffer
_DYN_WARMUP   = 500    # steps before switching state_error to learned model


def main(steps, seed, device='auto', eps_action=1.0, explore_noise=0.1, horizon=5,
         a_max=0.05, dang_deriv_weight=0.0, deriv_warmup=20, prior_weight=0.5,
         eps_deriv=0.3, avoid_weight=1.0, env_name='debris'):
    env = OrbitEnv(seed=seed) if env_name == 'orbit' else Debris(seed=seed)
    n_state, k, m, n_pos = env.n_state, env.k_obstacle, env.m_control, env.n_pos
    torch.manual_seed(seed); np.random.seed(seed)

    use_cuda = torch.cuda.is_available() if device == 'auto' else device == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        sys.exit('--device cuda requested but torch cannot see a CUDA GPU (install a CUDA build of PyTorch)')
    gpu_id = 0 if use_cuda else -1
    print('training on', 'cuda:0 (' + torch.cuda.get_device_name(0) + ')' if use_cuda else 'cpu',
          '| env', env_name, '| horizon', horizon, '| eps_action', eps_action, '| explore', explore_noise,
          '| a_max', a_max, '| dang_deriv_w', dang_deriv_weight, '| deriv_warmup', deriv_warmup, flush=True)

    nn_controller = NNController(n_state=n_state, k_obstacle=k, m_control=m)
    cbf = CBF(n_state=n_state, k_obstacle=k, m_control=m)
    if use_cuda:                          # move the networks BEFORE the Trainer builds its optimisers
        nn_controller.cuda(gpu_id); cbf.cuda(gpu_id)
    # data collection runs one sample per step, which is faster on the CPU than on the GPU:
    # keep a CPU copy of the controller and refresh it after every network update
    actor = NNController(n_state=n_state, k_obstacle=k, m_control=m)
    actor.load_state_dict(cpu_state_dict(nn_controller))

    # orbit: replace the analytical CW nominal model with a learned NNDynamics
    if env_name == 'orbit':
        from collections import deque
        import torch.nn.functional as F_nn
        dyn_model = NNDynamics(n_state, m)
        if use_cuda:
            dyn_model.cuda(gpu_id)
        dyn_opt = torch.optim.Adam(dyn_model.parameters(), lr=3e-4)
        dyn_buf  = deque(maxlen=_DYN_BUF_MAX)
        nominal_dyn_torch = dyn_model.forward   # trainer uses learned model
    else:
        dyn_model = None
        nominal_dyn_torch = env.nominal_dynamics_torch

    common = dict(n_state=n_state, k_obstacle=k, m_control=m, n_pos=n_pos,
                  safe_dist=env.safe_dist, dang_dist=env.dang_dist)
    trainer_args = dict(n_pos=n_pos, dt=env.dt, safe_dist=env.safe_dist, dang_dist=env.dang_dist,
                        action_loss_weight=0.1, gpu_id=gpu_id)
    if horizon == 1:
        dataset = Dataset(**common)
        trainer = Trainer(nn_controller, cbf, dataset, nominal_dyn_torch, **trainer_args)
    else:
        dataset = WindowDataset(**common)
        # a_max: convert real m/s² to scaled vel / scaled time for dodge_mask
        a_max_scaled = a_max * TIME_UNIT / VEL_SCALE
        trainer = MultiStepTrainer(nn_controller, cbf, dataset, nominal_dyn_torch,
                                   a_max=a_max_scaled, dang_deriv_weight=dang_deriv_weight,
                                   deriv_warmup=deriv_warmup, prior_weight=prior_weight,
                                   avoid_weight=avoid_weight, **trainer_args)
    win = {key: [] for key in ('state', 'obstacle', 'u_nominal', 'state_error')}   # last `horizon` steps

    state, obstacle, goal = env.reset()
    state_error = np.zeros((n_state,), dtype=np.float32)

    safety_rate, collision_rate = 0.0, float('nan')
    os.makedirs('./data', exist_ok=True)

    for i in range(steps):
        u_nominal = env.nominal_controller(state, goal)
        u = actor(
            torch.from_numpy(state.reshape(1, n_state).astype(np.float32)),
            torch.from_numpy(obstacle.reshape(1, k, n_state).astype(np.float32)),
            torch.from_numpy(u_nominal.reshape(1, m).astype(np.float32)),
            torch.from_numpy(state_error.reshape(1, n_state).astype(np.float32)))
        u = np.squeeze(u.detach().cpu().numpy())
        u = np.clip(u + explore_noise * np.random.standard_normal(u.shape), -1.0, 1.0)   # exploration; env clips too
        state_next, state_nominal_next, obstacle_next, goal_next, done = env.step(u)

        # obstacle_next: the debris moves, so the barrier at the next step needs its new position
        if horizon == 1:
            dataset.add_data(state, obstacle, u_nominal, state_next, state_error, obstacle_next)
        else:
            for key, v in zip(win, (state, obstacle, u_nominal, state_error)):
                win[key] = (win[key] + [v])[-horizon:]
            if len(win['state']) == horizon:                    # windows never cross an episode reset
                dataset.add_window(np.stack(win['state'] + [state_next]),
                                   np.stack(win['obstacle'] + [obstacle_next]),
                                   np.stack(win['u_nominal']), np.stack(win['state_error']))

        is_safe = int(utils.is_safe(state, obstacle, n_pos=n_pos, dang_dist=env.dang_dist))
        safety_rate = safety_rate * (1 - 1e-4) + is_safe * 1e-4

        # orbit: collect transition for dynamics model and compute learned state_error
        if env_name == 'orbit':
            dyn_buf.append((
                state.astype(np.float32),
                u.astype(np.float32),
                ((state_next - state) / env.dt).astype(np.float32),
            ))
            # train dynamics model every _DYN_INTERVAL steps
            if i % _DYN_INTERVAL == 0 and len(dyn_buf) >= _DYN_BATCH:
                buf_list = list(dyn_buf)
                idx = np.random.choice(len(buf_list), _DYN_BATCH, replace=False)
                s_b  = torch.from_numpy(np.array([buf_list[j][0] for j in idx]))
                u_b  = torch.from_numpy(np.array([buf_list[j][1] for j in idx]))
                ds_b = torch.from_numpy(np.array([buf_list[j][2] for j in idx]))
                if use_cuda:
                    s_b, u_b, ds_b = s_b.cuda(gpu_id), u_b.cuda(gpu_id), ds_b.cuda(gpu_id)
                for _ in range(_DYN_ITERS):
                    dyn_opt.zero_grad()
                    F_nn.mse_loss(dyn_model(s_b, u_b), ds_b).backward()
                    dyn_opt.step()
            # switch state_error to learned model once buffer has enough history
            if len(dyn_buf) >= _DYN_WARMUP:
                with torch.no_grad():
                    s_t = torch.from_numpy(state.reshape(1, n_state).astype(np.float32))
                    u_t = torch.from_numpy(u.reshape(1, m).astype(np.float32))
                    if use_cuda:
                        s_t, u_t = s_t.cuda(gpu_id), u_t.cuda(gpu_id)
                    ds_pred = dyn_model(s_t, u_t).cpu().numpy().squeeze()
                state_nominal_next_used = state + env.dt * ds_pred
            else:
                state_nominal_next_used = state_nominal_next   # Euler CW fallback during warmup
            state_error = (state_next - state_nominal_next_used) / env.dt
        else:
            state_error = (state_next - state_nominal_next) / env.dt

        state, obstacle, goal = state_next, obstacle_next, goal_next

        if horizon == 1:
            ready = all(len(b) > 0 for b in (dataset.buffer_safe, dataset.buffer_dang, dataset.buffer_mid))
        else:
            ready = dataset.ready()
        if np.mod(i, config.POLICY_UPDATE_INTERVAL) == 0 and i > 0 and ready:
            # upstream's eps_action = 0.2 caps the residual at ~0.01 m/s^2 here, far too little to dodge
            ret = trainer.train_cbf_and_controller(eps_action=eps_action, eps_deriv=eps_deriv)
            loss_np, acc_np = ret[0], ret[1]
            deriv_scale_str = ' deriv_scale: {:.2f},'.format(ret[2]) if len(ret) > 2 else ''
            print('step: {}, train h and u, loss: {:.3f},{} safety rate: {:.3f}, '
                  'episode collision rate: {:.3f}, acc: {}'.format(
                      i, loss_np, deriv_scale_str, safety_rate, collision_rate, acc_np), flush=True)
            actor.load_state_dict(cpu_state_dict(nn_controller))      # refresh the data-collection copy
            torch.save(cpu_state_dict(cbf), './data/debris_cbf_weights.pth')
            torch.save(cpu_state_dict(nn_controller), './data/debris_controller_weights.pth')
            if dyn_model is not None:
                torch.save(cpu_state_dict(dyn_model), './data/orbit_dynamics_weights.pth')

        if done:
            collided = float(env.min_sep_m < E.D_SAFE)          # interpolated minimum distance
            collision_rate = collided if np.isnan(collision_rate) else collision_rate * 0.98 + collided * 0.02
            state, obstacle, goal = env.reset()
            state_error = np.zeros((n_state,), dtype=np.float32)
            win = {key: [] for key in win}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=config.TRAIN_STEPS, help='environment steps (repo: 1e6)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                    help='network updates on the GPU if available (auto), or force cpu / cuda')
    ap.add_argument('--horizon', type=int, default=5,
                    help='transitions per training window; 1 = the repo\'s one-step loss')
    ap.add_argument('--eps-action', type=float, default=1.0,
                    help='free residual size in units of u_max (upstream drone: 0.2; 1.0 = full thrust)')
    ap.add_argument('--explore-noise', type=float, default=0.1,
                    help='std of noise added to the command while collecting data (0 = upstream)')
    ap.add_argument('--a-max', type=float, default=0.05,
                    help='max thrust in m/s² for the dodgeability filter (0 = enforce everywhere)')
    ap.add_argument('--dang-deriv-weight', type=float, default=0.0,
                    help='weight on derivative loss inside the keep-out zone (0 = drop it, 1 = upstream)')
    ap.add_argument('--deriv-warmup', type=int, default=20,
                    help='training updates before derivative losses reach full weight')
    ap.add_argument('--prior-weight', type=float, default=0.5,
                    help='weight on distance prior (eps*tanh(alpha*(d-dang_dist))); 0 = off')
    ap.add_argument('--eps-deriv', type=float, default=0.3,
                    help='minimum dodgeability-derivative margin (analytic CBF scale: safe~1.25, '
                         'mid~0–1.25); 0.3 creates violations in mid zone for 5–10 m/s closing')
    ap.add_argument('--avoid-weight', type=float, default=1.0,
                    help='weight on direct trajectory avoidance loss (relu(safe_dist - dist(xbar, obs))); '
                         '0 = off.  Much stronger controller gradient than the CBF derivative path.')
    ap.add_argument('--env', default='debris', choices=['debris', 'orbit'],
                    help='debris: station-keeping + moving debris (default); '
                         'orbit: free CW orbit + static obstacles (drone-like)')
    a = ap.parse_args()
    main(a.steps, a.seed, a.device, a.eps_action, a.explore_noise, a.horizon,
         a.a_max, a.dang_deriv_weight, a.deriv_warmup, a.prior_weight, a.eps_deriv,
         a.avoid_weight, a.env)
