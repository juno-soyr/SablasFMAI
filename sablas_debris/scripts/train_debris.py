"""Train SABLAS on the orbit debris-field environment (envs/env_orbit.py).
Same loop as scripts/train_drone.py; the nominal model is the analytical CW model of the env.

    python scripts/train_debris.py [--steps 1000000] [--horizon 1] [--seed 0]

--horizon 1 (default) runs the repo's one-step Trainer unchanged; --horizon K > 1 uses the chained K-step
loss of modules/trainer_multistep.py.
"""
import os
import sys
sys.path.insert(1, os.path.abspath('.'))

import argparse
import numpy as np
import torch
from envs.env_orbit import OrbitEnv, TIME_UNIT, VEL_SCALE
from envs.env_orbit_moving import MovingDebrisOrbitEnv
from modules import config
from modules import utils
from modules.dataset import Dataset
from modules.trainer import Trainer
from modules.trainer_multistep import WindowDataset, MultiStepTrainer
from modules.network import CBF, NNController
from envs import cw_env as E

np.set_printoptions(4)

# The evaluation scripts load the BEST weights; the latest ones are kept next to them.
CBF_BEST, CTRL_BEST = './data/debris_cbf_weights.pth', './data/debris_controller_weights.pth'
CBF_LAST, CTRL_LAST = './data/debris_cbf_weights_last.pth', './data/debris_controller_weights_last.pth'
MIN_EPISODES = 5    # episodes a controller must have run before it can be scored


def cpu_state_dict(model):
    """Weights as CPU tensors, so checkpoints load on any machine."""
    return {k_: v.detach().cpu() for k_, v in model.state_dict().items()}


def main(steps, seed, device='auto', eps_action=0.2, explore_noise=0.1, horizon=1,
         a_max=0.05, dang_deriv_weight=0.0, deriv_warmup=20, eps_deriv=0.3, moving=False,
         model_error=False, estimated_param=None, max_steps=600):
    env_kwargs = dict(seed=seed, model_error=model_error, estimated_param=estimated_param,
                      max_steps=max_steps)
    env = MovingDebrisOrbitEnv(**env_kwargs) if moving else OrbitEnv(**env_kwargs)
    if moving and horizon == 1:
        print('WARNING: --moving with --horizon 1: the upstream one-step Trainer evaluates h_next against the '
              'current debris positions (static assumption); use --horizon K > 1 to train on the real next '
              'positions', flush=True)
    n_state, k, m, n_pos = env.n_state, env.k_obstacle, env.m_control, env.n_pos
    torch.manual_seed(seed); np.random.seed(seed)

    use_cuda = torch.cuda.is_available() if device == 'auto' else device == 'cuda'
    if use_cuda and not torch.cuda.is_available():
        sys.exit('--device cuda requested but torch cannot see a CUDA GPU (install a CUDA build of PyTorch)')
    gpu_id = 0 if use_cuda else -1
    print('debris:', 'moving' if moving else 'static', '| training on', 'cuda:0 (' + torch.cuda.get_device_name(0) + ')' if use_cuda else 'cpu',
          '| horizon', horizon, '| eps_action', eps_action, '| explore', explore_noise,
          '| a_max', a_max, '| dang_deriv_w', dang_deriv_weight, '| deriv_warmup', deriv_warmup, flush=True)

    nn_controller = NNController(n_state=n_state, k_obstacle=k, m_control=m)
    cbf = CBF(n_state=n_state, k_obstacle=k, m_control=m)
    if use_cuda:                          # move the networks BEFORE the Trainer builds its optimisers
        nn_controller.cuda(gpu_id); cbf.cuda(gpu_id)
    # data collection runs one sample per step, which is faster on the CPU than on the GPU:
    # keep a CPU copy of the controller and refresh it after every network update
    actor = NNController(n_state=n_state, k_obstacle=k, m_control=m)
    actor.load_state_dict(cpu_state_dict(nn_controller))

    nominal_dyn_torch = env.nominal_dynamics_torch    # known (analytical) CW nominal model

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
                                   deriv_warmup=deriv_warmup, **trainer_args)
    win = {key: [] for key in ('state', 'obstacle', 'u_nominal', 'state_error')}   # last `horizon` steps

    state, obstacle, goal = env.reset()
    state_error = np.zeros((n_state,), dtype=np.float32)

    safety_rate, collision_rate = 0.0, float('nan')
    os.makedirs('./data', exist_ok=True)

    # Best checkpoint. Each controller is scored on the episodes it ran before the next update
    # (exploration noise included): the fraction that reached the goal without a collision,
    # ties broken by fewer collisions. An episode spanning an update counts for the newer one.
    policy_ckpt = (cpu_state_dict(cbf), cpu_state_dict(nn_controller))   # weights the actor runs
    ep = {'n': 0, 'ok': 0, 'col': 0, 'from': 0}    # 'from': update step that produced the controller
    best = {'score': None, 'step': None}

    def score_and_keep():
        """Score the controller in policy_ckpt; save it as the best if it beats the previous best."""
        if ep['n'] < MIN_EPISODES:
            return ' | previous controller: only {} episodes, not scored'.format(ep['n'])
        score = (ep['ok'] / ep['n'], -ep['col'] / ep['n'])
        tag = ''
        if best['score'] is None or score > best['score']:
            best['score'], best['step'] = score, ep['from']
            torch.save(policy_ckpt[0], CBF_BEST)
            torch.save(policy_ckpt[1], CTRL_BEST)
            tag = ', new best (saved)'
        return ' | previous controller: {}/{} episodes reached the goal safely, {} collided{}'.format(
            ep['ok'], ep['n'], ep['col'], tag)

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

        # obstacle_next: the k nearest debris seen from state_next, at their next positions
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

        state_error = (state_next - state_nominal_next) / env.dt

        state, obstacle, goal = state_next, obstacle_next, goal_next

        if horizon == 1:
            ready = all(len(b) > 0 for b in (dataset.buffer_safe, dataset.buffer_dang, dataset.buffer_mid))
        else:
            ready = dataset.ready()
        if np.mod(i, config.POLICY_UPDATE_INTERVAL) == 0 and i > 0 and ready:
            best_msg = score_and_keep()
            # upstream's eps_action = 0.2 caps the residual at ~0.01 m/s^2 here, far too little to dodge
            ret = trainer.train_cbf_and_controller(eps_action=eps_action, eps_deriv=eps_deriv)
            loss_np, acc_np = ret[0], ret[1]
            deriv_scale_str = ' deriv_scale: {:.2f},'.format(ret[2]) if len(ret) > 2 else ''
            print('step: {}, train h and u, loss: {:.3f},{} safety rate: {:.3f}, '
                  'episode collision rate: {:.3f}, acc: {}{}'.format(
                      i, loss_np, deriv_scale_str, safety_rate, collision_rate, acc_np, best_msg), flush=True)
            policy_ckpt = (cpu_state_dict(cbf), cpu_state_dict(nn_controller))
            actor.load_state_dict(policy_ckpt[1])                     # refresh the data-collection copy
            torch.save(policy_ckpt[0], CBF_LAST)
            torch.save(policy_ckpt[1], CTRL_LAST)
            ep = {'n': 0, 'ok': 0, 'col': 0, 'from': i}

        if done:
            collided = float(env.min_sep_m < E.D_SAFE)          # interpolated minimum distance
            collision_rate = collided if np.isnan(collision_rate) else collision_rate * 0.98 + collided * 0.02
            reached = np.linalg.norm(state[:3] - goal[:3]) < env.goal_tol
            ep['n'] += 1
            ep['col'] += int(collided)
            ep['ok'] += int(reached and not collided)
            state, obstacle, goal = env.reset()
            state_error = np.zeros((n_state,), dtype=np.float32)
            win = {key: [] for key in win}

    # score the controller of the last update too
    print('end of training' + score_and_keep(), flush=True)
    if best['score'] is None:
        print('no controller ran {} episodes: no best weights saved; the latest are in {} and {}'.format(
            MIN_EPISODES, CBF_LAST, CTRL_LAST), flush=True)
    else:
        print('best weights: controller from the update at step {} (0 = untrained) ({:.0%} of its episodes reached the goal safely), '
              'saved as {} and {}'.format(best['step'], best['score'][0], CBF_BEST, CTRL_BEST), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--steps', type=int, default=config.TRAIN_STEPS, help='environment steps (repo: 1e6)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'],
                    help='network updates on the GPU if available (auto), or force cpu / cuda')
    ap.add_argument('--horizon', type=int, default=1,
                    help='transitions per training window; 1 = the repo\'s one-step loss')
    ap.add_argument('--eps-action', type=float, default=1.0,
                    help='free residual size in units of u_max (upstream drone: 0.2; 1.0 = full thrust)')
    ap.add_argument('--explore-noise', type=float, default=0.1,
                    help='std of noise added to the command while collecting data (0 = upstream)')
    ap.add_argument('--a-max', type=float, default=0.05,
                    help='(--horizon > 1 only) max thrust in m/s² for the analytic barrier and dodgeability filter')
    ap.add_argument('--dang-deriv-weight', type=float, default=0.0,
                    help='(--horizon > 1 only) weight on derivative loss inside the keep-out zone (0 = drop it, 1 = upstream)')
    ap.add_argument('--deriv-warmup', type=int, default=20,
                    help='(--horizon > 1 only) training updates before derivative losses reach full weight')
    ap.add_argument('--moving', action='store_true',
                    help='moving debris (envs/env_orbit_moving.py) instead of the static field')
    ap.add_argument('--eps-deriv', type=float, default=0.3,
                    help='minimum dodgeability-derivative margin (analytic CBF scale: safe~1.25, '
                         'mid~0–1.25); 0.3 creates violations in mid zone for 5–10 m/s closing')
    ap.add_argument('--model-error', action='store_true',
                    help='use ECI + J2 + thruster errors as the real dynamics (black-box mode); '
                         'nominal model stays analytic CW')
    ap.add_argument('--sysid', action='store_true',
                    help='load data/estimated_model_orbit.npz as the nominal model '
                         '(requires running sysid_orbit.py first; implies --model-error)')
    ap.add_argument('--max-steps', type=int, default=600,
                    help='episode length cap in control steps of 10 s (600 = 100 min, ~1 orbit)')
    a = ap.parse_args()
    if a.sysid:
        a.model_error = True
    estimated_param = None
    if a.sysid:
        f = './data/estimated_model_orbit.npz'
        if not os.path.exists(f):
            sys.exit(f'--sysid: {f} not found — run python scripts/sysid_orbit.py first')
        estimated_param = np.load(f)
        print(f'loaded estimated model from {f}', flush=True)

    main(a.steps, a.seed, a.device, a.eps_action, a.explore_noise, a.horizon,
         a.a_max, a.dang_deriv_weight, a.deriv_warmup, a.eps_deriv, a.moving,
         model_error=a.model_error, estimated_param=estimated_param, max_steps=a.max_steps)
