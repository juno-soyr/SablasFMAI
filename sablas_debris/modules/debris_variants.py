"""Debris-env variants shared by the train / eval / test / diagnose scripts, so each
(debris field, dynamics mode) pair gets its own weight files.

  field: static | moving
  mode:  cw           real = CW + random disturbance,       nominal = analytic CW
         model_error  real = ECI + J2 + thruster errors,     nominal = analytic CW
         sysid        real = ECI + J2 + thruster errors,     nominal = fitted A, B

Weights: ./data/debris_<field>_<mode>_{cbf,controller}_weights[_last].pth
"""
import os
import sys
import numpy as np

SYSID_MODEL = './data/estimated_model_orbit.npz'


def add_variant_args(ap):
    ap.add_argument('--moving', action='store_true',
                    help='moving debris (envs/env_orbit_moving.py) instead of the static field')
    ap.add_argument('--model-error', action='store_true',
                    help='black-box real dynamics (ECI + J2 + thruster errors); nominal stays analytic CW')
    ap.add_argument('--sysid', action='store_true',
                    help=f'black-box real dynamics with the fitted nominal model from {SYSID_MODEL} '
                         '(run scripts/sysid_orbit.py first)')


def variant(args):
    """(moving, mode) from parsed args."""
    mode = 'sysid' if args.sysid else 'model_error' if args.model_error else 'cw'
    return args.moving, mode


def make_env(moving, mode, seed, **kwargs):
    from envs.env_orbit import OrbitEnv
    from envs.env_orbit_moving import MovingDebrisOrbitEnv
    estimated_param = None
    if mode == 'sysid':
        if not os.path.exists(SYSID_MODEL):
            sys.exit(f'--sysid: {SYSID_MODEL} not found - run python scripts/sysid_orbit.py first')
        estimated_param = dict(np.load(SYSID_MODEL))
    Env = MovingDebrisOrbitEnv if moving else OrbitEnv
    return Env(seed=seed, model_error=mode != 'cw', estimated_param=estimated_param, **kwargs)


def weight_paths(moving, mode):
    """dict with keys cbf, ctrl (best weights) and cbf_last, ctrl_last."""
    stem = './data/debris_{}_{}'.format('moving' if moving else 'static', mode)
    return {'cbf': stem + '_cbf_weights.pth', 'ctrl': stem + '_controller_weights.pth',
            'cbf_last': stem + '_cbf_weights_last.pth', 'ctrl_last': stem + '_controller_weights_last.pth'}


def describe(moving, mode):
    return '{} debris, {} dynamics'.format('moving' if moving else 'static', mode)
