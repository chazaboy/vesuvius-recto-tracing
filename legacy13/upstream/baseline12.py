"""CPU-only input adapter for frozen zalign and zalign-unseen-eval.
Pass ZYX uint8 native CT. Predict each view separately, average predictions.
No weights, network access or label-dependent decisions in this module.
"""
from pathlib import Path
import sys
import numpy as np

_ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(_ROOT / 'zalign'), str(_ROOT / 'damp'), str(_ROOT)]
from zalign.estimate import estimate_field, FieldParams
from zalign.resample import pool_21
from zal_cpu import estimate_native9_field, prepare_native_21, compute_shift, Native9Params
from second_peak_damping import estimate_damped_field


def _check(a, mode, native, out_z):
    if a.ndim != 3 or a.dtype != np.uint8 or not all(a.shape):
        raise ValueError('Expected nonempty uint8 ZYX CT')
    if a.shape[0] < (21 if native else 84):
        raise ValueError('Supply measured CT, Z >= 21 for native 9 um or >= 84 for 2.4 um')
    if out_z not in (17, 21) or mode not in ('official','native9','D3o','D6','D6_v2'):
        raise ValueError('Unknown mode or output depth')
    if mode == 'native9' and not native:
        raise ValueError('native9 requires native 9 um')


def _field(a, native, damped):
    if damped:
        if native:
            # Local adaptation ONLY: translate the competing peak band [5,14]
            # native 2.4um planes to [2,4] native 9um planes. Other parameters
            # are the upstream 9um settings, not a fit to any ink label.
            p = FieldParams(**vars(Native9Params()))
            return estimate_damped_field(a, p, neighbor_win=4, min_sep=2)['shift_damped']
        return estimate_damped_field(a)['shift_damped']
    if native:
        return estimate_native9_field(a)[0]
    return compute_shift(estimate_field(a), 'local', None, 0.)[0]


def views(vol, mode='D3o', *, native=True, out_z=17):
    """Returns a tuple of independent inference inputs (ZYX, uint8).
    native=True means 8–10 um, False means 2.4 um raw depth at matching XY.
    D3o order is -1,0,+1; D6 adds locally aligned -1,0,+1.
    native9 means raw and local-cubic on the upstream native branch.
    D6_v2 at native=True is explicitly an adaptation, not an upstream result.
    """
    a = np.asarray(vol)
    _check(a, mode, native, out_z)
    def sample(shift=None, interp='cubic'):
        b = prepare_native_21(a, shift, interp) if native else pool_21(a, shift)
        return np.ascontiguousarray(b[2:19] if out_z == 17 else b)
    official = sample()
    if mode == 'official':
        return (official,)
    if mode == 'native9':
        return (official, sample(_field(a, True, False)))
    step = np.float32(1 if native else 4)
    delta = np.full(a.shape[1:],step,np.float32)
    plain = (sample(-delta, 'linear'), official, sample(delta, 'linear'))
    if mode == 'D3o':
        return plain
    local = _field(a, native, mode == 'D6_v2')
    return plain + (sample(local-step), sample(local), sample(local+step))
