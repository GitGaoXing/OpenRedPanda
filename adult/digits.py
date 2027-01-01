"""The five digits of a forefoot, each by itself, and the false thumb that presses against them.

`rig.py` bends the front of a foot as one piece, which is enough on the ground. A hand that takes hold of something also needs its digits one by one. Each has two bones: the lower one turns about the
root of the digit, the upper one about its middle. The false thumb is no digit but an enlarged bone at the inner side of the wrist: it only pushes the skin over it against the palm.
With all of them at rest the bones do what hand and front of the foot do; only the two short outer digits then bend about their own middle.

A leg of a pose may carry `digits`: (6, 2) numbers, for digits 1 (innermost) to 5 the degrees by which it bends and by which it is spread outwards, then the false thumb from 0 to 1.
"""
import numpy as np
from scipy.spatial.transform import Rotation
import shape as S
import poses as P

COUNT = 11                                              # bones of a hand: lower and upper one of every digit, then the false thumb
NAMES = [f'digit{k}{part}' for k in range(1, 6) for part in ('', '_tip')]+['false_thumb']
LAID = np.clip(1-(P.BALL['fore'][0]-np.array([a[0] for a in S.Paw('fore').a]))/np.array([b[0]+.3-a[0] for a, b in zip(S.Paw('fore').a, S.Paw('fore').b)]), 0, 1)          # share of the turn of the front of the foot that each digit makes as the heel of the hand lifts: those whose knuckles lie farther back leave the ground first
UPPER = .55                                             # share of the bend that the upper bone takes
WEB = 14                                                # how often the shares are averaged over the skin, on the net of 48,737 points
PRESS = np.array([.12, .42, -.30])                      # way of the skin over the false thumb, left hand, cm
SHORT = 0, 4                                             # the innermost and the outermost end behind the line about which the front of the foot bends: they bend about their own middle
CLOSED, FIRST = 30., .5                                  # degrees up to which the front of a closing hand bends as one, and the share of what lies beyond that the roots of the digits take
REST = np.zeros((6, 2))
_paw = S.Paw('fore')
GO = [g for _, g, _ in _paw.claws]                      # which way each digit points
ROOT = [np.asarray(a) for a in _paw.a]
MIDDLE = [np.asarray(b)-g*.9*r for b, g, r in zip(_paw.b, GO, _paw.r)]


def about(R, at):
    """A turn about a place, as (3, 4)."""
    at = np.asarray(at, float)
    return np.c_[R, at-R@at]


def times(a, b):
    return np.c_[a[:, :3]@b[:, :3], a[:, :3]@b[:, 3]+a[:, 3]]


def mirrored(m, side):
    k = np.array([1, side, 1.])
    return np.c_[m[:, :3]*k*k[:, None], m[:, 3]*k]


def joints(k, bend, spread):
    """Turns of the lower and the upper bone of digit `k` of a left hand within the standing hand."""
    z = P.turn(np.degrees(np.arctan2(GO[k][1], GO[k][0])), 'z')
    turn = lambda a: z@P.turn(-a)@z.T
    return about(P.turn(spread, 'z')@turn(bend*(1-UPPER)), ROOT[k]), about(turn(bend*UPPER), MIDDLE[k])


def closing(hand, toes):
    """The bend of the whole front of the foot within the hand, as the turns (5, 3, 3) of the roots of the digits and of what lies beyond. A hand that rolls off the ground bends at the roots alone.
    One that closes far bends at the roots too, or it would fold along one line like a hinge. controls.py and web/joints.js have the same."""
    a = Rotation.from_matrix(hand[:, :3].T@toes[:, :3]).as_rotvec(); much = np.linalg.norm(a)
    first = FIRST*max(much-np.radians(CLOSED), 0)/(much+1e-9); up = float(a[1] < 0)
    return [Rotation.from_rotvec(a*np.asarray(x)[:, None]).as_matrix() for x in (LAID*up+first*(1-up), np.full(5, (1-first)*(1-up)))]


def bones(b):
    """Matrices (22, 3, 4) of the digits of both hands of a pose."""
    out = []
    for name, side in (('foreL', 1), ('foreR', -1)):
        g = b.legs[name]
        hand, toes = (np.c_[f.R, f.new-f.R@f.old] for f in (g.frames[3], g.toes))
        d = getattr(g, 'digits', None)
        d = REST if d is None else np.asarray(d, float)
        base, rest = closing(hand, toes)
        for k in range(5):
            at = MIDDLE[k] if k in SHORT else P.TIP['fore']*[1, 0, 1]
            low, up = about(base[k], ROOT[k]*[1, side, 1]), about(rest[k], at*[1, side, 1])
            if d[k].any():
                one, two = (mirrored(m, side) for m in joints(k, *d[k]))
                low, up = times(low, one), times(up, two)
            low = times(hand, low)
            out += [low, times(low, up)]
        m = np.c_[np.eye(3), PRESS*[1, side, 1]*d[5, 0]]
        out.append(times(hand, m))
    return np.array(out)


def shares(v, w, near_):
    """`near_` replaces every value by the mean of its neighbours on the skin. `w` (n, 46) are the shares of the bones of rig.py. What hand and front of the foot have on a digit goes to the bones of that digit: the shares with that taken off, and those of the digits (n, 22)."""
    w, out = w.copy(), np.zeros((len(v), 2*COUNT), 'f')
    step = lambda x: np.clip(x, 0, 1)**2*(3-2*np.clip(x, 0, 1))
    for j, side in enumerate((1, -1)):
        a = 8+5*j
        i = np.flatnonzero((w[:, a+3]+w[:, a+4] > 1e-4) & (v[:, 0] > 33) & (v[:, 2] < 5) & (v[:, 1]*side > 0))
        p = v[i]*[1, side, 1]
        far, on, tips = [], [], []
        for root, tip, go, middle, r in zip(ROOT, _paw.b, GO, MIDDLE, _paw.r):
            d = np.asarray(tip)-root
            t = np.clip((p-root)@d/(d@d), 0, 1.4)[:, None]
            far.append(np.linalg.norm((p-root-t*d)*[1, 1, .5], axis=1)); on.append(step(((p-root)@go+.55)/1.5))
            tips.append(step(((p-middle)@go)/(1.3*r)+.5))       # past its own middle: the short digits end behind the line about which the front of the foot bends
        far, on, tips = np.array(far).T, np.array(on).T, np.array(tips).T
        near = np.exp(-(far**2-(far**2).min(1)[:, None])/.3)
        u = np.zeros((len(v), 5), 'f'); u[i] = near/near.sum(1)[:, None]*on
        for _ in range(max(2, round(WEB*len(v)/48737))):     # the skin between two digits goes with both
            u += .5*(near_@u-u)
        u = u[i]
        hand, toes = w[i, a+3].copy(), w[i, a+4].copy()
        k = 11*j
        up = np.maximum(toes[:, None], (hand+toes)[:, None]*tips)
        out[np.ix_(i, range(k, k+10, 2))] = u*((hand+toes)[:, None]-up)
        out[np.ix_(i, range(k+1, k+11, 2))] = u*up
        rest = 1-u.sum(1)
        q = p-P.A.FALSE_THUMB
        thumb = np.exp(-(q[:, 0]/1.5)**2-(np.maximum(q[:, 1]+.9, 0)/1.3)**2-(np.maximum(q[:, 2]-.4, 0)/1.1)**2)*rest
        out[i, k+10] = thumb*hand
        w[i, a+3], w[i, a+4] = hand*(rest-thumb), toes*rest
    return w, out
