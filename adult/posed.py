"""A pose made from the matrices of its bones, as they are read from the Blender file (`take.py`).

The poses of motion.py come from angles and places and say by themselves how the flesh lies: which cushion the haunches make, how round a thigh is, how the neck is drawn out. A pose that somebody
has set in Blender has only bones. Here the rest is worked out from them, by rules that give for the poses of motion.py nearly what is written there.
"""
import numpy as np
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
import digits
import rig
import sleeping
from shape import step

BONES = ('pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2', 'head', *(f'{n}.{s}' for n in ('blade', 'upperarm', 'forearm', 'hand', 'fingers') for s in 'LR'),
         *(f'{n}.{s}' for n in ('thigh', 'shin', 'foot', 'toes') for s in 'LR'), *(f'tail{i+1:02}' for i in range(rig.TAILS)))
SITS = 13., 8.                                          # height of the hip joints from which on an animal begins to sit, and at which it does
DOWN = 25., 15.                                         # height of the chest from which on a sitting animal begins to lie, and at which it does
ROLL = 40.                                              # degrees the pelvis of a curled animal is tipped onto its hip
UPRIGHT = 81.                                           # degrees of the chest of an animal on its hind legs


def frame(m, old):
    """A bone of poses.py from its matrix (3, 4)."""
    old = np.asarray(old, float)
    return P.Frame(old, m[:, :3]@old+m[:, 3], m[:, :3])


def angles(R):
    """Degrees by which a bone of the back points to the left, has its left side up and points up in front."""
    return np.degrees([np.arctan2(-R[0, 1], R[1, 1]), np.arcsin(np.clip(R[2, 1], -1, 1)), np.arctan2(R[2, 0], R[2, 2])])


def leg(kind, side, frames, toes, chest=None, raised=0.):
    """A leg of poses.py from the frames of its bones: the same balls of flesh, joints and angles as poses.fore and poses.hind give."""
    m = np.array([1, side, 1.])
    g = P.Leg()
    g.frames, g.toes, g.rolls = frames, toes, True
    upper = P.slack(g, kind, side)
    a, b = P.LEGS[kind]
    b = b*m
    if kind == 'fore':
        top, sho, elb, wri, toe = [p*m for p in P.FORE]
        S = frames[0](sho)
        rise = (S-chest(sho))@chest.R
        q = chest.R.T@frames[0].R
        skin = P.Frame(sho, chest(sho)+chest.R@(rise*[1, 1, .3 if rise[2] > 0 else 1]), chest.R@P.turn(np.degrees(np.arctan2(q[2, 0], q[0, 0]))/2))
        on = [skin, upper, *frames[2:]]
        b = b*(1-raised)+P.hand(b)*raised
        g.joints = np.array([frames[0](top), S, frames[2](elb), frames[3](wri), toes(toe)])
        g.angles = dict(shoulder=P.angle(g.joints[0], S, g.joints[2]), elbow=P.angle(*g.joints[1:4]), wrist=P.angle(g.joints[2], g.joints[3], frames[3](toe)))
        g.stretch = np.linalg.norm(g.joints[3]-S)/sum(P.length(P.FORE)[1:3])
    else:
        hip, kne, ank, bal, toe = [p*m for p in P.HIND]
        on = [frames[0], upper, *frames[2:]]
        g.joints = np.array([frames[1](hip), frames[2](kne), frames[3](ank), frames[3](bal), toes(toe)])
        g.angles = dict(hip=P.angle(g.joints[0]+frames[0].R@np.array([12, 0, 3.6]), g.joints[0], g.joints[1]), knee=P.angle(*g.joints[:3]), ankle=P.angle(*g.joints[1:4]))
        g.stretch = np.linalg.norm(g.joints[2]-g.joints[0])/sum(P.length(P.HIND)[:2])
    tip = P.TIP[kind]
    w = np.clip((b[:, 0, 0]-tip[0]+1.4)/2.2, 0, 1)
    g.solid = [P.carry(a, m, P.leg_weights(a[:, 2], *rig.BLUR[kind]), on), P.move(b, np.c_[1-w, w], [frames[3], toes])]
    return g


class Posed:
    """A pose as rig.py wants it, from `T`, the matrices {bone: (3, 4)} from the standing pose, and from `bends`, (2, 6, 2) numbers of digits.py."""
    def __init__(self, T, bends=None, rest=None):
        T = {k: np.asarray(m, float) for k, m in T.items()}
        rest = rest or _rest()
        self.back = [frame(T[k], f.old) for k, f in zip(('pelvis', *BONES[:7]), rest.back)]
        self.pelvis, self.chest = self.back[0], self.back[5]
        self.head = frame(T['head'], P.SKULL)
        self.legs = {}
        for k, n in ((1, 'L'), (-1, 'R')):
            m = np.array([1, k, 1.])
            pin = (P.FORE[0]+(P.FORE[1]-P.FORE[0])*P.PIVOT)*m
            f = [frame(T[f'{b}.{n}'], p) for b, p in zip(('blade', 'upperarm', 'forearm', 'hand'), (pin, *(q*m for q in P.FORE[1:4])))]
            sole = f[3](P.LEGS['fore'][1].reshape(-1, 3)*m)[:, 2].min()
            up = float(step((sole-7)/4))                 # the hand hangs free or holds something
            g = self.legs['fore'+n] = leg('fore', k, f, frame(T[f'fingers.{n}'], P.TIP['fore']), self.chest, up)
            g.free = up
            if bends is not None:
                g.digits = np.asarray(bends[(1-k)//2], float)
            f = [self.pelvis, *(frame(T[f'{b}.{n}'], p) for b, p in zip(('thigh', 'shin', 'foot'), (q*m for q in P.HIND[:3])))]
            self.legs['hind'+n] = leg('hind', k, f, frame(T[f'toes.{n}'], P.TIP['hind']))
        self.hands = [self.legs[k].free for k in rig.KINDS[:2]]
        self._tail(np.array([T[f'tail{i+1:02}'] for i in range(rig.TAILS)]), rest)
        self._flesh()

    def _tail(self, T, rest):
        """The line of the tail through the places of its bones; the bones themselves are kept as they are."""
        from scipy.interpolate import CubicHermiteSpline
        at, p, R = rig.tail_frames(rest)
        q = np.einsum('ijk,ik->ij', T[:, :, :3], p)+T[:, :, 3]
        d = np.einsum('ijk,ik->ij', T[:, :, :3], R[:, :, 0])
        self.way, self.tailbones_ = rest.way, T
        line = CubicHermiteSpline(at, q, d)(np.minimum(rest.way, at[-1]))
        self.tail_line = line+np.maximum(rest.way-at[-1], 0)[:, None]*d[-1]

    def _flesh(self):
        yaw, roll, _ = angles(self.pelvis.R)
        h = self.pelvis.new[2]
        self.sits = sits = float(step((SITS[0]-h)/(SITS[0]-SITS[1])))
        chest = self.chest(P.SPINE[5])[2]
        self.lying = float(step((DOWN[0]-chest)/(DOWN[0]-DOWN[1])))*sits
        pitch = angles(self.chest.R)[2]
        round_ = self.head.R[:, 0]*[1, 1, 0], self.pelvis.R[:, 0]*[1, 1, 0]
        look = np.degrees(np.arccos(np.clip(round_[0]@round_[1]/(np.linalg.norm(round_[0])*np.linalg.norm(round_[1])+1e-9), -1, 1)))
        back = .4*float(step((look-20)/85))*float(step((35-pitch)/20))      # the nape of an animal that looks back over its shoulder
        up = float(np.clip(pitch/UPRIGHT, 0, 1))
        self.neck = tuple(np.array([.35*up-back, .12*up])*(1-sits)+np.array([.2, .2])*sits)
        if not sits:
            return
        # The cushion of the haunches and the eggs of the thighs, between upright and curled up.
        rump, side = float(np.clip(abs(roll)/ROLL, 0, 1)), 1 if roll >= 0 else -1
        self.turned = float(yaw)
        between = lambda k: sleeping.between(sleeping.UP[k], sleeping.DOWN[k], rump)
        s = between('seat')
        s[2] += max(h-sleeping.between(sleeping.UP['hips'], sleeping.DOWN['hips'], rump)[2], 0)
        self.seat = s[:3], s[3:6], s[6], s[7]
        eggs, Z = between('eggs'), P.turn(self.turned, 'z')
        self.thighs = []
        for j, (k, n) in enumerate(((1, 'L'), (-1, 'R'))):
            g = self.legs['hind'+n]
            p, q = ((g.joints[i]-self.pelvis.new*[1, 1, 0])@Z*[1, k, 1] for i in (0, 1))
            c = p+.57*(q-p)
            high, *half, tip, over = eggs[j if side > 0 else 1-j]
            self.thighs.append((np.array([c[0], c[1], high]), np.array(half), tip, np.degrees(np.arctan2(q[1]-p[1], q[0]-p[0]))-39, over))


_kept = []


def _rest():
    if not _kept:
        _kept.append(P.standing())
    return _kept[0]


def matrices(b):
    """The matrices of a pose under the names of BONES, as they would be read from the Blender file."""
    out = {k: np.c_[f.R, f.new-f.R@f.old] for k, f in zip(BONES, [*b.back[1:], b.head])}
    for name, g in b.legs.items():
        parts = ('blade', 'upperarm', 'forearm', 'hand', 'fingers') if name[:4] == 'fore' else ('hip', 'thigh', 'shin', 'foot', 'toes')
        out.update({f'{p}.{name[4]}': np.c_[f.R, f.new-f.R@f.old] for p, f in zip(parts, (*g.frames, g.toes)) if p != 'hip'})
    T = rig.matrices(b, _rest())
    out.update({f'tail{i+1:02}': T[28+i] for i in range(rig.TAILS)})
    return out
