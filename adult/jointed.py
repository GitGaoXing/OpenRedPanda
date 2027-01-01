"""Every joint of the animal as numbers that can be turned one by one, and the skin that goes with them: what the page for checking joints (`jointpage.py`) is made of.

The poses of poses.py say where a hand stands, and the elbow follows. Here it is the other way round: a pose is the turn of every bone against the one it hangs on, 0 in the standing pose of the size
table. Each joint turns about three axes one after the other. The first bends it, the second moves the far end sideways, the third turns the bone about its own length.
The page runs this very file, together with rig.py and audit.py, inside the browser (Pyodide). So the skin it shows is the skin of the films, not a copy of the rules.
"""
from dataclasses import dataclass
import numpy as np
import shape                                           # noqa: F401  (finds the drawings)
import digits
import poses as P
import posed
import rig

unit = lambda a: np.asarray(a, float)/np.linalg.norm(a)
MIRROR = np.array([1., -1, 1])
X, Y, Z = np.eye(3)
_, TAIL, TAILAXES = rig.tail_frames(P.standing())
SECTIONS = dict(tail0=(0, 1), tail1=(1, 5), tail2=(5, 10), tail3=(10, 14), tail4=(14, 18))       # which bones of the tail share a slider
LIFT = 60.                                              # cm by which the animal hangs above the ground while its joints are tried, so that a stretched leg is not stopped by it
FOLLOWS = 'neck', 'hands', 'sits', 'lying', 'turned', 'seat', 'thighs'                          # what a pose says about its flesh beside the bones
SHARES = 'sits', 'lying'


def turned(axis, a):
    """Right-handed turn by `a` degrees about an axis."""
    x, y, z = axis
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    a = np.radians(a)
    return np.eye(3)+np.sin(a)*k+(1-np.cos(a))*k@k


@dataclass
class Joint:
    bone: str
    parent: str
    at: np.ndarray                                      # where it turns, in the standing pose
    axes: np.ndarray                                    # rows: the three axes


def axes(along, first, way1, way2, seen, way3):
    """Three axes at right angles: about `first` as far as it stands across the bone, sideways, and along the bone. The signs are such that a positive turn moves the far end
    of the bone in the directions `way1` and `way2`, and the direction `seen` towards `way3`."""
    u = unit(along); a = unit(first-(first@u)*u); b = np.cross(u, a)
    sign = lambda x, p, way: x*np.sign(np.cross(x, p)@way)
    return np.array([sign(a, u, way1), sign(b, u, way2), sign(u, seen, way3)])


def joints():
    """All joints, parents before children, under the names of posed.BONES."""
    out = []
    names = ('pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2', 'head')
    for i, (up, k) in enumerate(zip(names, names[1:]), 2):
        out.append(Joint(k, up, P.SKULL if k == 'head' else P.SPINE[i], axes(X, Y, Z, Y, Y, Z)))
    for side, n in ((1, 'L'), (-1, 'R')):
        def add(k, up, at, ax):
            m = np.array([1, side, 1.])
            out.append(Joint(f'{k}.{n}', up if up in names else f'{up}.{n}', np.asarray(at, float)*m, ax*m*side))      # a mirrored turn goes about the mirrored axis the other way round
        top, sho, elb, wri, _ = P.FORE
        add('blade', 'chest', top+(sho-top)*P.PIVOT, axes(sho-top, Y, X, Y, X, Y))
        add('upperarm', 'blade', sho, axes(elb-sho, Y, X, Y, wri-elb, Y))
        add('forearm', 'upperarm', elb, axes(wri-elb, Y, X, Y, X, Y))
        add('hand', 'forearm', wri, axes(X, Y, -Z, Y, -Y, Z))
        add('fingers', 'hand', P.BALL['fore'], axes(X, Y, -Z, Y, -Y, Z))
        hip, kne, ank = P.HIND[:3]
        add('thigh', 'pelvis', hip, axes(kne-hip, Y, X, Y, X, Y))
        add('shin', 'thigh', kne, axes(ank-kne, Y, Z, Y, X, Y))
        add('foot', 'shin', ank, axes(X, Y, Z, Y, -Y, Z))
        add('toes', 'foot', P.BALL['hind'], axes(X, Y, -Z, Y, -Y, Z))
    for i in range(rig.TAILS):
        out.append(Joint(f'tail{i+1:02}', f'tail{i:02}' if i else 'pelvis', TAIL[i], axes(TAILAXES[i][:, 0], TAILAXES[i][:, 1], Z, Y, Y, Z)))
    return out


JOINTS = joints()


def standing():
    """The numbers of the standing pose: for every joint three turns and the three centimetres by which it is moved off its place, seen from the bone it hangs on; the pelvis; the digits."""
    return dict(turns=np.zeros((len(JOINTS), 6)), pelvis=np.eye(4)[:3], digits=np.zeros((2, 6, 2)))


def bones(s):
    """Matrices {bone: (3, 4)} from the standing pose. web/joints.js has the same."""
    T = {'pelvis': np.asarray(s['pelvis'], float)}
    for j, x in zip(JOINTS, s['turns']):
        m = T[j.parent]
        R = m[:, :3]@turned(j.axes[0], x[0])@turned(j.axes[1], x[1])@turned(j.axes[2], x[2])
        T[j.bone] = np.c_[R, m[:, :3]@(j.at+x[3:])+m[:, 3]-R@j.at]
    return T


def read(T, bends=None):
    """The numbers of a pose given by its matrices: the reverse of `bones`."""
    s = standing()
    s['pelvis'] = np.asarray(T['pelvis'], float)
    for j, x in zip(JOINTS, s['turns']):
        up, m = T[j.parent], T[j.bone]
        a = j.axes; hand = np.linalg.det(a)             # the third axis may point against the product of the first two
        R = a@up[:, :3].T@m[:, :3]@a.T                  # seen along the axes
        # R = X(p) Y(q) Z(r), every angle counted by the hand of the axes
        x[:3] = hand*np.degrees([np.arctan2(-R[1, 2], R[2, 2]), np.arcsin(np.clip(R[0, 2], -1, 1)), np.arctan2(-R[0, 1], R[0, 0])])
        x[3:] = up[:, :3].T@(m[:, :3]@j.at+m[:, 3]-up[:, 3])-j.at
    if bends is not None:
        s['digits'] = np.array(bends, float)
    return s


def of(b):
    """The numbers of a pose of motion.py."""
    d = [getattr(b.legs[k], 'digits', None) for k in rig.KINDS[:2]]
    return read(posed.matrices(b), [digits.REST if x is None else x for x in d])


def flat(x):
    """What a pose says about its flesh, as one row of numbers."""
    return np.concatenate([np.ravel(a) for part in x for a in (part if isinstance(part, (tuple, list)) else (part,))]).astype(float)


def like(x, row):
    """The reverse of `flat`, in the form of x."""
    at = 0

    def take(a):
        nonlocal at
        if isinstance(a, (tuple, list)):
            return type(a)(take(k) for k in a)
        n = np.size(a); r = row[at:at+n]; at += n
        return np.reshape(r, np.shape(a)) if np.ndim(a) else float(r[0])
    return take(x)


class Pose:
    """Lays the skin for numbers as above. `start` is a pose of motion.py from which somebody went on: how its flesh lies is written there by hand, posed.py knows it only nearly. So the pose keeps what
    is written and adds what posed.py says about the change since. Without `start` the animal hangs in the air, and its flesh is that of an animal on four feet."""
    def __init__(self, start=None):
        self.start = start
        if start is not None:
            s = of(start)
            self.first = posed.Posed(bones(s), s['digits'])

    def body(self, T, bends):
        if self.start is None:
            b = posed.Posed({k: m+np.array([0, 0, 0, LIFT])*[[0], [0], [1]] for k, m in T.items()}, bends)
            b.hands = [rig.Flesh.straight(b, k) for k in rig.KINDS[:2]]       # with the sole flat it is the hand of a standing animal, in line with the forearm that of a raised one
            return b
        b = posed.Posed(T, bends)
        for k in FOLLOWS:
            if not hasattr(self.start, k):              # on four feet nothing is written about it, and posed.py finds nothing
                if k in ('hands',):
                    b.hands = (0., 0.)
                elif hasattr(b, k):
                    delattr(b, k)
                continue
            now = getattr(self.start, k)
            if hasattr(b, k) and hasattr(self.first, k):
                a, c, d = (flat(q if isinstance(q, (tuple, list)) else [q]) for q in (now, getattr(b, k), getattr(self.first, k)))
                if len(a) == len(c) == len(d):
                    a = a+c-d
                    if k in SHARES or k == 'hands':
                        a = np.clip(a, 0, 1)
                    now = like(now, a)
            setattr(b, k, now)
        for k, g in b.legs.items():                     # where a forearm was twisted after its flesh was laid (sitting.py), the balls under the skin go on from there too
            was, first = self.start.legs[k].solid[0], self.first.legs[k].solid[0]
            Q = g.frames[2].R@self.first.legs[k].frames[2].R.T
            g.solid[0].c = g.solid[0].c+(was.c-first.c)@Q.T
            g.solid[0].axes = [now+(x-y)@Q.T for now, x, y in zip(g.solid[0].axes, was.axes, first.axes)]
        return b

    def lay(self, r, T, bends, look=None):
        """The skin, and the pose it lies on."""
        b = self.body(T, bends)
        v = r.place(b, look or rig.Face())[0]
        return (v-[0, 0, LIFT] if self.start is None else v), b


# ---------------------------------------------------------------- what the page takes along
KEEP = 'v', 'n', 'h', 'neck', 'ribs', 'scalp', 'pinna', 'above', 'up'                            # a number or a row of numbers for every point


def packed(r):
    """A Rig as plain arrays, without the coat."""
    r.place(P.standing(), rig.Face(mouth=1.))           # this looks up `above`
    e = r.flesh
    out = {k: np.asarray(getattr(r, k), 'f') for k in KEEP}
    out |= dict(q=r.q.astype('i4'), jaws=r.jaws.astype('i4'), nape=r.nape.astype('i4'), around=r.around, evenv=e.v.astype('f'), evenq=e.q.astype('i4'), fore=e.balls['fore'], hind=e.balls['hind'])
    for k in ('w', 'led'):
        a = np.where(getattr(r, k) > 1e-6, getattr(r, k), 0).astype('f')
        i, j = np.nonzero(a)
        out |= {f'{k}_i': i.astype('i4'), f'{k}_j': j.astype('u1'), f'{k}_x': a[i, j], f'{k}_n': np.array(a.shape[1])}
    return out


class Bald:
    """Stands for the skin of shape.py: all that rig.Flesh asks it for."""
    def __init__(self, d):
        self.lean, self.balls = True, {k: d[k] for k in ('fore', 'hind')}

    def leg_fur(self, z, kind, n):
        return self.balls[kind]


def unpacked(d, lips=None):
    """The Rig back from its arrays."""
    import mesh
    r = rig.Rig.__new__(rig.Rig)
    for k in KEEP:
        setattr(r, k, d[k].astype(float) if k != 'up' else d[k])
    r.q, r.jaws, r.nape, r.around, r.rest, r.skin = d['q'].astype(int), d['jaws'].astype(int), d['nape'].astype(int), d['around'], P.standing(), Bald(d)
    for k in ('w', 'led'):
        a = np.zeros((len(r.v), int(d[f'{k}_n'])), 'f'); a[d[f'{k}_i'], d[f'{k}_j']] = d[f'{k}_x']
        setattr(r, k, a)
    r.lids, r.mimic, r.lips = {}, np.zeros(0, int), lips
    r.handed()
    kept, mesh.even = mesh.even, lambda *_: (d['evenv'].astype(float), d['evenq'].astype(int))
    try:
        r.flesh = rig.Flesh(r)
    finally:
        mesh.even = kept
    return r


class Bench:
    """What the page asks for. `lay` is quick enough to follow a hand that stops, `faults` comes after it."""
    def __init__(self, d, lips):
        import audit
        import muscles
        self.muscles = muscles
        self.rig, self.audit = unpacked(d, lips), audit
        self.pose, self.key = Pose(), None
        s = standing()
        self.rest = self.pose.lay(self.rig, bones(s), s['digits'])[0]
        self.look = audit.Bare(self.rig, self.rest)

    def start(self, name=None, t=0.):
        """Begins from a moment of a motion, or from the standing pose: the numbers of that pose, its mouth and ears."""
        if (name, t) != self.key or self.pose is None:
            import motion
            b, look, _ = motion.CLIPS[name].at(t) if name else (None, rig.Face(), None)
            self.pose, self.key = Pose(b), (name, t)
            self.first = of(b) if name else standing(), look
        s, look = self.first
        return dict(turns=s['turns'].ravel().tolist(), pelvis=s['pelvis'].ravel().tolist(), digits=s['digits'].ravel().tolist(), face=[look.mouth, *look.ears[0], *look.ears[1]])

    def lay(self, name, t, s, flesh=False):
        """The skin for the numbers `s` as `start` gives them, and with `flesh` the muscles, row by row."""
        self.start(name, t)
        s = {k: np.asarray(x, float) for k, x in s.items()}
        s = dict(turns=s['turns'].reshape(-1, 6), pelvis=s['pelvis'].reshape(3, 4), digits=s['digits'].reshape(2, 6, 2), face=s['face'])
        f = s['face']
        self.v, b = self.pose.lay(self.rig, bones(s), s['digits'], rig.Face(mouth=float(f[0]), ears=(tuple(f[1:4]), tuple(f[4:7]))))
        up = LIFT if self.pose.start is None else 0.
        m = [r[:, ::2].reshape(-1, 3)-[0, 0, up] for k in rig.KINDS for r, *_ in self.muscles.posed(b, k).values()] if flesh else []
        return self.v.astype('f'), np.concatenate(m).astype('f') if flesh else None

    def faults(self):
        """What is wrong with the skin laid last: parts in one another, folds, stretch."""
        import mesh
        x, v = self.look, self.v.astype(float)
        n = mesh.normals(v, x.q)[0]
        i = x.folds(v); i = i[~x.lips[i]]
        far = np.linalg.norm(v[x.edge[:, 0]]-v[x.edge[:, 1]], axis=1)/x.long
        return dict(through=[(a, round(deep, 2), point, other) for a, deep, point, other in x.deepest(v, n) if deep], folds=x.edge[i].tolist(),
                    stretched=round(float(np.quantile(far, .999)), 2), at=int(x.edge[far.argmax(), 0]))
