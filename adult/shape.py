"""The red panda as one distance function: the outer edge of its coat, made from the size table of the turnaround drawings.

Every part of the table becomes a closed mesh, every mesh a signed distance (negative inside), and the parts are joined with fillets.
Axes as in panda.py: +x nose, +y the animal's left, +z up, centimetres, ground at z = 0. The animal is symmetric, so points are folded to y >= 0.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
DRAWINGS = HERE.parent/'docs/turnaround'
sys.path.insert(0, str(DRAWINGS))
import panda as A
import surface as U

L = dict(A.LINES)                    # lines of the head in the measure of the head, counted from the ground
WORKERS = 8
DOME = 17.                           # height at which the upper end of a leg begins to close


def unit(v):
    return v/(np.linalg.norm(v, axis=-1, keepdims=True)+1e-12)


class Solid:
    """Signed distance to a closed mesh given as rows of rings (m, n, 3), each running round the part."""
    def __init__(self, rings, space=.13):
        V = np.asarray(rings, float)
        for axis in (0, 1):                               # even samples: more rows and columns where the mesh is coarse
            W = np.concatenate([V, V[:, :1]], 1) if axis else V
            step = np.linalg.norm(np.diff(W, axis=axis), axis=2).max(1-axis)
            t = np.concatenate([np.linspace(i, i+1, max(int(np.ceil(s/space)), 1), endpoint=False) for i, s in enumerate(step)])
            if not axis:
                t = np.r_[t, len(step)]
            i = np.minimum(t.astype(int), len(step)-1)
            f = (t-i).reshape([1, -1, 1] if axis else [-1, 1, 1])
            V = np.take(W, i, axis)*(1-f)+np.take(W, i+1, axis)*f
        a = np.gradient(V, axis=0)
        b = (np.roll(V, -1, 1)-np.roll(V, 1, 1))/2
        n = np.cross(a, b)
        size = np.linalg.norm(n, axis=2)
        n = n*np.sign(((V-V.mean((0, 1)))*n).sum())
        ok = size > 1e-7
        p, m = [V[ok]], [unit(n[ok])]
        for row, way in ((0, -1), (-1, 1)):               # flat ends of the stack
            r = V[row]
            c = r.mean(0)
            k = np.linspace(0, .97, max(int(np.linalg.norm(r-c, axis=1).max()/space), 2))
            p.append((c+(r-c)*k[:, None, None]).reshape(-1, 3))
            m.append(np.repeat(unit(V[row].mean(0)-V[row-way].mean(0))[None], len(p[-1]), 0))
        self.p, self.n = np.vstack(p), np.vstack(m)
        self.tree = cKDTree(self.p)
        self.lo, self.hi = self.p.min(0), self.p.max(0)

    def __call__(self, q, near=6.):
        """Distance and normal; points farther than `near` from the box of the part only get a lower bound."""
        out, n = np.empty(len(q)), np.zeros((len(q), 3))
        gap = np.linalg.norm(np.maximum(np.maximum(self.lo-q, q-self.hi), 0), axis=1)
        far = gap > near
        out[far] = gap[far]
        k = np.flatnonzero(~far)
        if len(k):
            d, i = self.tree.query(q[k], k=4, workers=WORKERS)
            w = 1/(d+.02)**2
            w /= w.sum(1)[:, None]
            s = np.einsum('ij,ijk,ijk->i', w, q[k][:, None]-self.p[i], self.n[i])
            # Beside an edge the plane of the nearest sample says too little: far away the distance to the sample itself counts.
            s = np.where(d[:, 0] > .25, np.sign(s)*np.maximum(np.abs(s), .7*d[:, 0]), s)
            out[k], n[k] = s, unit(np.einsum('ij,ijk->ik', w, self.n[i]))
        return out, n


def join(a, na, b, nb, k):
    """Union with a fillet. It fills only real corners: where the two surfaces run the same way they are not thickened."""
    corner = np.clip(np.linalg.norm(na-nb, axis=1)/np.sqrt(2), 0, 1)
    k = np.maximum(np.asarray(k)*corner*corner*(3-2*corner), 1e-6)
    h = np.maximum(k-np.abs(a-b), 0)/k
    t = np.clip(.5+(a-b)/(2*k), 0, 1)[:, None]
    return np.minimum(a, b)-h**3*k/6, unit(na*(1-t)+nb*t)


def loop(q, n):
    """`n` even points of a closed outline."""
    q = np.r_[q, q[:1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def sections(table, origin=(0, 0, 0), smooth=True, step=.12, n=96):
    """Rings of trunk or head."""
    d = A.dense(table, step, smooth)
    return np.array([np.c_[np.full(n, x+origin[0]), loop(A.ring(max(h, .02), t, b, *r, n=60), n)+[origin[1], origin[2]]] for x, t, b, h, *r in d])


def level(table, n=72):
    """Rings of a leg. Its upper end is a dome that lies inside the trunk."""
    d = A.dense(table)
    more = np.repeat(d[-1:] if d[-1, 0] > d[0, 0] else d[:1], 28, 0)
    more[:, 0] += np.arange(1, 29)*.12
    d = np.vstack([d, more]) if d[-1, 0] > d[0, 0] else np.vstack([more[::-1], d])
    u = np.clip((d[:, 0]-DOME)/(d[:, 0].max()+.05-DOME), 0, 1)
    d[:, [2, 4]] *= np.sqrt(1-u**2)[:, None]
    d[:, 3] -= 1.2*u**2
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    return np.array([np.c_[x+r*np.cos(t), y+w*np.sin(t), np.full(n, z)] for z, x, r, y, w in d])


def foot(table, n=72):
    """A foot without its toes: flat below."""
    d = A.dense(table)
    return np.array([np.c_[np.full(n, x), loop(A.ring(w, t, 0, .35, 2.4, 4, n=60), n)+[y, 0]] for x, t, y, w in d])


def chain(p, r, n=48):
    """Round tube with round ends along a line."""
    e = np.linspace(0, 1, 9)[1:-1]
    d = unit(np.gradient(p, axis=0))
    u = unit(np.cross(d, np.where(np.abs(d[:, 1:2]) > .9, [[1., 0, 0]], [[0, 1., 0]])))
    w = np.cross(d, u)
    t = np.linspace(0, 2*np.pi, n, endpoint=False)
    ring = lambda c, a, b, r: c+r*(np.cos(t)[:, None]*a+np.sin(t)[:, None]*b)
    first = [ring(p[0]-d[0]*r[0]*np.sqrt(1-k*k), u[0], w[0], r[0]*k) for k in e]
    last = [ring(p[-1]+d[-1]*r[-1]*np.sqrt(1-k*k), u[-1], w[-1], r[-1]*k) for k in e[::-1]]
    return np.array([*first, *[ring(*q) for q in zip(p, u, w, r)], *last])


def tail_tube():
    s, p = A.axis()
    r = PchipInterpolator(*A.TAIL.T)(s)
    e = np.linspace(0, 1, 200)**.6*(s+r).max()                 # the tail is the sweep of a ball, so its end is round
    r = np.sqrt(np.maximum(np.nanmax(np.where(abs(e[:, None]-s) < r, r**2-(e[:, None]-s)**2, 0), axis=1), 1e-3))
    line = np.stack([np.interp(e, s, p[:, i]) for i in range(3)], 1)+np.maximum(e-s[-1], 0)[:, None]*unit(p[-1]-p[-2])
    d = unit(np.gradient(line, axis=0))
    t = np.linspace(0, 2*np.pi, 72, endpoint=False)
    w = np.cross(d, [0, 1., 0])
    return line[:, None]+r[:, None, None]*(np.cos(t)[None, :, None]*np.array([0, 1., 0])+np.sin(t)[None, :, None]*w[:, None])


# The surface of the head passes the lines of the face within two millimetres instead of through each of them, or it would crease along them.
U.LOOSE = {**U.LOOSE, 'eye': 25, 'eyeball': 25, 'tear': 25, 'brow': 12, 'cheek': 8, 'muzzle': 6, 'bridge': 1.5, 'lip': .6, 'crown': 1.5}


def skull():
    return A.grown(U.skull()[0]+A.HEAD)


def jaw():
    return A.grown(U.jaw()+A.HEAD)


class Coat:
    """Outer edge of the coat, without ears and face."""
    # Fillets, about 1.8 times their radius.
    NAPE, THROAT, HIP, SHOULDER, ANKLE, RUMP = 5.6, 5.0, 2.6, 2.6, 1.6, 6.0

    def __init__(self):
        self.trunk, self.tail = Solid(sections(A.TRUNK)), Solid(tail_tube())
        self.fore, self.hind = Solid(level(A.FORE)), Solid(level(A.HIND))
        self.forefoot, self.hindfoot = Solid(foot(A.FOREFOOT)), Solid(foot(A.HINDFOOT))
        self.skull, self.jaw = Solid(skull()), Solid(jaw())

    def parts(self, p, near=6.):
        """Distances and normals of every part at points with y >= 0."""
        return {k: getattr(self, k)(p, near) for k in ('trunk', 'tail', 'fore', 'hind', 'forefoot', 'hindfoot', 'skull', 'jaw')}

    def __call__(self, p):
        p = p*[1, 1, 1]
        p[:, 1] = np.abs(p[:, 1])
        q = self.parts(p)
        x = p[:, 0]
        q['hindfoot'] = np.maximum(q['hindfoot'][0], heel(p)), q['hindfoot'][1]
        for k, more in dict(tail=1.2*step((x-0)/5), trunk=.6*step((-4.5-x)/3.5)).items():       # they sink into each other before they end
            q[k] = q[k][0]+more, q[k][1]
        head = join(*q['skull'], *q['jaw'], .5)
        fore = join(*q['fore'], *q['forefoot'], self.ANKLE)
        hind = join(*q['hind'], *q['hindfoot'], self.ANKLE)
        body = join(*q['trunk'], *q['tail'], self.RUMP)
        body = join(*body, *hind, self.HIP)
        body = join(*body, *fore, self.SHOULDER)
        return join(*body, *head, np.interp(p[:, 2], (15, 21), (self.THROAT, self.NAPE)))[0]


# ---------------------------------------------------------------- the skin that the hair grows from
import mouth as M                                     # noqa: E402
from sheet import SPLAY, paw                          # noqa: E402

step = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))
SIZE = A.SIZE
own = lambda p: A.shrunk(p)-A.HEAD                    # from the animal to the measure of the head, counted from the base of the skull
back = lambda h: A.grown(np.asarray(h, float)+A.HEAD)
H = {k: v-A.HEAD for k, v in L.items() if np.ndim(v) == 2 and np.shape(v)[1] == 3}       # the lines of the head in that measure


def heel(p, r=1.15, at=3.62):
    """The heel of the hind foot is round below: what lies outside this body is taken off its square end."""
    x, z = p[:, 0], p[:, 2]
    return np.where((x < at+r) & (z < r), np.hypot(x-at-r, z-r)-r, -1.)


def cut(a, na, b, nb, k):
    """What of the first solid lies outside the second, with a rounded edge."""
    d, n = join(-a, -na, b, nb, k)
    return -d, -n


def smin(a, b, k):
    h = np.maximum(k-np.abs(a-b), 0)/k
    return np.minimum(a, b)-h**3*k/6


class Eye:
    """Eyeball, lids and the gap between them, in the measure of the head; left side."""
    BALL, LID, SINK = .80, .085, .20                  # radius of the ball, thickness of the lids, how far the ball stands out of the gap

    def __init__(self):
        e = H['eye']
        self.mid = e.mean(0)
        n = np.linalg.svd(e-self.mid)[2][2]
        self.look = n*np.sign(n[0])
        self.out = unit(np.cross([0, 0, 1.], self.look))*1.
        self.out = self.out*np.sign(self.out[1])
        self.up = np.cross(self.look, self.out)
        self.m = np.array([self.look, self.out, self.up])
        self.line = ((e-self.mid)@self.m.T)[:, 1:]
        self.c = self.mid-self.look*(self.BALL-self.SINK)

    def edge(self, h):
        """Distance outwards from the edge of the gap, seen along the axis of the eye; 9 behind the ball."""
        q = (h-self.mid)@self.m.T
        return np.where(q[:, 0] > -.9, inside(q[:, 1:], self.line), 9.)


def inside(p, line):
    """Signed distance in the plane to a closed line, negative inside."""
    a, b = line, np.roll(line, -1, 0)
    d = b-a
    q = p[:, None]-a
    t = np.clip(np.einsum('ijk,jk->ij', q, d)/np.einsum('jk,jk->j', d, d), 0, 1)
    gap = np.sqrt(np.min(np.sum((q-t[..., None]*d)**2, -1), 1))
    over = (a[:, 1] > p[:, 1, None]) != (b[:, 1] > p[:, 1, None])
    cross = q[..., 0] < d[:, 0]*q[..., 1]/np.where(d[:, 1] == 0, 1e-12, d[:, 1])
    return np.where((over & cross).sum(1) % 2, -gap, gap)


class Nose:
    """Bare pad: the outline of the front view, filled up to a surface that follows the profile of the size table."""
    ROUND = .82

    def __init__(self):
        q = H['nose'][:, 1:]
        q = q[::max(len(q)//48, 1)]
        self.edge = q-(q.max(0)+q.min(0))/2*[0, 1]
        self.z = (q[:, 1].max()+q[:, 1].min())/2
        t = A.SKULL[A.SKULL[:, 0] > 14.2]                  # front line of the pad: height, place
        z, x = np.r_[t[:, 1], t[::-1, 2]], np.r_[t[:, 0], t[::-1, 0]]
        o = np.argsort(z)
        self.front = lambda v: np.interp(v, z[o], x[o])

    def bare(self, h):
        """How far a point lies outside the bare skin."""
        q = h[:, 1:]-[0, self.z]
        return np.maximum(inside(q, self.edge), .75*(14.25+.22*np.clip((h[:, 2]+7.6)/1.2, 0, 1)-h[:, 0]))

    def __call__(self, h):
        t = 1-.13*np.clip((14.6-h[:, 0])/.7, 0, 1)**1.5
        rim = inside((h[:, 1:]-[0, self.z])/t[:, None], self.edge)*t
        face = .8*(h[:, 0]-self.front(h[:, 2])+.46*(np.minimum(np.abs(h[:, 1]), 1.15*self.ROUND)/self.ROUND)**2.4)
        k = .34
        g = np.maximum(k-np.abs(rim-face), 0)/k
        return np.maximum(np.maximum(rim, face)+g*g*k/4, 13.6-h[:, 0])


HINGE = np.array([9.2, 3.7, .92])          # front of the root of the ear beside the crown


class Ear:
    """The left ear: a cup whose free edge is the line `ear_band`, with a thick rim, a deep hollow in front and a back that runs into the head."""
    RIM, DEEP, WALL, THICK = .30, 2.4, .92, .26                    # hair on the rim, depth of the hollow, width of the hollow against the line of the rim

    def __init__(self):
        from scipy.spatial import ConvexHull
        p, root = H['ear_band'], H['ear_root']
        tip = H['ear_tip'][0]
        k = np.linalg.norm(p-tip, axis=1).argmin()      # the upper outer corner stands out a little
        w = np.exp(-((np.arange(len(p))-k)/(len(p)/14))**2)[:, None]
        p = gaussian_filter1d(p+w*(tip-p[k]-[0, 0, .1])*.8, len(p)/28, axis=0, mode='nearest')
        root = root[root[:, 2] > -.45]
        self.p, self.root = p, root
        u = np.linspace(0, 1, 40)[:, None]
        some = lambda q: np.stack([np.interp(u[:, 0], np.linspace(0, 1, len(q)), q[:, i]) for i in range(3)], 1)
        s = np.linspace(0, 1.25, 12)[:, None, None]
        V = (some(p)+(some(root)-some(p))*s+1.5*np.clip(s*(1-s), 0, 1)*[0, 0, 1.]).reshape(-1, 3)
        hull, some = ConvexHull(V), []
        area = np.linalg.norm(np.cross(V[hull.simplices[:, 1]]-V[hull.simplices[:, 0]], V[hull.simplices[:, 2]]-V[hull.simplices[:, 0]]), axis=1)
        for n in hull.equations[np.argsort(-area), :3]:           # facets that nearly lie in one plane count once
            if not some or max(np.array(some)@n) < .97:
                some.append(n)
        self.planes = np.c_[some, -(V@np.array(some).T).max(0)]
        ring = np.vstack([p, p[-1]+(p[0]-p[-1])*np.linspace(.05, .95, 14)[:, None]])
        self.c = c = ring.mean(0)
        n = np.linalg.svd(ring-c)[2][2]
        self.front = n = n*np.sign(n[0])                # the way the ear opens
        self.rear = self.planes[self.planes[:, :3]@n < .6]          # without the opening
        self.out = unit(np.array([0, 1., 0])-n[1]*n)
        self.m = np.array([n, self.out, np.cross(n, self.out)])
        w = (root.mean(0)-c)@self.m.T
        self.lean = w[1:]/-w[0]                          # the hollow leans towards the root
        q = (ring-c)@self.m.T
        a = np.arctan2(q[:, 2], q[:, 1])
        i = np.argsort(a)
        self.a, self.r = np.r_[a[i]-2*np.pi, a[i], a[i]+2*np.pi], np.tile(np.hypot(q[i, 1], q[i, 2]), 3)
        t = np.linspace(-np.pi, np.pi, 361)              # the hollow has the same outline with its corners rounded
        r = np.interp(t, self.a, self.r)
        self.soft = t, np.minimum(gaussian_filter1d(r[:-1], 24, mode='wrap')[np.r_[0:360, 0]]*.99, r)
        # Between its two feet the ear is open: how far each direction points into that gap.
        foot, end = ((x-c)@self.m.T for x in (p[0], p[-1]))
        a0, a1 = np.arctan2(foot[2], foot[1]), np.arctan2(end[2], end[1])
        a0 = a0-2*np.pi if a0 > a1 else a0                 # from the inner foot below the ear to the outer one
        lies = (t-a0) % (2*np.pi)/((a1-a0) % (2*np.pi))
        self.gap = t, np.where(lies < 1, np.minimum(np.clip(lies/.18, 0, 1), np.clip((1-lies)/.18, 0, 1)), 0)
        wide = np.interp(np.linspace(0, 1, len(p)), *A.BAND.T)-self.RIM
        self.rim = Solid(chain(p, np.maximum(wide, .16)), .08)

    def cup(self, h):
        """Convex body between the line of the rim and the place where the back meets the head, with rounded edges."""
        d = h@self.planes[:, :3].T+self.planes[:, 3]
        k = .07
        top = d.max(1)
        w = np.exp((d-top[:, None])/k)
        n = unit(w@self.planes[:, :3])
        return top+k*np.log(w.sum(1))-.12, n

    def place(self, h, rounded=False):
        """Way into the hollow, and the distance from its axis as a share of the line of the rim."""
        q = (h-self.c)@self.m.T
        q[:, 1:] += np.maximum(-q[:, :1], 0)*-self.lean
        r = np.interp(np.arctan2(q[:, 2], q[:, 1]), *(self.soft if rounded else (self.a, self.r)))
        return -q[:, 0], np.hypot(q[:, 1], q[:, 2])/r, r

    def hollow(self, h, through=False):
        """The funnel. Between the feet of the ear its floor climbs evenly out to the head; `through` cuts the cup open there."""
        def d(h):
            s, w, r = self.place(h, True)
            q = (h-self.c)@self.m.T
            q[:, 1:] += np.maximum(-q[:, :1], 0)*-self.lean
            open_ = np.interp(np.arctan2(q[:, 2], q[:, 1]), *self.gap)
            k = self.WALL*(1+(1.6 if through else .10)*open_)
            deep = np.maximum(s, 0)/self.DEEP
            return (np.sqrt((w/k)**2+deep**2.4)*(1-open_)+(w/k+deep)*open_-1)*r*k
        e = 1e-3
        g = d(h)
        n = unit(np.stack([d(h+e*np.eye(3)[i])-g for i in range(3)], 1))
        w = h@self.rear[:, :3].T+self.rear[:, 3]        # it leaves a wall behind, and below as well unless it goes through
        if through:
            w = w-9*(self.rear[:, :3]@self.m[2] < -.55)
        k = .16                                         # all these walls run into each other in curves
        w = np.c_[w+self.THICK, g]
        top = w.max(1)
        e = np.exp((w-top[:, None])/k)
        return top+k*np.log(e.sum(1))-.03, unit(e[:, :-1]@self.rear[:, :3]+e[:, -1:]*n)


class Paw:
    """Toes of a left foot, and where its claws come out."""
    def __init__(self, kind):
        self.kind = kind
        _, self.toes, _ = paw(kind)
        self.a, self.b, self.r, self.claws = [], [], [], []
        for k, (x, y, r) in enumerate(self.toes):
            w = np.radians(SPLAY[k])
            go = np.array([np.cos(w), np.sin(w), 0])
            r_ = .76*r
            tip = np.array([x, y, 0])+go*(.45*r)+[0, 0, r_+.22]
            self.b.append(tip); self.a.append(tip-go*2.1*r+[0, 0, .75*r]); self.r.append(r_)
            self.claws.append((tip+go*r_*.55+[0, 0, r_*.12], go, r))

    def __call__(self, p):
        out, n = np.full(len(p), 9.), np.zeros_like(p)
        for a, b, r in zip(self.a, self.b, self.r):
            d = b-a
            t = np.clip((p-a)@d/(d@d), 0, 1)[:, None]
            q = p-a-t*d
            q = q*[1, 1, 1.05]
            g = np.linalg.norm(q, axis=1)
            e, m = g-r*(1.08-.08*t[:, 0]), q/(g+1e-9)[:, None]
            out, n = join(out, n, e, m, .32)
        return out, n


class Skin:
    """Distance to the surface the hair grows from, in the animal's own measure."""
    TRUNK, TAIL, LEG, FOOT, CROWN, CHEEK, MUZZLE = 2.0, 2.3, 1.9, .42, 1.0, 1.5, .17

    def __init__(self):
        self.coat = Coat()
        self.eye, self.nose, self.ear = Eye(), Nose(), Ear()
        self.paws = dict(fore=Paw('fore'), hind=Paw('hind'))
        self.nostril = A.NOSTRIL

    def head_fur(self, h):
        """Thickness of the coat on the head, centimetres, at a point in the measure of the head."""
        x, y, z = h[:, 0], np.abs(h[:, 1]), h[:, 2]
        t = self.CROWN+(self.CHEEK-self.CROWN)*step((y-3.2)/2.4)*step((2.-z)/4)
        t = np.maximum(t, 1.5*step((3.2-x)/3))
        t = np.maximum(t, (1.1+.4*step((y-2)/2))*step((-6.5-z)/1.5)*step((10.-x)/4.5))
        gap = np.linalg.norm(np.c_[x, y, z]-self.eye.mid, axis=1)
        t = smin(t, .10+.30*np.maximum(gap-.75, 0), .3)
        t = smin(t, .38+.13*np.maximum(z+4.8, 0)+.22*np.maximum(y-1.2, 0)+.5*np.maximum(11.5-x, 0), .3)
        lips = step((-4.5-z)/1.0)*step((x-10.9-.25*np.maximum(y-1.5, 0))/1.3)
        t = t+(self.MUZZLE-t)*lips
        chin = step((x-8.2)/2.4)*step((-8.35-z)/.35)
        t = t+(.24-t)*chin
        return t

    def leg_fur(self, z, kind):
        return np.interp(z, (0, 2.5, 5, 8, 12, 16), (.40, .5, .75, 1.0, 1.35, self.LEG) if kind == 'fore' else (.40, .5, .7, 1.0, 1.45, self.LEG))

    def body(self, p):
        """Without the features of the head. Points with y >= 0."""
        C = self.coat
        q = C.parts(p, 3.)
        less = lambda k, t: (q[k][0]+t, q[k][1])
        x, z = p[:, 0], p[:, 2]
        body = join(*less('trunk', np.interp(x, (-8, -2, 34, 44), (2.4, self.TRUNK, self.TRUNK, 1.7))+1.6*step((-3.5-x)/4.5)), *less('tail', self.TAIL+3.4*step((x+1.)/5.5)), 5*step((x+8.)/4)*(1-step((x-.5)/4)))
        for kind in ('hind', 'fore'):
            a, n = less(kind, self.leg_fur(z, kind))
            foot = less(kind+'foot', self.FOOT+.30*step((x-(41.0 if kind == 'fore' else 11.8))/1.2))
            foot = -smin(-foot[0]-.5*step(((34.2 if kind == 'fore' else 3.7)+1.6-x)/1.6), z-.20, .8), foot[1]                  # the wool of the sole
            if kind == 'hind':
                foot = np.maximum(foot[0], heel(p)+.35), foot[1]
            leg = join(np.maximum(a, 1.-z), n, *foot, 1.6)
            leg = join(*leg, *self.paws[kind](p), .35)
            body = join(*body, *leg, 3.4)
        return body

    def __call__(self, p, features=True):
        p = np.array(p, float)
        p[:, 1] = np.abs(p[:, 1])
        d, n = self.body(p)
        k = np.flatnonzero((p[:, 0] > 33) & (p[:, 2] > 11))
        if not len(k):
            return d
        h = own(p[k])
        skull_, jaw_ = self.coat.skull(p[k], 3.), self.coat.jaw(p[k], 3.)
        t = self.head_fur(h)
        head = join(skull_[0]+t, skull_[1], jaw_[0]+np.minimum(t, .24+.17*np.maximum(10-h[:, 0], 0)), jaw_[1], 1.2)
        e, m = join(d[k], n[k], *head, np.interp(p[k, 2], (15, 21), (4.5, 3.6)))
        if features:
            e = self.features(h, e/SIZE, m)*SIZE
        d[k] = e
        return d

    def features(self, h, d, n):
        # Ears.
        E = self.ear
        i = np.flatnonzero(np.linalg.norm(h-E.c, axis=1) < 5.5)
        if len(i):
            head = cut(d[i], n[i], *E.hollow(h[i]), .45)
            cup = cut(*E.cup(h[i]), *E.hollow(h[i], True), .30)
            low = E.p[0][2]+(E.p[-1][2]-E.p[0][2])*np.clip((h[i, 1]-E.p[0][1])/(E.p[-1][1]-E.p[0][1]), 0, 1)
            a, m = join(*head, *cup, .9+1.9*step((low+.6-h[i, 2])/1.2))                  # below, the ear grows out of the head in a wide sweep
            d[i], n[i] = join(a, m, *E.rim(h[i], 1.5), .22)
        # Eyes: a shallow socket, the lids over the ball, the gap between them.
        Y = self.eye
        i = np.flatnonzero(np.linalg.norm(h-Y.mid, axis=1) < 2.4)
        if len(i):
            q = h[i]-Y.c
            r = np.linalg.norm(q, axis=1)
            lid = r-(Y.BALL+Y.LID)
            wide = Y.edge(h[i])
            a = smin(d[i], lid+.6*np.maximum(wide-.30, 0), .42)
            wall = np.maximum(wide, Y.BALL-.10-r)
            d[i] = -smin(-a, wall, .12)
        # Nose, nostrils, the groove below it.
        i = np.flatnonzero((h[:, 0] > 12.3) & (h[:, 2] < -4.5))
        if len(i):
            q = h[i]
            a = smin(d[i], self.nose(q), .10)
            for (u, v) in zip(self.nostril, self.nostril[1:]):
                w = v[:3]-u[:3]
                t = np.clip((q-u[:3])@w/(w@w), 0, 1)
                r = np.linalg.norm(q-u[:3]-t[:, None]*w, axis=1)-1.50*(u[3]+(v[3]-u[3])*t)-.03
                a = -smin(-a, r, .05)
            z_ = np.linspace(-6.75, -7.95, 13)
            g = np.concatenate([np.c_[self.nose.front(z_)+.012, 0*z_, z_], H['groove']])
            r = np.min([np.linalg.norm(q-u-np.clip((q-u)@(v-u)/((v-u)@(v-u)), 0, 1)[:, None]*(v-u), axis=1) for u, v in zip(g, g[1:])], axis=0)
            d[i] = -smin(-a, r-.045, .09)
        # The mouth: a slit along the line between the lips that opens into the cavity.
        i = np.flatnonzero((h[:, 0] > 8.) & (h[:, 2] < -5.5))
        if len(i):
            q = h[i]
            up = M.above(q)
            x, y = q[:, 0], np.abs(q[:, 1])
            slit = np.maximum(np.abs(up)-.045, np.maximum(10.35-x, .7*(y-4.2)))
            hollow = np.maximum.reduce([np.abs(up-.15)-.42*np.clip((13.1-x)/.8, .1, 1), 8.6-x, x-12.9, y-(.25+1.35*np.sqrt(np.clip((13.0-x)/3., 0, 1)))])
            hollow = np.maximum(hollow, d[i]+.30)
            d[i] = -smin(-d[i], smin(slit, hollow, .1), .05)
        return d
