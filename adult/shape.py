"""The red panda as one distance function: the outer edge of its coat, made from the size table of the turnaround drawings.

Every part of the table becomes a closed mesh, every mesh a signed distance (negative inside), and the parts are joined with fillets.
Axes as in panda.py: +x nose, +y the animal's left, +z up, centimetres, ground at z = 0. The animal is symmetric, so points are folded to y >= 0.
"""
import ast
import hashlib
import sys
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator, RectBivariateSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates, spline_filter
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


def blend(a, na, b, nb, k):
    """Union whose fillet is about equally long, `k`*1.4 to each side, whatever the angle between the two surfaces: a shallow valley becomes a wide sweep and not a crease."""
    k = np.maximum(np.asarray(k)*np.linalg.norm(na-nb, axis=1)/np.sqrt(2), 1e-6)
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
    k = np.linspace(1, 0, 40, endpoint=False)[:, None]            # its root runs on into the trunk, deeper and thinner, so that no edge comes near the skin
    line = np.vstack([line[0]-9*k*unit(line[1]-line[0])-[0, 0, 5]*k**2, line])
    r = np.r_[r[0]*(1-k[:, 0]**2*.9), r]
    d = unit(np.gradient(line, axis=0))
    t = np.linspace(0, 2*np.pi, 72, endpoint=False)
    w = np.cross(d, [0, 1., 0])
    return line[:, None]+r[:, None, None]*(np.cos(t)[None, :, None]*np.array([0, 1., 0])+np.sin(t)[None, :, None]*w[:, None])


# The surface of the head passes the lines of the face within two millimetres instead of through each of them, or it would crease along them.
U.LOOSE = {**U.LOOSE, 'eye': 25, 'eyeball': 25, 'tear': 25, 'browbone': 12, 'cheek': 8, 'muzzle': 6, 'bridge': 1.5, 'lip': .6, 'crown': 1.5}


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
        for k, more in dict(tail=4*step(x/4), trunk=.6*step((-4.5-x)/3.5)).items():       # they sink into each other before they end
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
import muscles                                        # noqa: E402
import poses as P                                     # noqa: E402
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


def smax(a, b, k):
    return -smin(-a, -b, k)


class Smooth:
    """A distance function on a grid, evened out over `wide` centimetres. Sharp valleys come from joining parts and from going far inwards from the edge of the coat; skin has none."""
    def __init__(self, f, lo, step, d=None, hi=None, wide=0., part=200000, more=None, after=None, thin=None):
        self.lo, self.step, self.d = np.asarray(lo, float), float(step), d
        if d is not None:
            return
        n = np.ceil((np.asarray(hi)-self.lo)/step).astype(int)+1
        g = np.stack(np.meshgrid(*[self.lo[k]+step*np.arange(n[k]) for k in range(3)], indexing='ij'), -1).reshape(-1, 3)
        d = np.concatenate([f(g[k:k+part]) for k in range(0, len(g), part)]).reshape(n)
        even = lambda w: gaussian_filter(np.clip(d, -4, 4), w/step, mode='nearest', truncate=3.5)
        out = even(wide)
        if more is not None:                             # (width, share at a point): places that are evened out further
            out = out+(even(more[0])-out)*more[1](g).reshape(n)
        if after is not None:                            # forms that evening out must not take away again
            to = after(g, out.ravel()).reshape(n)
            for width in (.75, .6):                     # fascia and fat even them out in their turn; what that takes from a narrow knee is put back once
                out = out+gaussian_filter(np.minimum(smin(out, to, 1.6)-out, 0), width/step, mode='nearest')
            at = np.linalg.norm((g*[1, 0, 1]+np.abs(g)*[0, 1, 0]-[15.8, 5., 13.3])/[1, 1.6, 1], axis=1).reshape(n)
            at = np.clip((4.4-at)/2.8, 0, 1)
            out = out+(gaussian_filter(np.clip(out, -4, 4), 1.1/step, mode='nearest')-.12-out)*.75*at*at*(3-2*at)          # above the knee thigh and flank run into each other
        if thin is not None:                             # what is thinner than `wide` would be lost in it: it is added at the end
            out = smin(out, thin(g).reshape(n), .6)
        self.d = spline_filter(out, 3, mode='nearest')

    def __call__(self, p):
        return map_coordinates(self.d, ((p-self.lo)/self.step).T, order=3, mode='nearest', prefilter=False)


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
        drawn, k = root, np.linspace(0, 1, len(root))[:, None]
        root = drawn+k**1.5*(np.array([5.75, 4.75, -2.6])-drawn[-1])         # it is drawn on the surface of the fur; the ear grows from the skin, more than two centimetres below that at the side of the head
        self.p, self.root = p, root
        u = np.linspace(0, 1, 40)[:, None]
        some = lambda q: np.stack([np.interp(u[:, 0], np.linspace(0, 1, len(q)), q[:, i]) for i in range(3)], 1)
        s = np.linspace(0, 1.25, 12)[:, None, None]
        V = (some(p)+(some(root)-some(p))*s+1.5*np.clip(s*(1-s), 0, 1)*[0, 0, 1.]).reshape(-1, 3)
        hull, some = ConvexHull(V), []
        area = np.linalg.norm(np.cross(V[hull.simplices[:, 1]]-V[hull.simplices[:, 0]], V[hull.simplices[:, 2]]-V[hull.simplices[:, 0]]), axis=1)
        for n in hull.equations[np.argsort(-area), :3]:           # facets that nearly lie in one plane count once
            if not some or max(np.array(some)@n) < .93:
                some.append(n)
        self.planes = np.c_[some, -(V@np.array(some).T).max(0)]
        ring = np.vstack([p, p[-1]+(p[0]-p[-1])*np.linspace(.05, .95, 14)[:, None]])
        self.c = c = ring.mean(0)
        n = np.linalg.svd(ring-c)[2][2]
        self.front = n = n*np.sign(n[0])                # the way the ear opens
        self.rear = self.planes[self.planes[:, :3]@n < .6]          # without the opening
        self.out = unit(np.array([0, 1., 0])-n[1]*n)
        self.m = np.array([n, self.out, np.cross(n, self.out)])
        w = (drawn.mean(0)-c)@self.m.T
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
        # Its long arm does not end in the air: it runs on into the side of the head.
        k = np.linspace(0, 1, 12)[:, None]; on = unit(p[-1]-p[-6]); q = p[-1]*(1-k)**2+2*k*(1-k)*(p[-1]+.9*on)+k**2*np.array([6.7, 5.0, -2.7])
        self.arm = Solid(chain(q, np.interp(k[:, 0], (0, 1), (max(wide[-1], .16), .34))), .08)

    def cup(self, h):
        """Convex body between the line of the rim and the place where the back meets the head, with rounded edges."""
        d = h@self.planes[:, :3].T+self.planes[:, 3]
        k = .10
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
            go = unit((b-a)*[1, 1, 0])
            root = b-go*3.6*r+[0, 0, 1.25*r]             # a finger lies in the foot like a ridge: from the ball at its tip it rises over a low knuckle into the back of the foot
            bow = (b+root)/2+[0, 0, .34*r]
            line = np.array([b*(1-t)**2+2*t*(1-t)*bow+t*t*root for t in np.linspace(0, 1, 7)])
            wide = r*np.interp(np.linspace(0, 1, 7), (0, .25, .5, 1), (1., .96, .92, .80))
            for u, v, k, l in zip(line, line[1:], wide, wide[1:]):
                d = v-u
                t = np.clip((p-u)@d/(d@d), 0, 1)[:, None]
                q = p-u-t*d
                g = np.linalg.norm(q, axis=1)
                e = g-k*(1-t[:, 0])-l*t[:, 0]
                near = e < out
                out, n = np.where(near, e, out), np.where(near[:, None], q/(g+1e-9)[:, None], n)
        return out, n


GRIDS = '_body', '_ears', '_fore', '_hind', '_muzzle'


def drawn():
    """The tables of the drawing of the skin, read as they stand there: importing skin.py would need the fonts of the sheets."""
    out = {}
    for a in ast.parse((DRAWINGS/'skin.py').read_text(encoding='utf-8')).body:
        if isinstance(a, ast.Assign) and getattr(a.targets[0], 'id', '') in ('TRUNK', 'FORE', 'HIND', 'TAIL'):
            out[a.targets[0].id] = np.array(ast.literal_eval(a.value.args[0]), float)
    return out['TRUNK'][:, [0, 1, 3, 2]], out['FORE'], out['HIND'], out['TAIL']            # place, then the two opposite sides, then the flanks


D_TRUNK, D_FORE, D_HIND, D_TAIL = drawn()


def tail_fur(s):
    """Depth of the fur of the tail down to its bare skin, `s` cm along it: what lies below is the thin cord of bones, muscles and tendons. Behind the last bone there is hair only."""
    return PchipInterpolator(*D_TAIL.T)(np.clip(s, 0, D_TAIL[-1, 0]))+2.5*np.clip((s-A.TAILBONES+.2)/1.5, 0, 1)


ALONG_TAIL = A.axis()                                   # way along it, and its points in the standing animal
TAILEND = A.TAILBONES+.3                                # where its bare skin ends


def cord(p):
    """Distance to the bare skin of the tail alone."""
    s = np.linspace(0, TAILEND-.4, 240); line = np.stack([np.interp(s, ALONG_TAIL[0], ALONG_TAIL[1][:, k]) for k in range(3)], 1)
    thick = np.maximum(PchipInterpolator(*A.TAIL.T)(s)-PchipInterpolator(*D_TAIL.T)(s), .4); out = np.full(len(p), 9.); i = np.flatnonzero(p[:, 0] < 8)
    far, k = cKDTree(line).query(p[i]); way = np.gradient(line, axis=0); way /= np.linalg.norm(way, axis=1)[:, None]; t = np.einsum('ij,ij->i', p[i]-line[k], way[k]); inner = (k > 0) & (k < len(line)-1)
    out[i] = np.where(inner, np.sqrt(np.maximum(far**2-t**2, 0)), far)-np.interp(s[k]+t*inner, s, thick); return out


def share(t, a, b, c):
    """Mean of the three columns of `t`, weighted by how far the surface looks towards `a`, towards `b` and sideways."""
    w = np.c_[np.maximum(a, 0)**2, np.maximum(b, 0)**2, c**2]+1e-6
    return (t*w).sum(1)/w.sum(1)


# The root of the tail: how much deeper than by the tables the skin lies at each x, above, below and at the sides. With these the bare tail is thickest where it leaves the rump and grows
# evenly thinner behind; by the tables alone it had a neck there, with a hump behind it. The outer coat does not change.
ROOT = np.array([(-6, 0, 0, 0), (-4, .1, -.05, 0), (-2, .25, -.15, 0), (0, .1, -.8, -.1), (2, -.1, -1.1, -.2), (4, -.1, -1.15, -.1), (6, .05, -1.1, 0), (8, .15, -.6, 0), (10, .1, -.2, 0), (12, 0, 0, 0)], float)


# The bare head behind the ears, and the nape: how much deeper than the base of the fur the skin lies there, so that it covers skull and muscles of the neck with about 9 mm, cm. Place along x of the head, then from the crown (0 degrees)
# round to the throat (150) in steps of 30. The face and the front of the ears stay as they are.
NAPE = np.array([(-2., 0, 0, 0, 0, 0, 0), (-.5, .2, .3, .1, 0, 0, 0), (1, .7, 1., 1., .4, .1, 0), (2.5, 1.5, 1.8, 2., 1.3, .7, 0), (4, 2.2, 2.5, 2.7, 2.5, 1.5, .2), (5.5, 2., 2.3, 2.6, 2.1, 1.5, .4), (7, 1., 1.2, 1.4, .9, .5, .1), (8.5, .2, .3, .3, .1, 0, 0), (10, 0, 0, 0, 0, 0, 0)])


class Skin:
    """Distance to the surface of the body, in the animal's own measure. Without `lean` it is the base of the fur one sees: all fur is laid out on it, and all furred pictures, exports and pages show it.
    With `lean` it is the bare skin, as deep below the long fur of trunk, legs and tail as the drawing of the skin says; paws and face are the same in both; behind the ears and on the nape it lies on skull and muscles (NAPE)."""
    TRUNK, TAIL, LEG, FOOT, CROWN, CHEEK, MUZZLE = 2.0, 2.3, 1.9, .42, 1.0, 1.5, .17

    def __init__(self, lean=False):
        self.lean, self.coat = lean, Coat()
        self.eye, self.nose, self.ear = Eye(), Nose(), Ear()
        self.paws = dict(fore=Paw('fore'), hind=Paw('hind'))
        self.nostril = A.NOSTRIL
        b = P.standing()
        self.flesh = {k: muscles.lines(b, k, muscles.DEEP) for k in ('foreL', 'hindL')}
        text = b''.join(f.read_bytes() for f in (Path(__file__), HERE/'muscles.py', *(DRAWINGS/k for k in ('panda.py', 'surface.py', 'mouth.py', 'sheet.py', 'skin.py', 'lines.json'))))
        path = HERE/'out'/f'{"lean_" if lean else ""}field_{hashlib.sha1(text).hexdigest()[:8]}.npz'
        if path.exists():
            k = np.load(path)
            self.even, self.ears, self.fore, self.hind, self.muzzle = (Smooth(None, k['lo'+n], k['step'+n], k['d'+n]) for n in GRIDS)
        else:
            self.grids()
            path.parent.mkdir(exist_ok=True)
            for old in path.parent.glob(path.name[:-12]+'????????.npz'):
                old.unlink()
            np.savez(path, **{k+n: getattr(g, k) for n, g in zip(GRIDS, (self.even, self.ears, self.fore, self.hind, self.muzzle)) for k in ('lo', 'step', 'd')})

    def grids(self):
        self.fore, self.hind = self.foot('fore'), self.foot('hind')
        plain = lambda p: self.plain(np.abs(p*[0, 1, 0])+p*[1, 0, 1])[0]
        soft = Smooth(plain, back([5.6, -1.2, -10.6]), .08, hi=back([15.4, 4.6, -1.5]), wide=.17)          # behind the corners of the mouth jaw and cheek flow into each other; the lips in front keep their line
        def muzzle(p):
            w = step((np.hypot(own(p)[:, 0], .8*own(p)[:, 1])-10.7)/1.)
            return plain(p)*w+soft(p)*(1-w)
        self.muzzle = Smooth(muzzle, soft.lo, .08, hi=back([15.4, 4.6, -1.5]), wide=.05)
        self.even = Smooth(plain, (-38, -2.8, -1.2), .4, hi=(60, 11.6, 31), wide=.55,
                           more=(1.5, lambda p: step((9.-np.abs(p[:, 0]-8.))/5)*step((p[:, 1]-3.)/2)*step((p[:, 2]-6.5)/3)*step((22-p[:, 2])/4)), after=self.fleshed, thin=cord if self.lean else None)          # the thigh is one round form
        c = back(self.ear.c)
        self.ears = Smooth(lambda p: self.eared(own(p), self(p, False)/SIZE)*SIZE, c-[6.4 if self.lean else 4.4, 4.6, 6.8], .1, hi=c+[4.4, 4.0, 4.6], wide=.15)

    def head_fur(self, h):
        """Thickness of the coat on the head, centimetres, at a point in the measure of the head."""
        x, y, z = h[:, 0], np.abs(h[:, 1]), h[:, 2]
        t = self.CROWN+(self.CHEEK-self.CROWN)*step((y-3.2)/2.4)*step((2.-z)/4)
        t = t+(1.5-t)*step((5.5-x)/6)                   # thicker towards the neck and below the cheek, in one sweep
        t = t+np.maximum(1.1+.4*step((y-2)/2)-t, 0)*step((-5.5-z)/3)*step((10.-x)/4.5)
        gap = np.linalg.norm(np.c_[x, y, z]-self.eye.mid, axis=1)
        t = smin(t, .10+.30*np.maximum(gap-.75, 0), .3)
        t = smin(t, .38+.13*np.maximum(z+4.8, 0)+.22*np.maximum(y-1.2, 0)+.5*np.maximum(11.5-x, 0), .3)
        lips = step((-4.5-z)/1.0)*step((x-10.9-.25*np.maximum(y-1.5, 0))/1.3)
        t = t+(self.MUZZLE-t)*lips
        chin = step((x-8.2)/2.4)*step((-8.35-z)/.35)
        t = t+(.24-t)*chin
        return t

    def seen_fur(self, x):
        """Depth of the fur one sees on trunk and tail."""
        return self.TAIL+(self.TRUNK-self.TAIL)*step((x+3)/14)-.3*step((x-33)/12)-.5*np.exp(-((x+.5)/4)**2)

    def seen_leg(self, z, kind):
        return PchipInterpolator((0, 2.5, 5, 8, 12, 17, 22), (.40, .5, .75, 1.0, 1.4, self.LEG, self.LEG) if kind == 'fore' else (.40, .5, .7, 1.0, 1.42, self.LEG, self.LEG))(np.clip(z, 0, 22))

    def body_fur(self, x, n):
        """Depth of the fur there. Down to the bare skin of the trunk it is that of the drawing of the skin (docs/turnaround/skin.py): back, flank and belly each have
        their own, and the tail is a thin cord (see skin.py; the muscles of anatomy.py fill it)."""
        if not self.lean:
            return self.seen_fur(x)
        t = PchipInterpolator(D_TRUNK[:, 0], D_TRUNK[:, 1:])(np.clip(x, -1., 44.6))
        tail = tail_fur(np.interp(-x, -ALONG_TAIL[1][:, 0], ALONG_TAIL[0]))
        more = PchipInterpolator(ROOT[:, 0], ROOT[:, 1:])(np.clip(x, *ROOT[[0, -1], 0]))
        return tail+(share(t, n[:, 2], -n[:, 2], n[:, 1])-tail)*step((x+1.)/8)+share(more, n[:, 2], -n[:, 2], n[:, 1])

    def leg_fur(self, z, kind, n):
        """The same on a leg: in front, behind and on the sides."""
        if not self.lean:
            return self.seen_leg(z, kind)
        q = D_FORE if kind == 'fore' else D_HIND
        return share(PchipInterpolator(q[:, 0], q[:, 1:])(np.clip(z, 0, q[-1, 0])), n[:, 0], -n[:, 0], n[:, 1])

    def body(self, p):
        """Without the features of the head. Points with y >= 0."""
        C = self.coat
        q = C.parts(p, 3.)
        less = lambda k, t: (q[k][0]+t, q[k][1])
        x, z = p[:, 0], p[:, 2]
        body, n = blend(*less('trunk', .8*step((-1.-x)/7)), *less('tail', 5*step((x+1.)/6)), 4.)          # one coat over rump and tail, and one depth of hair below it
        body = body+self.body_fur(x, n), n
        for kind in ('hind', 'fore'):
            a, m = less(kind, self.leg_fur(z, kind, q[kind][1]))
            foot = less(kind+'foot', self.FOOT+.30*step((x-(41.0 if kind == 'fore' else 11.8))/1.2))
            foot = -smin(-foot[0]-.5*step(((34.2 if kind == 'fore' else 3.7)+1.6-x)/1.6), z-.20, .8), foot[1]                  # the wool of the sole
            if kind == 'hind':
                foot = np.maximum(foot[0], heel(p)+.35), foot[1]
            wide = 3.4+2.4*step((z-13)/4)*step((9-x)/5) if kind == 'hind' and self.lean else 3.4                 # below the tail the thigh runs up into the rump without a crease
            body = blend(*body, *join(np.maximum(a, 1.-z), m, *foot, 1.6), wide)
        return body

    def fleshed(self, p, d):
        """The skin lies over bones and muscles: where these come near the edge of the coat the hair is shorter, in front of knee and shin down to 2 mm, as radiographs show."""
        x, z = p[:, 0], p[:, 2]
        knee, ankle = P.HIND[1], P.HIND[2]
        front = (x-knee[0]-(z-knee[2])*np.where(z < knee[2], (knee[0]-ankle[0])/(knee[2]-ankle[2]), -.6))
        room = .6-.38*step((front+.2)/1.2)*step((z-4.5)/2)*step((15-z)/3)*(x < 22)
        to = np.full(len(d), 9.)
        for legs, k in (((x > 22), 'foreL'), ((x <= 22), 'hindL')):
            i = np.flatnonzero(legs & (z < 24) & (z > 1) & (p[:, 1] > -1) & (d < 2.8) & (d > -.8))
            if len(i):
                q = self.coat.parts(p[i]*[1, 0, 1]+np.abs(p[i])*[0, 1, 0], 3.)
                out = np.minimum.reduce([q[j][0] for j in ('trunk', 'tail', 'fore', 'hind', 'forefoot', 'hindfoot')])
                to[i] = np.maximum(muscles.gap(p[i], self.flesh[k], 1.)[0]-.5, out+room[i]-.15)
        return to

    def foot(self, kind):
        """The end of a leg on its grid: round heel, a sole that is flat only in the middle, and the toes as ridges on it."""
        lo, hi = ((32.4, .3, -.6), (43.8, 8.6, 5.2)) if kind == 'fore' else ((1.8, .3, -.6), (14.8, 8.6, 5.2))
        x0 = 34.2 if kind == 'fore' else 3.7            # the heel
        table = A.FOREFOOT if kind == 'fore' else A.HINDFOOT

        def f(p):
            d = self.body(p)[0]
            y = (p[:, 1]-table[1, 2])/2.0
            back_ = x0+(.42 if kind == 'fore' else .16)-.25*step((p[:, 2]-2)/3)+(1.05*y*y+.35*step((1.6-p[:, 2])/1.6))*(1-step((p[:, 2]-1.5)/3))-p[:, 0]                # seen from above the heel is a bow
            d = smax(d, back_, 1.4)
            long = (p[:, 0]-x0-2.9)/3.1
            return smax(d, .16+.34*np.minimum(.8*y*y+long*long*(long < 0), 1.4)-p[:, 2], .9)          # the sole is a cushion, not a plate
        sole = Smooth(f, lo, .13, hi=hi, wide=.30)
        paw = self.paws[kind]
        return Smooth(lambda p: smax(smin(sole(p), paw(p)[0], .42), .17-p[:, 2], .3), lo, .13, hi=hi, wide=.11)

    def plain(self, p):
        """Body and head without their features, and the way outwards. Points with y >= 0."""
        d, n = self.body(p)
        k = np.flatnonzero((p[:, 0] > 33) & (p[:, 2] > 11))
        if len(k):
            h = own(p[k])
            skull_, jaw_ = self.coat.skull(p[k], 3.), self.coat.jaw(p[k], 3.)
            t = self.head_fur(h)
            head = join(skull_[0]+t, skull_[1], jaw_[0]+np.minimum(t, .24+.17*np.maximum(10-h[:, 0], 0)), jaw_[1], 1.2)
            d[k], n[k] = blend(d[k], n[k], *head, np.interp(p[k, 2], (15, 21), (6.5 if self.lean else 4.5, 7.)))
            if self.lean:                               # crown behind the ears and nape: down to the muscles
                a = np.degrees(np.arctan2(np.abs(h[:, 1]), h[:, 2]+4)); d[k] += RectBivariateSpline(NAPE[:, 0], np.arange(0, 151, 30), NAPE[:, 1:], kx=3, ky=3).ev(np.clip(h[:, 0], -2, 10), np.clip(a, 0, 150)).clip(0)*(1-step((a-120)/30))
        return d, n

    def __call__(self, p, features=True):
        p = np.array(p, float)
        p[:, 1] = np.abs(p[:, 1])
        h = own(p)
        d = self.even(p)
        g = self.muzzle
        k = np.flatnonzero((h[:, 0] > 6.6) & (np.abs(p-g.lo-g.step*(np.array(g.d.shape)-1)/2) < g.step*(np.array(g.d.shape)-1)/2).all(1))          # the muzzle keeps its finer form
        w = step((h[k, 0]-6.6)/3)*step((h[k, 2]+10.6)/.5)*step((-1.5-h[k, 2])/1.5)*step((4.6-h[k, 1])/1.)
        d[k] = d[k]*(1-w)+g(p[k])*w
        for g in (self.fore, self.hind):
            hi = g.lo+g.step*(np.array(g.d.shape)-1)
            k = np.flatnonzero(((p > g.lo) & (p < hi)).all(1))
            if len(k):
                u = step((hi[2]-p[k, 2])/2.2)*step(np.minimum(p[k, :2]-g.lo[:2], hi[:2]-p[k, :2]).min(1)/.25)
                d[k] = d[k]*(1-u)+g(p[k])*u
        k = np.flatnonzero((p[:, 0] > 33) & (p[:, 2] > 11))
        if features and len(k):
            d[k] = self.features(h[k], d[k]/SIZE)*SIZE
        return d

    def eared(self, h, d):
        E = self.ear
        d = d.copy()
        i = np.flatnonzero(np.linalg.norm(h-E.c, axis=1) < 7.)
        if len(i):
            n = unit(np.stack([self.even(back(h[i]+e))-self.even(back(h[i]-e)) for e in .05*np.eye(3)], 1))
            head = cut(d[i], n, *E.hollow(h[i]), .45)
            cup = cut(*E.cup(h[i]), *E.hollow(h[i], True), .30)
            low = E.p[0][2]+(E.p[-1][2]-E.p[0][2])*np.clip((h[i, 1]-E.p[0][1])/(E.p[-1][1]-E.p[0][1]), 0, 1)
            a, m = join(*head, *cup, .9+1.9*step((low+.6-h[i, 2])/1.2)+self.lean*.9*step((E.c[0]-1.-h[i, 0])/2))                  # below, the ear grows out of the head in a wide sweep
            a, m = join(a, m, *E.arm(h[i], 1.5), 1.2)
            d[i] = join(a, m, *E.rim(h[i], 1.5), .22)[0]
        return d

    def features(self, h, d):
        p = back(h)
        lo = self.ears.lo; hi = lo+self.ears.step*(np.array(self.ears.d.shape)-1)
        i = np.flatnonzero(((p > lo) & (p < hi)).all(1))
        if len(i):
            w = step(np.minimum(p[i]-lo, hi-p[i]).min(1)/.6)
            d[i] = d[i]*(1-w)+self.ears(p[i])/SIZE*w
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
        return d
