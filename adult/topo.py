"""The skin as a net of quads that a modeller would draw: a cage of some three thousand faces whose edges run round mouth, eyes, ears, nostrils, legs and toes, refined step by
step and laid on the surface of shape.py at every step. Each step cuts every face in four, so the coarser nets are contained in the finer ones.

The animal is one tube of 32 columns from the lips to the root of the tail. Column 0 runs along the middle of the back, column 16 along the middle of the belly, row 0 is the edge
of the lips. Eyes, ears, nostrils and legs are holes in that tube, each with rings of its own. Only the left half is made; the right one is its mirror image.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import dijkstra
import shape as S
from shape import A, SIZE, back, own, step, unit

COLS = 16                                               # columns of half the tube
NECK, RUMP = 21, 42                                     # rows where the head and the trunk end
EYE = (8, 11, 1, 4)                                     # holes: first and last row, first and last column
EAR = (15, 19, 3, 6)
NOSTRIL = (4, 6, 1, 3)
CAP = (3, 3), (3, 4), (3, 1)                            # faces of the patch in the middle of each, along its first and its second side
KNOB = .5                                               # so far (cm) the rings of the ear go on into the round end of its long arm
ROUND = .2                                              # the sharp creases at the foot of the ear are rounded by about so much (cm)
FORE, HIND = (24, 28, 11, 14), (36, 40, 11, 14)


# ---------------------------------------------------------------- lines on the surface
def slope(f, p, a, b, e=.02):
    """Direction in which f grows, within the planes of the directions a and b."""
    n = len(p)
    d = f(np.concatenate([p+e*a, p-e*a, p+e*b, p-e*b]))
    g = np.c_[d[:n]-d[n:2*n], d[2*n:3*n]-d[3*n:]]
    return g/(np.linalg.norm(g, axis=1)[:, None]+1e-12)


def fan(f, start, a, b, length, ds=.03, side=1):
    """Walks over the surface in the planes of the directions a (outwards) and b (axis), from points near it. Returns (points along the way, lines, xyz), one every ds."""
    p = np.array(start, float)
    old, out = None, []
    for k in range(int(length/ds)+1):
        for _ in range(1 if k else 12):
            g = slope(f, p, a, b)
            p = p-np.clip(f(p), -.08, .08)[:, None]*(g[:, :1]*a+g[:, 1:]*b)
        out.append(p)
        t = np.c_[g[:, 1], -g[:, 0]]*side
        if old is not None:                             # round a sharp edge it goes on, not back
            t = np.where(((t*old).sum(1) < -.5)[:, None], -t, t)
            t = unit(t+.5*old)
        old = t
        p = p+ds*(t[:, :1]*a+t[:, 1:]*b)
    return np.array(out)


def cast(f, c, d, far=16., n=80):
    """Where rays from inside leave the body for the first time."""
    t = np.linspace(0, far, n)
    p = c[:, None]+d[:, None]*t[None, :, None]
    s = f(p.reshape(-1, 3)).reshape(len(d), n) > 0
    s[:, 0] = False
    i = np.maximum(np.argmax(s, 1), 1)
    lo, hi = t[i-1], t[i]
    for _ in range(14):
        m = (lo+hi)/2; o = f(c+d*m[:, None]) > 0
        lo, hi = np.where(o, lo, m), np.where(o, m, hi)
    return c+d*hi[:, None]


def even(p, share):
    """Points along the line p at the given shares of its length."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.stack([np.interp(np.asarray(share)*s[-1], s, p[:, k]) for k in range(p.shape[1])], 1)


def round_(x, s):
    return gaussian_filter1d(np.asarray(x, float), s, axis=-1, mode='wrap')


class Rings:
    """Lines that run from the middle of a feature outwards over the skin, and marks along them. A place is a column (0 to n, closed) and a row (0 the outer edge)."""
    def __init__(self, way, turn, marks):
        """way: steps, lines, xyz. turn: the line on which each column lies, rising, over one round. marks: rows, lines: how far along each line every row lies, in steps."""
        self.way, self.n, self.m = way, len(turn), way.shape[1]
        t = np.asarray(turn, float)
        self.wave = CubicSpline(np.arange(self.n+1), np.r_[t, t[0]+self.m]-np.arange(self.n+1)*self.m/self.n, bc_type='periodic')
        self.marks = PchipInterpolator(np.arange(len(marks)), np.asarray(marks, float), axis=0)

    def __call__(self, col, row):
        a = (self.wave(np.mod(col, self.n))+np.mod(col, self.n)*self.m/self.n) % self.m
        i = np.floor(a).astype(int) % self.m; f = (a-np.floor(a))[:, None]
        k = self.marks(row); n = np.arange(len(a))
        get = lambda i: np.stack([map_coordinates(self.way[..., x], [k[n, i], i.astype(float)], order=1, mode='nearest') for x in range(3)], 1)
        return get(i)*(1-f)+get((i+1) % self.m)*f


def eye_rings(f, lines=96):
    """In the measure of the head. Rows: 0 on the face, 5 the edge of the lids, 7 the foot of the wall behind it, 8 on the floor under the ball."""
    Y = S.Eye()
    t = np.linspace(0, 2*np.pi, lines, endpoint=False)
    a = np.cos(t)[:, None]*Y.out+np.sin(t)[:, None]*Y.up
    p = fan(f, Y.c+Y.look*(Y.BALL-.10)+.04*a, a, np.repeat(Y.look[None], lines, 0), 2.6, .012)
    edge = np.stack([Y.edge(x) for x in p])
    foot, lid = np.argmax(edge > -.10, 0), np.argmax(edge > .03, 0)
    out = [np.argmax(edge > w, 0) for w in (1.15, .78, .45, .24, .10)]
    marks = np.array([round_(m, 2) for m in (*out, lid, (lid+foot)/2, foot, foot*.62)])
    return Rings(p, (225+30*np.arange(12))/360*lines, marks)


def gradient(f, p, e=.01):
    n = len(p)
    d = f(np.concatenate([p+e*np.eye(3)[k]*s for k in range(3) for s in (1, -1)])).reshape(3, 2, n)
    return unit((d[:, 0]-d[:, 1]).T)


def lay(f, p, times=6, reach=.12):
    """Moves points the shortest way onto the surface."""
    for _ in range(times):
        p = p-np.clip(f(p), -reach, reach)[:, None]*gradient(f, p)
    return p


def ear_rings(f, plain, ten=10):
    """In the measure of the head. Rows: 0 on the head, 2 where the ear meets it, 4 behind the rim, 6 on top of it, 8 inside, 11 round the bottom of the hollow. Columns 0 to 3 cross the
    threshold between the two feet of the ear, the others run round its rim."""
    E = S.Ear()
    ends = E.p[0], E.p[-1]
    line = np.vstack([E.p, E.p[-1]+KNOB*unit(E.p[-1]-E.p[-6])])         # on into the round end of the long arm
    sharp = lambda band: np.vstack([band[-1]+(band[0]-band[-1])*(np.arange(3*ten)/3/ten)[:, None], even(band, np.arange(11*ten)/11/ten)])
    soft = lambda x: gaussian_filter1d(x, .3*ten, axis=0, mode='wrap')
    rim = soft(sharp(line[::-1]))
    foot = soft(sharp(np.vstack([ends[1:], E.root[::-1], ends[:1]])))
    lines, on = len(rim), np.arange(len(rim)) >= 3*ten
    # From the bottom of the hollow to the rim, in planes through an axis that leans with it.
    way = unit(E.front-E.lean@E.m[1:])
    q = (rim-E.c)@E.m.T; w = way@E.m.T
    q = q-q[:, :1]/w[0]*w
    a = unit(q[:, 1:]@E.m[1:])
    b = unit(way-(a@way)[:, None]*a)
    s = np.linspace(0, 4, 200)
    down = E.c-s[:, None]*way
    k = np.argmax(f(down) < 0)
    p = fan(f, down[k]+.04*a, a, b, 6.5)
    top = rim+.22*E.front*on[:, None]
    cut = round_(np.linalg.norm(p-top, axis=2).argmin(0), .3*ten)
    N, M = 60, 24
    get = lambda at: np.stack([map_coordinates(p[..., x], [at, np.arange(lines)], order=1) for x in range(3)], 1)
    turn = .30+.75*soft(on[:, None]*1.)[:, 0]           # so far on it runs round the rim to the back
    inner = np.array([get(cut*k/N) for k in range(N+1)]+[get(cut+turn/.03*k/M) for k in range(1, M+1)])
    # Its foot on the head as it would be without ears, and a skirt round that.
    t = soft(on[:, None]*1.)                             # over the threshold every line goes on the way it comes out of the hollow
    foot = foot*t+(inner[-1]+.35*unit(inner[-1]-inner[-8]))*(1-t)
    foot = lay(plain, foot, 12, .4)
    def outwards(x):
        n = gradient(plain, x, .05)
        go = np.cross(np.roll(x, -1, 0)-np.roll(x, 1, 0), n)
        return unit(soft(unit(go)*np.sign((go*(x-x.mean(0))).sum())))
    foot = lay(plain, foot+outwards(foot)*.10, 12)
    rest = [foot]
    for _ in range(24):
        rest.append(soft(lay(plain, rest[-1]+outwards(rest[-1])*.05, 3)))
    rest = np.array(rest); rest = lay(f, rest.reshape(-1, 3), 10).reshape(rest.shape)
    # Down the back of the ear, or over the threshold.
    over = []
    for k in range(1, N+1):
        t = k/N
        x = inner[-1]*(1-t)+rest[0]*t
        out = E.cup(x)[1]*on[:, None]+gradient(plain, x, .05)*~on[:, None]
        over.append(x+.30*4*t*(1-t)*out)
    over = np.array(over); over = lay(f, over.reshape(-1, 3)).reshape(over.shape)
    table = np.concatenate([inner, over, rest[1:]])
    E_ = N+M; n = np.arange(len(table))
    free = np.interp(n, (0, E_, E_+.3*N, E_+N+12, E_+N+23), (0, 0, 1, 1, 0))[:, None]
    free = np.maximum(free, np.interp(n, (0, .25*N, .8*N, E_+N+12, E_+N+23), (0, 0, 1, 1, 0))[:, None]*~on)
    for _ in range(30):                                 # smooth, but for the rim
        x = np.pad(table, ((1, 1), (0, 0), (0, 0)), mode='edge')
        x = (x[2:]+x[:-2]+np.roll(table, 1, 1)+np.roll(table, -1, 1))/4
        table = table+(x-table)*free[..., None]
        k = (free > 0)
        table[k] = lay(f, table[k], 1)
    marks = [E_+N+24, E_+N+10, E_+N, E_+.45*N, E_, N+.62*M, N+.27*M, N-2, N-9, .62*N, .42*N, .22*N]
    return Rings(table, np.arange(14)*ten, np.repeat(np.array(marks)[:, None], lines, 1))


def nostril_rings(f, lines=96):
    """In the measure of the head. The nostril is a bent groove, the way of a ball over the pad; its rings are stadiums round that way. Rows: 0 on the pad, 2 the edge, 3 low on the wall."""
    N = np.asarray(A.NOSTRIL, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(N[:, :3], axis=0), axis=1))]
    u = np.linspace(0, s[-1], 60)
    line = np.stack([gaussian_filter1d(np.interp(u, s, N[:, k]), 2, mode='nearest') for k in range(3)], 1)
    wide = 1.5*np.interp(u, s, N[:, 3])+.03
    nose = S.Nose()
    n = unit(gaussian_filter1d(gradient(nose, line, .06), 8, axis=0, mode='nearest'))           # out of the pad
    d = unit(gaussian_filter1d(np.gradient(line, axis=0), 4, axis=0, mode='nearest')); d = unit(d-(d*n).sum(1)[:, None]*n)
    side = np.cross(n, d)
    side = side*np.sign(-side[30, 2])                   # to the lower side
    m = lines*3//8; k = lines//2-m
    at = np.r_[np.linspace(0, 59, m, endpoint=False), np.full(k, 59.), np.linspace(59, 0, m, endpoint=False), np.zeros(k)]
    turn = np.r_[np.zeros(m), np.linspace(0, np.pi, k, endpoint=False), np.full(m, np.pi), np.linspace(np.pi, 2*np.pi, k, endpoint=False)]
    get = lambda x: np.stack([np.interp(at, np.arange(60), x[:, j]) for j in range(3)], 1)
    c, n_, d_, s_, w = get(line), unit(get(n)), unit(get(d)), unit(get(side)), np.interp(at, np.arange(60), wide)[:, None]
    a = np.cos(turn)[:, None]*s_+np.sin(turn)[:, None]*d_
    rows = [c-w*n_*np.cos(t)+w*a*np.sin(t) for t in np.linspace(.12, .5, 20)*np.pi]             # up the wall of the groove
    for x in np.linspace(.02, .30, 24):
        rows.append(c+(w+x)*a)
    p = np.array(rows)
    for _ in range(12):                                 # upright onto the pad, or onto the floor of the groove
        p = p-(np.clip(f(p.reshape(-1, 3)), -.05, .05).reshape(p.shape[:2])*np.r_[np.full(20, .5), np.ones(24)][:, None])[..., None]*n_
    p = gaussian_filter1d(p, 1.5, axis=1, mode='wrap')
    return Rings(p, np.arange(8)*lines/8, np.repeat(np.array([41, 28, 19.5, 7.])[:, None], lines, 1))


# ---------------------------------------------------------------- the cage
def around(hole):
    """The border of a hole in the tube, as (row, column), from its first corner along the first row."""
    a, b, c, d = hole
    return [(a, j) for j in range(c, d)]+[(i, d) for i in range(a, b)]+[(b, j) for j in range(d, c, -1)]+[(i, c) for i in range(b, a, -1)]


class Cage:
    def __init__(self):
        self.v, self.q = [], []

    def add(self, p):
        self.v.append(np.asarray(p, float)); return len(self.v)-1

    def tube(self, ring, rows):
        """Adds rows of points to a closed ring of points and the faces between them. Returns the last ring."""
        n = len(ring)
        for row in rows:
            new = [self.add(p) for p in row]
            self.q += [(ring[k], ring[(k+1) % n], new[(k+1) % n], new[k]) for k in range(n)]
            ring = new
        return ring

    def cap(self, ring, a, b):
        """Closes a ring of 2(a+b) points with a by b faces. The first a edges of the ring are one side."""
        g = np.full((b+1, a+1), -1)
        for k, (i, j) in enumerate(around((0, b, 0, a))):
            g[i, j] = ring[k]
        P = lambda i, j: self.v[g[i, j]]
        for i in range(1, b):
            for j in range(1, a):
                s, t = i/b, j/a
                g[i, j] = self.add((1-s)*P(0, j)+s*P(b, j)+(1-t)*P(i, 0)+t*P(i, a)-((1-s)*(1-t)*P(0, 0)+(1-s)*t*P(0, a)+s*(1-t)*P(b, 0)+s*t*P(b, a)))
        self.q += [(g[i, j], g[i, j+1], g[i+1, j+1], g[i+1, j]) for i in range(b) for j in range(a)]
        return g


def patch(R, a, b, s, t):
    """The skin inside the last ring of a feature, stretched between its four sides: a columns along the first, b along the second."""
    last = R.marks.x[-1]; on = lambda c: back(R(c % R.n, np.full(len(c), last)))
    s, t = np.asarray(s, float), np.asarray(t, float); u, w = (s/a)[:, None], (t/b)[:, None]; o = 0*s
    A_, B_, C_, D_ = on(o), on(o+a), on(o+a+b), on(o+2*a+b)
    return (1-w)*on(s)+w*on(2*a+b-s)+(1-u)*on(2*a+2*b-t)+u*on(a+t)-((1-u)*(1-w)*A_+u*(1-w)*B_+u*w*C_+(1-u)*w*D_)


def bare(skin):
    """The animal without legs and without the features of the head, for the first draft of the tube."""
    C = skin.coat

    def f(p):
        p = p*[1, 1, 1]; p[:, 1] = np.abs(p[:, 1])
        x = p[:, 0]
        t = C.trunk(p, 3.)
        d, n = t[0]+np.interp(x, (-8, -2, 34, 44), (2.4, skin.TRUNK, skin.TRUNK, 1.7)), t[1]
        k = np.flatnonzero((x > 33) & (p[:, 2] > 11))
        if len(k):
            h = own(p[k]); s, j = C.skull(p[k], 3.), C.jaw(p[k], 3.); u = skin.head_fur(h)
            head = S.join(s[0]+u, s[1], j[0]+np.minimum(u, .24+.17*np.maximum(10-h[:, 0], 0)), j[1], 1.2)
            d[k] = S.join(d[k], n[k], *head, np.interp(p[k, 2], (15, 21), (4.5, 3.6)))[0]
        return d
    return f


def profile(f, start, up, length):
    """The middle line of the body from a point of it, over the back or along the belly."""
    p = fan(f, start[None], np.array([[1., 0, 0]]), np.array([[0, 0, 1.]]), length, .05, 1 if up else -1)[:, 0]
    if (p[20, 2] > p[0, 2]) != up:
        p = fan(f, start[None], np.array([[1., 0, 0]]), np.array([[0, 0, 1.]]), length, .05, -1 if up else 1)[:, 0]
    return p


def at(line, x=None, z=None, after=0):
    """How far along a middle line it first passes x (going back) or z, in steps."""
    k = line[after:, 0] < x if x is not None else (line[after:, 2] > z if line[-1, 2] > line[0, 2] else line[after:, 2] < z)
    return after+int(np.argmax(k))


def hoop(f, top, low):
    """Half a slice through the body, in the plane across it through two points of its middle line, from top to low."""
    c, up = (top+low)/2, unit(top-low)
    a = np.linspace(0, np.pi, 90)
    d = np.cos(a)[:, None]*up+np.sin(a)[:, None]*np.array([0, 1., 0])
    p = cast(f, np.repeat(c[None], len(a), 0), d)
    p[[0, -1], 1] = 0
    return p


def ring(f, front, rear, y, n=14):
    """A slice through a leg or foot, in the plane across it through its points in front (above) and behind (below); the middle of the front lies between columns 2 and 3."""
    c, u = (front+rear)/2, unit(front-rear); c = c*[1, 0, 1]+[0, y, 0]
    a = np.linspace(0, 2*np.pi, 120, endpoint=False)
    p = cast(f, np.repeat(c[None], len(a), 0), np.cos(a)[:, None]*u+np.sin(a)[:, None]*np.array([0, 1., 0]), 9.)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.roll(p, -1, 0)-p, axis=1))]
    w = (np.arange(n)-2.5)/n % 1*s[-1]
    q = np.vstack([p, p[:1]])
    return np.stack([np.interp(w, s, q[:, k]) for k in range(3)], 1)


LEG = dict(                                             # height of the wrist or ankle, then points in front and behind of the rings from there to the toes
    fore=(4.5, ((38.6, 4.1), (34.4, 2.0)), ((39.2, 3.6), (35.0, .3)), ((39.7, 3.1), (37.3, .2))),
    hind=(4.6, ((8.9, 4.2), (4.0, 2.2)), ((9.7, 3.7), (4.6, .3)), ((10.5, 3.1), (7.4, .2))))
HIGH, UP = 10.3, 4.6                                    # height of the elbow and the knee, and the way over the skin from there to the border of the trunk
LIP = 0, .14, .36                                  # distance of the first rows from the edge of the lips
FOLD = .28, .5, .78, 1.1, 1.45, 1.85, 2.3                   # how far (cm) behind the corner of the mouth the next rows cross the line of the lips
TAIL = 22                                               # rows of the tail


def head_tube(skin, plain):
    """Rows and columns of the tube as points, not yet with the features in it."""
    from lips import Lips
    L = Lips(skin)
    mid = len(L.all)//2
    front = back(L.line[mid])*[1, 0, 1]
    top, low = profile(plain, front, True, 80), profile(plain, front, False, 70)
    X = lambda x: back(np.array([x, 0, 0]))[0]
    tip = int(top[:, 0].argmax())
    T_ = lambda x: at(top, x, after=tip)
    B_ = lambda x: at(low, x)
    rows = [0, 2, 4, 7, 8, 11, 15, 19, NECK, 24, 28, 36, 40, RUMP]
    a = [0, max(int(.12*tip), 1), int(.55*tip), *(T_(X(x)) for x in (14.35, 13.45, 11.9, 10.3, 4.6, .6)), *(T_(x) for x in (39.5, 32.5, 13.5, 4.8, .8))]
    b = [0, *(B_(X(x)) for x in (13.3, 12.6, 11.6, 11.1, 9.6, 8.7, 6.6, 5.3)), *(B_(x) for x in (40.3, 32.0, 14.0, 4.6, 1.2))]
    n = np.arange(RUMP+1)
    get = lambda line, s: np.stack([np.interp(s, np.arange(len(line)), line[:, k]) for k in range(3)], 1)
    T, B = get(top, PchipInterpolator(rows, a)(n)), get(low, PchipInterpolator(rows, b)(n))
    k = L.all[mid:] <= L.a[-1]
    half = even(L.line[mid:][k], np.linspace(0, 1, COLS//2+1))
    lip = back(np.vstack([half, half[-2::-1]]))
    lip[[0, -1], 1] = 0
    G = np.zeros((RUMP+1, COLS+1, 3)); G[0] = lip
    for i in range(7, RUMP+1):
        G[i] = even(hoop(plain, T[i], B[i]), np.linspace(0, 1, COLS+1))
    j = np.arange(COLS+1)
    for i in range(1, 19):                              # the rows bend back round the corner of the mouth
        s = i/19
        w = np.exp(-((j-COLS/2)/3.)**2)[:, None]
        x = G[i] if i >= 7 else lip*(1-i/7)+G[7]*i/7
        G[i] = x*(1-w)+(lip*(1-s)+G[19]*s)*w
        if i < 7:
            G[i, 0], G[i, -1] = T[i], B[i]
    c = back(np.array([8.5, 0, -4.5]))
    x = G[1:19].reshape(-1, 3)
    x = cast(plain, np.repeat(c[None], len(x), 0), unit(x-c)); x[:, 1] = np.maximum(x[:, 1], 0)
    G[1:19] = x.reshape(18, COLS+1, 3)
    # The rows next to the lips lie on the grid of lips.py.
    size = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.line[mid:][k], axis=0), axis=1))]
    ang = np.interp(np.linspace(0, 1, COLS//2+1), size/size[-1], L.all[mid:][k])
    beside = {}
    from lips import ROWS, WIDE, taper
    for row, d in enumerate(LIP[1:], 1):
        for name, cols in (('high', range(0, COLS//2)), ('low', range(COLS, COLS//2, -1))):
            for u, col in enumerate(cols):
                at_ = [d/WIDE[name]*(ROWS-1)], [mid+np.interp(ang[u], L.all[mid:], np.arange(len(L.all)-mid))]
                p = np.array([map_coordinates(L.rest[name][..., x], at_, order=1)[0] for x in range(3)])
                if name == 'low':                       # that grid has the narrow chin of the dressed animal
                    q = p[None]*1.
                    for _ in range(4):
                        q[0, 1] = p[1]*q[0, 1]/max(taper(q, S.M.above(q))[0, 1], 1e-9) if p[1] > 1e-6 else 0
                    p = q[0]
                beside[row, col] = back(p)
        far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(L.line[mid:][~k], axis=0), axis=1))]
        beside[row, COLS//2] = back(np.array([np.interp(d, far, L.line[mid:][~k][:, x]) for x in range(3)]))
    for row, d in enumerate(FOLD, 2):                   # behind the corner the skin bends along the line of the lips when the mouth opens: the column of the corner runs along that bend
        line = L.line[mid:][~k]; on = max(d-far[-1], 0)*unit(line[-1]-line[-4])
        beside[row, COLS//2] = lay(skin, back(np.array([np.interp(d, far, line[:, x]) for x in range(3)])+on)[None], 12)[0]
    return G, beside


def draft(skin):
    """The cage of the left half: points, faces, which points are held, and for the points of a feature its number, column and row there, and once more for the
    points of the patch in its middle."""
    head, plain = (lambda h: skin(back(h))/SIZE), bare(skin)
    G, beside = head_tube(skin, plain)
    feature = [eye_rings(head), ear_rings(head, lambda h: plain(back(h))/SIZE), nostril_rings(head)]
    C = Cage()
    hold, tag, inside = {}, {}, {}
    holes = [EYE, EAR, NOSTRIL, FORE, HIND]
    I = np.full(G.shape[:2], -1)
    for i in range(RUMP+1):
        for j in range(COLS+1):
            if not any(a < i < b and c < j < d for a, b, c, d in holes):
                I[i, j] = C.add(G[i, j])
    for i in range(RUMP):
        for j in range(COLS):
            if not any(a <= i < b and c <= j < d for a, b, c, d in holes):
                C.q.append((I[i, j], I[i, j+1], I[i+1, j+1], I[i+1, j]))
    for j in range(COLS+1):
        hold[I[0, j]] = G[0, j]; tag[I[0, j]] = 1, j, 0
    for (i, j), p in beside.items():
        hold[I[i, j]] = p
        if i == 1:
            tag[I[i, j]] = 1, j, 1
    for n, (hole, R) in enumerate(zip(holes, feature)):
        ring = [I[i, j] for i, j in around(hole)]
        cols, rows = np.arange(R.n, dtype=float), len(R.marks.x)
        P = [back(R(cols, np.full(R.n, float(r)))) for r in range(rows)]
        for k, p in zip(ring, P[0]):
            C.v[k] = hold[k] = p
        first = len(C.v)
        last = C.tube(ring, P[1:])
        for r in range(rows):
            for k in range(R.n):
                tag[ring[k] if not r else first+(r-1)*R.n+k] = n+2, k, r
        begin = len(C.v)
        g = C.cap(last, *CAP[n])
        for (y, x), k in np.ndenumerate(g):
            inside[k] = n+2, x, y
        for k in range(first, len(C.v)):
            hold[k] = C.v[k]
    first = len(C.q)
    legs(C, I, hold, skin)
    C.q[first:] = [f[::-1] for f in C.q[first:]]          # their rings run the other way round
    first = len(C.v); tail(C, I, G, skin)
    if skin.lean:                                       # a thin cord: points that slide to the middle of their neighbours would draw its tip in
        hold.update({k: C.v[k] for k in range(first, len(C.v)) if C.v[k][0] < -4})
    v, q = np.array(C.v), np.array(C.q)
    held = np.zeros(len(v), bool)
    for k, p in hold.items():
        v[k] = p; held[k] = True
    t = np.zeros((len(v), 6))
    for k, x in tag.items():
        t[k, :3] = x
    for k, x in inside.items():
        t[k, 3:] = x
    return v, q, held, t, feature


def legs(C, I, hold, skin):
    for kind, hole in (('fore', FORE), ('hind', HIND)):
        z, *more = LEG[kind]
        table = A.dense(getattr(A, kind.upper()))
        table = table[np.argsort(table[:, 0])]
        def level(z):
            x, y = (np.interp(z, table[:, 0], table[:, k]) for k in (1, 3))
            return np.array([x, y, z]), ring(skin, np.array([x+1, 0, z]), np.array([x-1, 0, z]), y)
        c, first = level(HIGH)
        way = fan(skin, first, unit((first-c)*[1, 1, 0]), np.repeat([[0, 0, 1.]], 14, 0), UP+.5, .05)
        if way[20, :, 2].mean() < HIGH:
            way = fan(skin, first, unit((first-c)*[1, 1, 0]), np.repeat([[0, 0, 1.]], 14, 0), UP+.5, .05, -1)
        s = np.full(14, UP/.05)
        for k in range(14):                             # inside it ends before the middle of the belly
            near = way[:, k, 1] < 1.5
            if near.any():
                s[k] = min(s[k], np.argmax(near))
        s = np.minimum(s, round_(s, 1.))
        rows = [np.array([[np.interp(s[k]*u, np.arange(len(way)), way[:, k, x]) for x in range(3)] for k in range(14)]) for u in (1, .5, 0)]
        rows += [level(HIGH+(z-HIGH)*u)[1] for u in (.36, .7, 1)]
        edge = [None]*14
        for k, (i, j) in enumerate(around(hole)):
            c = (4-k) % 14
            edge[c] = I[i, j]; C.v[I[i, j]] = hold[I[i, j]] = rows[0][c]
        order = C.tube(edge, rows[1:]+[ring(skin, np.array([a[0], 0, a[1]]), np.array([b[0], 0, b[1]]), 4.4) for a, b in more])
        first = len(C.v)
        toes(C, order, S.Paw(kind))
        hold.update({k: lay(skin, np.array(C.v[k])[None], 12)[0] for k in range(first, len(C.v))})


def toes(C, end, paw):
    base = []
    for a, b, r, (_, go, _) in zip(paw.a, paw.b, paw.r, paw.claws):
        go = unit(go*[1, 1, 0]); side = np.array([-go[1], go[0], 0])
        up = np.array([0, 0, 1.])
        shape_ = lambda c, w: [c+w*r*(x*side+z*up) for x, z in ((-.6, .8), (.6, .8), (1.05, 0), (.6, -.8), (-.6, -.8), (-1.05, 0))]
        mid = a+.35*(b-a); mid = mid*[1, 1, 0]+[0, 0, (mid[2]+b[2])/2]
        base.append((shape_(mid, 1.05), [shape_(b-.1*go*r, 1.), shape_(b+.60*r*go, .68)]))
    new = lambda i, x, j, y: (base[i][0][x]+base[j][0][y])/2
    top = [base[0][0][0], *(new(k, 1, k+1, 0) for k in range(4)), base[4][0][1]]
    low = [base[0][0][4], *(new(k, 3, k+1, 4) for k in range(4)), base[4][0][3]]
    mids = [base[0][0][5], *(new(k, 2, k+1, 5)-.12*unit(paw.claws[k][1]*[1, 1, 0]) for k in range(4)), base[4][0][2]]
    ring_ = C.tube(end, [np.array([*top, mids[5], *low[::-1], mids[0]])])
    between = [C.add(m) for m in mids[1:5]]
    side = [ring_[13], *between, ring_[6]]
    for k in range(5):
        order = [ring_[k], ring_[k+1], side[k+1], ring_[11-k], ring_[12-k], side[k]]
        C.cap(C.tube(order, base[k][1]), 1, 2)


def tail(C, I, G, skin):
    s, line = A.axis()
    size = np.interp(s, *A.TAIL.T)
    end = S.TAILEND if skin.lean else s[-1]+size[-1]-skin.TAIL
    at_ = np.linspace(3.5, end-(.9 if skin.lean else 1.4), TAIL+1)
    way = unit(np.gradient(line, axis=0))
    rows = []
    a = np.linspace(0, np.pi, 9)
    for x in at_:
        c = np.array([np.interp(x, s, line[:, k]) for k in range(3)])+max(x-s[-1], 0)*way[-1]
        d = unit(np.array([np.interp(x, s, way[:, k]) for k in range(3)]))
        up = np.cross(d, [0, 1., 0]); up = up*np.sign(up[2])
        p = cast(skin, np.repeat(c[None], 9, 0), np.cos(a)[:, None]*up+np.sin(a)[:, None]*np.array([0, 1., 0]), 14.)
        p[[0, -1], 1] = 0; rows.append(p)
    # The end of the trunk: 16 columns go over into 8, by one square ring of faces inside another.
    rim = list(I[RUMP]); before = G[RUMP]
    for n, (wide, tall) in enumerate(((3, 6), (2, 4))):
        m = 2*wide+tall
        t = np.linspace(0, 8, m+1)
        now = np.stack([np.interp(t, np.arange(9), rows[0][:, k]) for k in range(3)], 1)
        old = np.stack([np.interp(np.linspace(0, COLS, m+1), np.arange(COLS+1), before[:, k]) for k in range(3)], 1)
        new = [C.add(p) for p in (old+now)/2] if not n else [C.add(p) for p in now]
        w, h = wide+1, tall+2                           # the outer ring runs w faces along the back, h down the side, w along the belly
        place = [(0, j) for j in range(w)]+[(i, w) for i in range(h)]+[(h, j) for j in range(w, -1, -1)]
        out = dict(zip(place, rim))
        place = [(1, j) for j in range(wide)]+[(i+1, wide) for i in range(tall)]+[(tall+1, j) for j in range(wide, -1, -1)]
        out.update(zip(place, new))
        for i in range(h):
            for j in range(w):
                f = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
                if all(x in out for x in f) and not (1 <= i <= tall and j < wide):
                    C.q.append(tuple(out[x] for x in f))
        rim = new
    for row in rows[1:]:
        new = [C.add(p) for p in row]
        C.q += [(rim[k], rim[k+1], new[k+1], new[k]) for k in range(8)]
        rim = new
    g = {**dict(zip([(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (3, 2), (4, 2), (4, 1), (4, 0)], rim))}
    tip = np.array([np.interp(end, s, line[:, k]) for k in range(3)]) if skin.lean else np.array([line[-1, k] for k in range(3)])+(end-s[-1])*way[-1]
    P = lambda k: C.v[g[k]]
    for i in (1, 2, 3):
        edge = P((i, 2)); mid = P((0, 0))*(1-i/4)+P((4, 0))*i/4
        pole = mid+(tip-(P((0, 0))+P((4, 0)))/2)*(1-abs(i/2-1)**2*.6)
        g[i, 0] = C.add(pole*[1, 0, 1]); g[i, 1] = C.add((pole+edge)/2+(pole-mid)*.3)
    C.q += [(g[i, j], g[i, j+1], g[i+1, j+1], g[i+1, j]) for i in range(4) for j in range(2)]


# ---------------------------------------------------------------- from the cage to the fine net
def edges(q):
    """Every edge once, and for each side of each face the edge it is."""
    e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
    u, i = np.unique(e, axis=0, return_inverse=True)
    return u, i.reshape(-1, 4)


def facing(v, q):
    n = np.cross(v[q[:, 2]]-v[q[:, 0]], v[q[:, 3]]-v[q[:, 1]])
    out = np.zeros_like(v)
    for i in range(4):
        for k in range(3):
            out[:, k] += np.bincount(q[:, i], n[:, k], len(v))
    return out


def size(p):
    """How long the edges of the cage should be: short at the nose, the lips and the eyes, long on the body."""
    p = p*[1, 1, 1]; p[:, 1] = np.abs(p[:, 1])
    h = own(p); Y = S.Eye()
    nose = .30+.42*np.linalg.norm(h-[14.7, .4, -7.2], axis=1)
    eye = .40+.42*np.maximum(np.linalg.norm(h-Y.mid, axis=1)-.7, 0)
    lips = .40+.42*np.min([np.linalg.norm(h-back_, axis=1) for back_ in ([13.8, 0, -8.4], [12.6, 2, -8.4], [10.6, 3.5, -8.1])], axis=0)
    return np.minimum(np.minimum(nose, eye), np.minimum(lips, 1.9))


def settle(f, v, q, hold, times, mid, pace=.6, every=5):
    """Slides the points over the surface to the middle of their neighbours, as far as `hold` (1 = fixed) lets them. `mid` marks the points on the middle line, which stay there."""
    e, _ = edges(q); n = len(v)
    a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    w = np.where(mid[a] & ~mid[b], 2., 1.)/size((v[a]+v[b])/2)          # beyond the middle line lies the mirror image
    W = coo_matrix((w, (a, b)), (n, n)).tocsr()
    W = diags(1/np.asarray(W.sum(1)).ravel())@W
    free = (1-hold)[:, None]*pace
    go = np.flatnonzero(hold < 1)
    for k in range(times):
        m = facing(v, q); m[mid, 1] = 0; m = unit(m)
        d = (W@v-v)*free
        d -= (d*m).sum(1)[:, None]*m
        v = v+d
        v[mid, 1] = 0
        if k % every == 0:                              # the way to the surface hardly changes while the points slide
            way = gradient(f, v[go])
        s = np.clip(f(v[go]), -.3, .3)
        v[go] -= (s*np.minimum(1, 4*(1-hold[go])))[:, None]*way
        v[mid, 1] = 0
    return v


def folded(f, v, q):
    """How far each face looks out of the surface, at its worst corner: 1 straight out, below 0 turned over."""
    way = gradient(f, v, .02)
    n = [unit(np.cross(v[q[:, (i+1) % 4]]-v[q[:, i]], v[q[:, i-1]]-v[q[:, i]])) for i in range(4)]
    return np.min([(x*way[q[:, i]]).sum(1) for i, x in enumerate(n)], axis=0)


def mend(f, v, q, tag, mid, rounds=6):
    """Where faces are folded the points around them give way. The lips stay, and eyes, nostrils and ears but for their outermost rows and the threshold of the ear."""
    e, _ = edges(q); n = len(v)
    n_, col, row = tag[:, :3].T
    fast = ((n_ == 1) & (row < 1)) | (tag[:, 3] > 0) | ((n_ == 2) & (row > 1.4)) | ((n_ == 4) & (row > 1.6)) | ((n_ == 3) & ~loose(tag))
    for k in range(rounds):
        bad = (folded(f, v, q) < .15) & ~fast[q].all(1)
        if not bad.any():
            break
        near = np.zeros(n, bool); near[q[bad]] = True
        for _ in range(2+k//2):
            grow = near[e].any(1); near[e[grow]] = True
        near &= ~fast
        v = square(f, v, q, np.flatnonzero(near), mid, 5, None)
    return v


def square(f, v, q, go, mid, rounds, want=size, even_=.35, steps=25):
    """Moves the points `go` over the surface until the faces are as near to squares of the wanted size as they can be. A corner costs the more the flatter it is, and one that is
    turned over costs so much that it unfolds (the penalty of Garanzha and others, Foldover-free maps in 50 lines of code, 2021)."""
    from scipy.optimize import minimize
    n = len(v); free = np.zeros(n, bool); free[go] = True
    q = q[free[q].any(1)]
    a = q.ravel(); b, d = np.roll(q, -1, 1).ravel(), np.roll(q, 1, 1).ravel()
    use = np.unique(q); m = mid[go]
    v = v.copy(); at = np.full(n, -1); at[go] = np.arange(len(go))
    if want is None:                                    # as large as the faces are now, evened out
        near = np.sqrt(np.maximum(np.linalg.norm(v[b]-v[a], axis=1)*np.linalg.norm(v[d]-v[a], axis=1), 1e-9))
        L = np.repeat(near.reshape(-1, 4).mean(1), 4)
        mean = np.bincount(a, L, n)/np.maximum(np.bincount(a, minlength=n), 1); L = mean[a]
    N = np.zeros((n, 3))
    for k in range(rounds):
        N[use] = gradient(f, v[use], .02)
        if want is not None:
            L = want(v)[a]
        t1 = np.where(m[:, None], np.cross(N[go], [0, 1., 0]), np.cross(N[go], np.where(np.abs(N[go][:, :1]) < .7, [[1., 0, 0]], [[0, 0, 1.]]))); t1 = unit(t1)
        t2 = np.cross(N[go], t1)*~m[:, None]
        base, na = v*1., N[a]
        flat = (na*np.cross(v[b]-v[a], v[d]-v[a])).sum(1)/L**2
        eps = max(.3*max(-flat.min(), 0)*(1-k/rounds), .02)

        def cost(x):
            x = x.reshape(-1, 2); p = base.copy(); p[go] += t1*x[:, :1]+t2*x[:, 1:]
            e, g = (p[b]-p[a])/L[:, None], (p[d]-p[a])/L[:, None]
            det = (na*np.cross(e, g)).sum(1); r = np.sqrt(det*det+eps*eps)
            c = (det+r)/2; dc = (1+det/r)/2
            s = ((e*e).sum(1)+(g*g).sum(1))/2
            E = s/c+even_*(c+1/c)/2
            dE = (-s/c**2+even_*(1-1/c**2)/2)*dc
            de = (e/c[:, None]+dE[:, None]*np.cross(g, na))/L[:, None]
            dg = (g/c[:, None]+dE[:, None]*np.cross(na, e))/L[:, None]
            G = np.stack([np.bincount(b, de[:, i], n)+np.bincount(d, dg[:, i], n)-np.bincount(a, de[:, i]+dg[:, i], n) for i in range(3)], 1)[go]
            return E.sum(), np.c_[(G*t1).sum(1), (G*t2).sum(1)].ravel()
        x = minimize(cost, np.zeros(2*len(go)), jac=True, method='L-BFGS-B', options=dict(maxiter=steps)).x.reshape(-1, 2)
        s = np.linalg.norm(x, axis=1); x *= np.minimum(1, .35/(s+1e-9))[:, None]
        p = v[go]+t1*x[:, :1]+t2*x[:, 1:]
        for _ in range(2):
            p = p-np.clip(f(p), -.15, .15)[:, None]*gradient(f, p); p[m, 1] = 0
        v[go] = p
    return v


def finer(v, q, tag, hold, feature):
    """Cuts every face in four. New points lie in the middle; those of a feature where its rings run."""
    e, side = edges(q); n, m = len(v), len(e)
    new = np.vstack([v, v[e].mean(1), v[q].mean(1)])
    count = np.array([1e9, COLS*4]+[R.n for R in feature])

    def mean(t, count=count):
        """The place in the feature between two or four points, or none."""
        k = t[:, 0, 0].astype(int); same = (t[..., 0] == k[:, None]).all(1) & (k > 0)
        c = t[..., 1]; c0 = c[:, :1]; w = count[k][:, None]
        c = c0+(c-c0+w/2) % w-w/2
        return np.where(same[:, None], np.c_[k, c.mean(1) % w[:, 0], t[..., 2].mean(1)], 0)
    both = lambda t: np.c_[mean(t[..., :3]), mean(t[..., 3:], 0*count+1e9)]
    tag = np.vstack([tag, both(tag[e]), both(tag[q])])
    a, b = np.array([(0, 0)]*2+list(CAP))[tag[:, 3].astype(int)].T             # inside a patch a point belongs to the patch, not to the ring
    tag[(tag[:, 4] > 0) & (tag[:, 4] < a) & (tag[:, 5] > 0) & (tag[:, 5] < b), :3] = 0
    hold = np.r_[hold, hold[e].mean(1), hold[q].mean(1)]
    a, b = n+side, n+m+np.arange(len(q))
    q = np.concatenate([np.stack([q[:, k], a[:, k], b, a[:, k-1]], 1) for k in range(4)])
    return new, q, tag, hold


def rounded(v, q):
    """The points `finer` would give, moved the way Catmull and Clark do: each to the mean of the middles of the faces around it. Smooth, and without folds if the net has none."""
    e, side = edges(q); n, m = len(v), len(e)
    v = np.vstack([v, v[e].mean(1), v[q].mean(1)]); a, b = n+side, n+m+np.arange(len(q)); mid = np.abs(v[:, 1]) < 1e-9
    q = np.concatenate([np.stack([q[:, k], a[:, k], b, a[:, k-1]], 1) for k in range(4)])
    c = np.repeat(v[q].mean(1), 4, axis=0); count = np.bincount(q.ravel(), minlength=len(v))
    v = np.stack([np.bincount(q.ravel(), c[:, k], len(v))/count for k in range(3)], 1); v[mid, 1] = 0
    return v


def lip_line():
    """The line between the lips by column: 0 in the middle, 8 in the corner, 16 in the middle again on the lower lip."""
    from lips import Lips
    L = Lips(); mid = len(L.all)//2
    line = L.line[mid:][L.all[mid:] <= L.a[-1]]
    return lambda col: back(even(line, (COLS/2-np.abs(np.asarray(col)-COLS/2))/(COLS/2)))


def loose(tag):
    """The points on the back of the ear and round its foot, which need not stay on its rings."""
    return (tag[:, 0] == 3) & (((tag[:, 2] < 4) & (tag[:, 1] > 3.3) & (tag[:, 1] < 13.7)) | (tag[:, 2] < 2))


def blunt(f, v, q, tag, mid, times, turn, land):
    """Where the ear meets the head, at its threshold, round the end of its long arm and along the foot of its back, the form has sharp creases that no net can follow. There the skin lies
    on the same form with its edges rounded: at each point the mean of the form over a small ball. The points spread evenly over it. The normal is taken anew every `turn`
    steps and the points are laid on the form every `land` steps. Returns also which points these are."""
    n_, col, row = tag[:, :3].T
    go = (n_ == 3) & ((((col < 4.6) | (col > 13.1)) & (row >= .5)) | (row > 9) | ((row > .5) & (row < 3.6))) | (tag[:, 3] == 3)
    e, _ = edges(q); n = len(v)
    a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    W = coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr()
    W = diags(1/np.asarray(W.sum(1)).ravel())@W
    deep = go.astype(float); m = len(v)
    for _ in range(int(2*(m/12000)**.5)+1):             # from the border inwards the edges grow rounder
        deep = np.minimum(deep, W@deep)
    k = np.flatnonzero(go); ball = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)], float)
    ball /= np.maximum(np.linalg.norm(ball, axis=1), 1)[:, None]
    size_ = (ROUND*deep[k])[:, None, None]
    g = lambda p: f((p[:, None]+np.tile(size_, (len(p)//len(k), 1, 1))*ball).reshape(-1, 3)).reshape(len(p), -1).mean(1)
    v = v.copy()
    for i in range(times):
        if i % turn == 0:
            way = gradient(g, v[k], .03)
        d = (W[k]@v-v[k])*.5*np.minimum(1, 2*deep[k])[:, None]
        v[k] += d-(d*way).sum(1)[:, None]*way
        if (i+1) % land == 0:
            v[k] -= np.clip(g(v[k]), -.12, .12)[:, None]*way
    return v, go


def strip(v, tag, line):
    """The lips from their edge to the first row, a millimetre and a half away: straight across."""
    v = v.copy()
    lip = tag[:, 0] == 1
    k, one = np.flatnonzero(lip & (tag[:, 2] < 1)), np.flatnonzero(lip & (tag[:, 2] == 1))
    one = one[np.argsort(tag[one, 1])]
    row, i = tag[k, 2:3], np.searchsorted(tag[one, 1], tag[k, 1]-1e-6)
    v[k] = (1-row)*line(tag[k, 1])+row*v[one[i]]
    return v


def place(v, tag, hold, feature, line, first):
    """Puts the points of the features where their rings run."""
    v = v.copy()
    v = strip(v, tag, line)
    for n, R in enumerate(feature):
        k = np.flatnonzero((tag[:, 0] == n+2) & (tag[:, 2] >= 1) & (first | ~loose(tag)))
        v[k] = back(R(tag[k, 1], tag[k, 2]))
        k = np.flatnonzero((tag[:, 3] == n+2) & (tag[:, 0] == 0))
        v[k] = patch(R, *CAP[n], tag[k, 4], tag[k, 5])
    return v


def nets(skin, levels):
    """The nets of the left half, from the cage to the finest."""
    f = lambda p: skin(p)
    v, q, held, tag, feature = draft(skin)
    line = lip_line(); corner = line([COLS/2])
    mid = np.abs(v[:, 1]) < 1e-9
    hold = held.astype(float)
    v = settle(f, v, q, hold, 60, mid, .6, 1)
    hold[(tag[:, 0] > 1) & (tag[:, 2] == 0)] = 0          # the outermost ring of a feature belongs to the net round it
    v = square(f, v, q, np.flatnonzero(hold < 1), mid, 30)
    out = [(v, q, tag)]
    ringed = tag[:, 0] > 0
    hold = np.where(ringed, hold, np.where(v[:, 2] < 4, .2, .6)*hold)              # what is no feature may move from here on
    hold[(tag[:, 0] == 1) & (tag[:, 2] == 1)] = .9
    hold[(held > 0) & ~ringed & (np.linalg.norm(v-corner, axis=1) < 3.2)] = .98          # and the bend behind the corner of the mouth
    if skin.lean:
        hold[(held > 0) & (v[:, 0] < -4)] = .98          # the bare tail
    for n in range(1, levels+1):
        v, q, tag, hold = finer(v, q, tag, hold, feature)
        mid = np.abs(v[:, 1]) < 1e-9
        v = place(v, tag, hold, feature, line, n == 1)
        ear = loose(tag); hold[ear] = 0
        if n == 1:
            v = square(f, v, q, np.flatnonzero(ear), mid, 12, None)
        v, bend = blunt(f, v, q, tag, mid, (0, 60, 40, 60, 0)[n], *((4, 1) if n < 3 else (12, 6))); hold[bend] = 1
        if n > 3:                                       # by now the net is fine enough there: it only has to stay smooth
            v[bend] = rounded(*out[-1][:2])[bend]
        hold = np.maximum(hold, .98*step((1.2-np.linalg.norm(v-corner, axis=1))/.8))         # sliding would draw the points behind the corner of the mouth in front of it
        v = settle(f, v, q, hold, (0, 20, 12, 8, 5)[n], mid, .5)
        fixed = np.where(((tag[:, 0] == 1) & (tag[:, 2] < 1)) | bend, 1, .98)
        v = settle(f, v, q, fixed, 2, mid, 0.)
        v = strip(mend(f, v, q, tag, mid, 5), tag, line)
        out.append((iron(soften(v, q, tag, mid, (0, 0, 2, 6, 14)[n]), q, tag), q, tag))
    return out


def soften(v, q, tag, mid, times):
    """Takes the ripples out of the surface without shrinking it; the edges of lids and nostrils and the rows beside the lips keep their form."""
    e, _ = edges(q); n = len(v)
    a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    W = coo_matrix((np.where(mid[a] & ~mid[b], 2., 1.), (a, b)), (n, n)).tocsr()
    W = diags(1/np.asarray(W.sum(1)).ravel())@W
    fine = ((tag[:, 0] == 2) & (tag[:, 2] > 3)) | ((tag[:, 0] == 4) & (tag[:, 2] > .8)) | (tag[:, 0] == 1) | (tag[:, 3] > 0)
    keep = fine.astype(float)
    for _ in range(6):
        keep = np.maximum(keep, .8*(W@keep))
    w = (1-keep)[:, None]
    for _ in range(times):
        for a in (.5, -.53):
            v = v+a*w*(W@v-v)
            v[mid, 1] = 0
    return v


def iron(v, q, tag, rounds=12):
    """Where two faces next to each other still lie folded over, the points around them move to the middle of their neighbours. Lips, lids and nostrils stay."""
    e, side = edges(q); n = len(v); mid = np.abs(v[:, 1]) < 1e-9
    a, b = np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]]
    W = coo_matrix((np.where(mid[a] & ~mid[b], 2., 1.), (a, b)), (n, n)).tocsr()
    W = diags(1/np.asarray(W.sum(1)).ravel())@W
    fast = (tag[:, 0] == 1) | (tag[:, 0] == 2) | (tag[:, 0] == 4) | (tag[:, 3] > 0)
    order = np.argsort(side.ravel(), kind='stable'); s = side.ravel()[order]; two = np.flatnonzero(s[1:] == s[:-1])
    f, g = order[two]//4, order[two+1]//4
    for k in range(rounds):
        m = unit(np.cross(v[q[:, 2]]-v[q[:, 0]], v[q[:, 3]]-v[q[:, 1]]))
        bad = ((m[f]*m[g]).sum(1) < 0) & ~fast[e[s[two]]].any(1)
        if not bad.any():
            break
        near = np.zeros(n, bool); near[q[np.r_[f[bad], g[bad]]]] = True
        for _ in range(k//4):
            near[e[near[e].any(1)]] = True
        near &= ~fast & (np.linalg.norm(own(v)-[10.3, 2.4, -8.1], axis=1) > 1.)          # across the corner of the mouth the lips would pull at each other
        for _ in range(4):
            v = v+.6*near[:, None]*(W@v-v); v[mid, 1] = 0
    return v


def whole(v, q):
    """Both halves."""
    mid = np.abs(v[:, 1]) < 1e-9
    other = np.where(mid, np.arange(len(v)), len(v)+np.cumsum(~mid)-1)
    return np.vstack([v, v[~mid]*[1, -1, 1]]), np.vstack([q, other[q][:, ::-1]])


def cut(v, q, tag):
    """Parts the lips: the points of their edges come to lie by the width of a hair above and below the line between them, and both turn in a little (lips.crease). From here on
    the height above that line tells the two lips apart, so every point near it has to lie on the side of its own lip. Behind the corners the skin is whole and stays."""
    from lips import HAIR, crease
    v = v.copy()
    lip = (tag[:, 0] == 1) & (tag[:, 2] == 0)
    edge = [np.flatnonzero(lip & (s*(COLS/2-tag[:, 1]) > 0)) for s in (1, -1)]
    near = np.linalg.norm(own(v)-[11.5, 0, -8.5], axis=1) < 4.5
    e, _ = edges(q); e = e[near[e].all(1)]
    far = coo_matrix((np.linalg.norm(v[e[:, 0]]-v[e[:, 1]], axis=1), e.T), (len(v),)*2).tocsr()
    far = [dijkstra(far, directed=False, indices=k, min_only=True, limit=1.) for k in edge]

    turn_ = lambda h: np.abs(np.arctan2(h[:, 1], h[:, 0]-(S.M.CORNER[0]-.6)))
    before = turn_(own(v)) < turn_(own(v[lip & (tag[:, 1] == COLS/2)])).min()

    def sides():
        for k, s in zip(edge, (1, -1)):
            for _ in range(4):
                v[k, 2] += s*HAIR-S.M.above(own(v[k]))
        up = np.zeros(len(v)); up[near] = S.M.above(own(v[near]))
        for d, other, s in zip(far, far[::-1], (1, -1)):
            k = np.flatnonzero(before & (d > 0) & (d < 1) & (d+.001 < other) & (s*up < HAIR+.1*np.minimum(d, .3)))
            for _ in range(4):
                v[k, 2] += s*(HAIR+.1*np.minimum(d[k], .3))-S.M.above(own(v[k]))
    sides()
    h = own(v[near]); v[near] = back(h+crease(h)[0])
    sides()
    return v


def build(skin, levels):
    """The whole skin at every level, as (points, faces)."""
    return [whole(cut(v, q, tag), q) for v, q, tag in nets(skin, levels)]
