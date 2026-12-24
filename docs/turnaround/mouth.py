"""The head with its mouth open, as solids: skin torn along the line of the mouth, inside of the mouth, tongue and teeth.

The lower jaw turns about the axis through both jaw joints. The chin follows it as one piece. The corner of the mouth only slides back a little, so the lower lip keeps its length; the white of the muzzle and of the cheek stays with the skull.
Every vertex keeps its place in the closed head as well, so the marks of the face are looked up there. Coordinates are counted from panda.HEAD, in centimetres."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
import panda as A
import surface as U

# Joint of the jaw: the skull NSMT-M13747 with its lower jaw, seen from the side, laid into the head by its front teeth, eye and nose bone; they meet within 2 mm.
JOINT = np.array([7.5, 0, -4.0])
FULL, HALF = 26, 13                        # degrees, a yawn and a mouth half open
SLIDE = np.array([-.55, 0, 0])            # way of the corner up to the yawn; from two photos of one animal in profile, 10 and 24 degrees open
CORNER = np.array([10.5, 3.75, -8.1])      # of the closed mouth: it runs on under the fur behind the end of the drawn line; from a yawn seen from the side
# Teeth of UMMZ 114841, left side: x, y, half length, half width, height of the crown. The front teeth stand just behind the lips.
UPPER = [('I1', 13.2, .13, .09, .1, .3), ('I2', 13.16, .35, .09, .1, .32), ('I3', 13.0, .57, .12, .12, .42), ('C', 12.3, 1.08, .26, .19, .95), ('P2', 11.85, 1.34, .2, .16, .4),
         ('P3', 11.19, 1.6, .32, .38, .5), ('P4', 10.54, 1.72, .32, .52, .5), ('M1', 9.84, 1.8, .38, .58, .5), ('M2', 9.18, 1.72, .3, .48, .42)]
LOWER = [('I1', 13.06, .1, .07, .09, .25), ('I2', 13.04, .27, .07, .09, .27), ('I3', 12.96, .45, .08, .1, .3), ('C', 12.78, .8, .2, .18, .95), ('P2', 11.87, 1.0, .21, .15, .42),
         ('P3', 11.38, 1.12, .22, .17, .4), ('P4', 10.82, 1.27, .3, .24, .45), ('M1', 10.08, 1.45, .39, .29, .45), ('M2', 9.22, 1.6, .42, .3, .36)]
# Chewing surface from the front teeth to the last molar: rising to the back. Mean of the skull with its lower jaw and of the lower teeth in a photo of an open mouth in profile, which lie 2 mm apart.
CHEW = np.array([(13.2, -8.1), (12.6, -7.92), (12.0, -7.62), (11.2, -7.35), (10.4, -7.05), (9.85, -6.62), (9.3, -6.2), (8.8, -5.9)])
_chew = PchipInterpolator(CHEW[::-1, 0], CHEW[::-1, 1])
bite = lambda x: _chew(np.clip(np.asarray(x, float), 8.8, 13.2))
step = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))


def turn(p, angle, axis=JOINT):
    """Opens the jaw: turns points about the axis from side to side through both joints."""
    a = np.radians(angle)
    q = np.asarray(p, float)-axis
    c, s = np.cos(a), np.sin(a)
    return np.stack([c*q[..., 0]+s*q[..., 2], q[..., 1], -s*q[..., 0]+c*q[..., 2]], -1)+axis


@lru_cache(None)
def lip_line():
    """Height of the closed mouth by direction from a point in the middle between the corners."""
    q = A.LINES['mouth']-A.HEAD
    a = np.arctan2(q[:, 1], q[:, 0]-(CORNER[0]-.6))
    return PchipInterpolator(np.r_[a, np.arctan2(CORNER[1], .6), 1.8, np.pi], np.r_[q[:, 2], CORNER[2], CORNER[2], CORNER[2]])


def above(p):
    """How far a point of the closed head lies above the line of the mouth."""
    return p[:, 2]-lip_line()(np.arctan2(abs(p[:, 1]), p[:, 0]-(CORNER[0]-.6)))


def follow(p, angle, below=True):
    """Where the skin goes: the chin with the jaw, the skin around the corner of the mouth back with the corner, all above that stays."""
    x, up, k = p[:, 0], above(p), angle/FULL
    near = 1-step(np.hypot(x-CORNER[0], np.where(up > 0, 1.6*up, 0))/3.6)
    near *= 1-.8*step((abs(p[:, 1])-3.3)/.7)*step((up+.3)/.5)                     # the white of the cheek beside it stays
    slide = p+SLIDE*k*near[:, None]
    if below:
        lip, deep = step((x-CORNER[0])/1.4), step((x-1.5)/7.5)
        lip = np.maximum(lip, (1-step((abs(p[:, 1])-1.6)/.9))*step((x-8.5)/1.5))           # under the tongue it is all chin
        stay = step((abs(p[:, 1])-2.4)/.7)*(1-step((x-9.9)/.7))*step(-up/.3)        # the ruff of the cheek hangs outside the jaw and stays
        u = (lip+(1-lip)*step(-up/1.7))*(1-stay)
        jaw = _each(p, angle*(deep+(1-deep)*lip))
        q = slide+(jaw-slide)*u[:, None]
        q += _taut(p, up, angle, lip)*(step((x-CORNER[0]+.6)/.6)*(1-step(-up/.7))*(1-(1-step((abs(p[:, 1])-1.)/.5))*step((12.9-x)/.5)))[:, None]
    else:
        q = slide
    pull = (1-step(np.hypot(x-CORNER[0], p[:, 2]-CORNER[2])/3.4))*step(abs(p[:, 1])/2.5)
    pull *= (1-step(up/.6))*(1-.85*step((abs(p[:, 1])-3.8)/.8))                      # the white of the cheek beside it stays
    q[:, 1] -= k**.8*1.2*pull*np.sign(p[:, 1])         # a wide mouth draws the corners and the lower lip in: seen from the front it is a V
    if below:                                       # the fur of the chin, pressed flat while the mouth is shut, stands off a little
        q += turn(np.array([[.25, 0, -.97]]), angle, np.zeros(3))*(.3*k*step((x-10.8)/1.3)*step((-up-.15)/.7))[:, None]
        q[:, 1] *= 1-.24*k*step((x-11.2)/1.2)*step((1.5+up)/1.)
    else:                                           # the upper lip is drawn up a little in front
        q[:, 2] += .28*k*np.exp(-(up/.7)**2)*step((x-11.9)/1.4)
    return q


FRONT = 13.8                               # foremost point of the lower lip


def corner(angle):
    """The corner of the open mouth: slid back, and a little below the edge of the upper lip, which runs into it in an arc."""
    k = angle/FULL
    return CORNER+SLIDE*k-[0, 0, .3*k]


def lip_curve(angle, t):
    """Edge of the open lower lip from the corner, 0, to the front, 1. It is soft: it leaves the corner straight down and swings forward to the front of the jaw in one arc,
    while the bone below it turns. Drawn after a yawn in profile; the same rule fits the half open mouth of that animal."""
    t = np.asarray(t, float)[..., None]
    a, b = corner(angle), turn(np.array([FRONT, 0, float(lip_line()(0))]), angle)
    return a*[1, 0, 1]+2*t*(1-t)*np.array([0, 0, .8*(b[2]-a[2])])+t*t*(b-a*[1, 0, 1])


def _taut(p, up, angle, on):
    lip = p-np.c_[0*up, 0*up, up]
    x, k = np.clip(p[:, 0], CORNER[0], FRONT), angle/FULL
    lip[:, 0] = x
    slide = lip+SLIDE*k*(1-step((x-CORNER[0])/3.6))[:, None]
    now = slide+(turn(lip, angle)-slide)*on[:, None]
    return np.where(p[:, :1] < FRONT, lip_curve(angle, (x-CORNER[0])/(FRONT-CORNER[0]))-now, 0)*[1, 0, 1]*step(angle/6)


def _each(p, angles):
    a = np.radians(angles)
    q = p-JOINT
    c, s = np.cos(a), np.sin(a)
    return np.stack([c*q[:, 0]+s*q[:, 2], q[:, 1], -s*q[:, 0]+c*q[:, 2]], -1)+JOINT


def split(v, t, f):
    """Cuts a mesh along f = 0: the triangles above and below, with new points on the line."""
    v, f, up, low, made = list(map(np.array, v)), list(f), [], [], {}

    def mid(i, j):
        key = (min(i, j), max(i, j))
        if key not in made:
            u = f[i]/(f[i]-f[j])
            made[key] = len(v)
            v.append(v[i]+(v[j]-v[i])*u)
            f.append(0.)
        return made[key]
    for tri in t:
        s = [f[i] >= 0 for i in tri]
        if all(s) or not any(s):
            (up if s[0] else low).append(tuple(tri))
            continue
        k = next(i for i in range(3) if s[i] != s[(i+1) % 3] and s[i] != s[(i+2) % 3])
        a, b, c = tri[k], tri[(k+1) % 3], tri[(k+2) % 3]
        d, e = mid(a, b), mid(a, c)
        one, two = (up, low) if s[k] else (low, up)
        one.append((a, d, e)); two += [(d, b, c), (d, c, e)]
    return np.array(v), np.array(up), np.array(low)


@lru_cache(None)
def _under():
    v, t = U.faces(U.skull()[0])
    P = look({'skull': (v, v, t)}, np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], float), (-3, 16, -8, 8), .04)[2]
    return P[..., 2]


def _belly(p):
    """Height of the under side of the skull table below each point; where there is none, far up."""
    G = _under()
    i = np.clip(((-p[:, 1]+8)/.04).astype(int), 0, G.shape[0]-1)
    j = np.clip(((p[:, 0]+3)/.04).astype(int), 0, G.shape[1]-1)
    return np.nan_to_num(G[i, j], nan=9.)


@lru_cache(None)
def skin():
    v, t = U.faces(U.skull()[0])
    return split(v, t, above(v))


def rim(n=121):
    """The line of the mouth on the skin from the animal's right corner round the front to the left one, closed."""
    v, up, low = skin()
    z = lip_line()
    out = []
    from shapely.geometry import LineString
    a0 = np.arctan2(CORNER[1]+.3, .6)
    for a in np.linspace(-a0, a0, n):
        r = np.linspace(.4, 5, 300)
        c = np.array([CORNER[0]-.6, 0])
        q = np.c_[c[0]+r*np.cos(a), r*np.sin(a)]
        half = _wide(q[:, 0], float(z(abs(a))))
        k = np.argmax((abs(q[:, 1]) >= half-1e-6) & (r > 1.2))
        out.append([q[k, 0], q[k, 1], float(z(abs(a)))])
    return gaussian_filter1d(np.array(out), 1.5, axis=0, mode='nearest')


@lru_cache(None)
def _level(z):
    g = U.cut(2, z)
    g = max(getattr(g, 'geoms', [g]), key=lambda q: q.area)
    q = np.array(g.exterior.coords)
    q = q[(q[:, 1] >= 0) & (q[:, 0] > 9)]
    return q[np.argsort(q[:, 0])]


def _wide(x, z):
    q = _level(round(z, 2))
    return np.interp(x, q[:, 0], q[:, 1], right=0)


def ribbon(*rows):
    V = np.stack([np.asarray(r) for r in rows])
    m, n = V.shape[:2]
    i = (np.arange(m-1)[:, None]*n+np.arange(n-1)).ravel()
    return V.reshape(-1, 3), np.vstack([np.c_[i, i+1, i+n], np.c_[i+1, i+n+1, i+n]])


def tooth(name, x, y, a, b, h, up, side):
    """A cone for a corner tooth, a low rounded crown for the others."""
    z = float(bite(x))
    slope = float(bite(x+a)-bite(x-a))/(2*a)                       # the crowns stand along the rising row
    t = np.linspace(0, 2*np.pi, 17)
    rows = []
    if name == 'C':
        for u in np.linspace(0, 1, 9):
            r = (1-u**1.5)*.97+.03
            back = -.28*u*u*(1 if up else -.2)
            rows.append(np.c_[x+back+a*r*np.cos(t), side*(y+(.0 if up else .07*u))+b*r*np.sin(t), np.full(17, (z+.5-h*u) if up else (z-.42+h*u))])
    else:
        for u in np.linspace(0, 1, 6):
            r = np.sqrt(max(1-(u*.97)**3, 0))
            rows.append(np.c_[x+a*r*np.cos(t), side*y+b*r*np.sin(t), (z+h-h*u if up else z-h+h*u)+slope*a*r*np.cos(t)])
    return ribbon(*rows)


def tongue(out=0.):
    """Upper side and edge of the tongue lying in the lower jaw; `out` slides its front part out of the mouth."""
    x = np.linspace(8.3, 12.55, 26)
    s = (x-x[0])/np.ptp(x)
    half = np.interp(s, [0, .2, .5, .8, .9, .96, 1], [.95, 1.0, 1.0, .88, .72, .5, .05])
    top = bite(x)-.30+.30*np.sin(np.pi*np.clip(s*.9+.05, 0, 1))-.12*s
    if out:
        far = step((s-.25)/.6)
        x = x+out*far
        top = top+.28*far-np.clip(x-13.3, 0, None)**1.5*.45
    u = np.linspace(-1, 1, 21)
    V = np.stack([np.stack([np.full(21, x[i]), half[i]*u, top[i]-np.interp(s[i], [0, .35], [1.1, .55])*abs(u)**np.interp(s[i], [0, .35], [2, 3.2])-.10*np.exp(-(u/.13)**2)*np.interp(s[i], [0, .2, .85, 1], [0, 1, 1, 0])], -1) for i in range(len(x))])
    W = V.copy()
    W[..., 2] = top[:, None]-.6
    return ribbon(*V), ribbon(*np.stack([V[:, 0], W[:, 0]], 0)), ribbon(*np.stack([V[:, -1], W[:, -1]], 0))


def lay(g, angle):
    """The tongue in the open mouth: its front goes with the jaw, its root hangs in the throat and stays there."""
    g = np.atleast_2d(np.asarray(g, float))
    return _each(g, angle*(.12+.88*step((g[:, 0]-6.6)/5.6)))


def build(angle, out=0.):
    """Name -> vertices in the open head, the same in the closed one, triangles."""
    v, up, low = skin()
    S = {}
    S['upper'] = follow(v, angle, False), v, up
    S['lower'] = follow(v, angle), v, low
    j, t = U.faces(U.jaw())
    j, _, t = split(j, t, j[:, 2]-_belly(j)-.06)                    # what of it lies inside the closed head is left out
    S['jaw'] = follow(j, angle), j, t
    q = rim()
    hi, edge = follow(q, angle, False), follow(q, angle)
    inside = q+np.c_[-.10*step((q[:, 0]-11)/1.5), -.06*np.sign(q[:, 1]), .13*step((q[:, 0]-10.6)/.9)]        # the rim of the lower lip is hidden behind the upper one while the mouth is closed
    lo = follow(inside-[0, 0, .13], angle)+turn(np.c_[0*q[:, 0], 0*q[:, 0], inside[:, 2]-q[:, 2]], angle, np.zeros(3))
    lo = np.where((q[:, 0] > 10.6)[:, None], lo, edge)
    S['lip'] = ribbon(edge, lo)[0], ribbon(q, q)[0], ribbon(edge, lo)[1]
    for s in (1, -1):                               # the fold of skin that rounds the corner
        g, h = _web(angle)
        S[f'web{s}'] = ribbon(g*[1, s, 1], h*[1, s, 1])[0], ribbon(*[np.tile([10.6, 3.6*s, -8.05], (len(g), 1))]*2)[0], ribbon(g, h)[1]
    c = np.array([10.8, 0, 0])
    inner = lambda s, z: np.c_[c[0]+(q[:, 0]-c[0])*s[0], np.sign(q[:, 1])*np.minimum(abs(q[:, 1]*s[1]), 2.9*s[1]), z]
    # roof: lip, gum, palate; floor: lip, gum, ground under the tongue
    gx = lambda s: inner(s, 0*q[:, 0])
    a, b = gx((.80, .74)), gx((.62, .5))
    top = hi+[-.15, 0, .15]
    roof = [top, *[top+(np.c_[a[:, :2], bite(a[:, 0])+.42]-top)*u for u in (.3, .65, 1)], np.c_[b[:, :2], bite(b[:, 0])+.8], np.c_[b[:, 0]*.35+c[0]*.65-1.2, b[:, 1]*.1, bite(b[:, 0])+.95]]
    S['roof'] = ribbon(*roof)[0], *ribbon(*roof)
    d, e = gx((.79, .60)), gx((.60, .42))
    ground = [np.c_[d[:, :2], bite(d[:, 0])-.42], np.c_[e[:, :2], bite(e[:, 0])-.62], np.c_[e[:, 0]*.3+c[0]*.7-1.6, e[:, 1]*.1, bite(e[:, 0])-.7]]
    for g in ground:
        g[:, 1] *= 1-.2*angle/FULL*step((g[:, 0]-11)/1.2)
    ground = [turn(g, angle) for g in ground]
    floor = [lo, *[lo+(ground[0]-lo)*np.array([u, u**.6, 1-(1-u)**1.4]) for u in (.15, .3, .5, .75, 1)], *ground[1:]]      # down inside the cheek first, then in to the teeth
    S['floor'] = ribbon(*floor)[0], *ribbon(*floor)
    S['throat'] = _throat(angle)
    for i, (g, tt) in enumerate(tongue(out)):
        S[f'tongue{i}'] = lay(g, angle), g, tt
    for row, way, a_ in ((UPPER, True, 0), (LOWER, False, angle)):
        for n, *m in row:
            for s in (1, -1):
                g, tt = tooth(n, *m, way, s)
                S[f'{"up" if way else "low"}{n}{s}'] = turn(g, a_), g, tt
    return S


def _web(angle, n=24):
    """Edge of the upper lip near the left corner and the arc that leaves it for the corner."""
    q = rim()
    q = q[q[:, 1] > 0]
    v = follow(q, angle, False)
    i = np.argsort(v[:, 0])
    c = corner(angle)
    top = lambda x: np.array([np.interp(x, v[i, 0], v[i, k]) for k in range(3)])
    x1, k = c[0]+.25+.6*angle/FULL, len(q)-1
    a, low = top(x1), follow(CORNER[None], angle)[0]
    e = np.array([c[0], low[1], c[2]])
    m = np.array([c[0]+.02, low[1], top(c[0]+.02)[2]])
    u = np.linspace(0, 1, n)[:, None]
    return np.array([top(x) for x in np.linspace(x1, c[0], n)]), a*(1-u)**2+2*u*(1-u)*m+e*u*u


def _throat(angle):
    """A dark wall behind the tongue."""
    y = np.linspace(-1.9, 1.9, 9)
    rows = [np.c_[np.full(9, 7.9-.2*u), y*(1-.1*u), np.full(9, -5.2)*(1-u)+u*turn(np.array([[8.0, 0, -8.6]]), angle)[0, 2]] for u in np.linspace(0, 1, 5)]
    g, t = ribbon(*rows)
    return g, g, t


def look(solids, R, box, h=.03):
    """Depth picture: which solid is nearest in each cell, its place in the open and in the closed head, and whether it shows its inner side."""
    x0, x1, y0, y1 = box
    W, H = int(round((x1-x0)/h)), int(round((y1-y0)/h))
    D, K = np.full((H, W), -1e9), np.full((H, W), -1)
    P, Q, B = np.full((H, W, 3), np.nan), np.full((H, W, 3), np.nan), np.zeros((H, W), bool)
    for k, (v, rest, t) in enumerate(solids.values()):
        q = v@R.T
        g = np.c_[(q[:, 0]-x0)/h-.5, (q[:, 1]-y0)/h-.5, q[:, 2]]
        for tri in t:
            a, b, c = g[tri]
            s = (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
            if abs(s) < 1e-9:
                continue
            i0, i1 = max(int(np.ceil(min(a[0], b[0], c[0]))), 0), min(int(np.floor(max(a[0], b[0], c[0]))), W-1)
            j0, j1 = max(int(np.ceil(min(a[1], b[1], c[1]))), 0), min(int(np.floor(max(a[1], b[1], c[1]))), H-1)
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(np.arange(i0, i1+1), np.arange(j0, j1+1))
            u = ((b[0]-X)*(c[1]-Y)-(b[1]-Y)*(c[0]-X))/s
            w = ((c[0]-X)*(a[1]-Y)-(c[1]-Y)*(a[0]-X))/s
            z = u*a[2]+w*b[2]+(1-u-w)*c[2]
            cell = np.s_[j0:j1+1, i0:i1+1]
            m = (u >= -1e-6) & (w >= -1e-6) & (u+w <= 1+1e-6) & (z > D[cell])
            if not m.any():
                continue
            D[cell][m], K[cell][m], B[cell][m] = z[m], k, s < 0
            for O, V in ((P, v), (Q, rest)):
                O[cell][m] = (u[..., None]*V[tri[0]]+w[..., None]*V[tri[1]]+(1-u-w)[..., None]*V[tri[2]])[m]
    return D, K, P, Q, B


def middle(angle):
    """The cut through the middle of the head: name -> line or outline (x, z)."""
    V, J = U.skull()[0], U.jaw()
    c = V.shape[1]//4
    top, low, chin = V[:, c], V[:, 3*c], J[:, 3*c]
    q = rim()
    hi, lo = q[len(q)//2], q[len(q)//2]
    k = np.argsort(top[:, 0])
    top, low = top[k], low[k]
    lips = low[(low[:, 2] > hi[2]+.02) & (low[:, 0] > hi[0]+.05)][::-1]
    up = follow(np.vstack([top, lips, hi[None]]), angle, False)
    x = np.linspace(2, lo[0]-.15, 120)
    j = np.argsort(chin[:, 0])
    z = np.minimum(np.interp(x, low[:, 0], low[:, 2]), np.interp(x, chin[j, 0], chin[j, 2], left=9, right=9))
    under = np.vstack([np.c_[x, 0*x, gaussian_filter1d(z, 1.5)], lo-[.05, 0, .1], lo])
    down = follow(under, angle)
    even = gaussian_filter1d(down, 7, axis=0, mode='nearest')              # behind the chin the throat is one soft line
    down += (even-down)*step((9.6-under[:, 0])/1.2)[:, None]
    rim_ = turn(lo+[-.1, 0, .13], angle)
    down = np.vstack([down, rim_])
    hi, lo = up[-1], rim_
    gum = np.array([(13.0, 0, bite(13.0)+.35), (12.6, 0, bite(12.6)+.62), (11.6, 0, bite(11.6)+.95), (10.4, 0, bite(10.4)+1.0), (9.4, 0, bite(9.4)+.85), (8.6, 0, bite(8.6)+.72)])
    soft = np.array([gum[-1], (7.8, 0, -5.3), (7.0, 0, -5.75), (6.6, 0, -6.35)])          # the soft part behind the last teeth hangs down
    v, _ = tongue()[0]
    v = v.reshape(-1, 21, 3)[:, 10]
    root = np.array([(5.7, 0, -7.75), (6.6, 0, -7.45), (7.5, 0, -6.85)])
    t = lay(np.vstack([root, v]), angle)
    tip = turn(np.array([(12.45, 0, bite(12.45)-.75), (11.6, 0, bite(11.6)-.85), (12.9, 0, bite(12.9)-.5), (13.05, 0, bite(13.05)-.35)]), angle)
    p = lambda a: np.asarray(a)[:, [0, 2]]
    return dict(up=p(up), under=p(down), palate=p(np.vstack([hi, gum])), soft=p(soft), tongue=p(t), floor=p(np.vstack([tip[1], tip[0], tip[2], tip[3], lo])))
