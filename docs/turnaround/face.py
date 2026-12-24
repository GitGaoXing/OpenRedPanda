"""Draws eyelids, open mouth, teeth and turning ears. Usage: face.py   writes 14-face.svg/png beside itself.

Above the line of the mouth everything is the closed head of the head sheet; below it the outlines come from mouth.py, coloured by where each point lies when the mouth is closed."""
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter1d
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
import panda as A
import surface as U
import mouth as M
import sheet as S
import rear
from oblique import ear_depth, has, region
from sheet import DARK, FAWN, GUIDE, INK, LID, PALE, RUST, SOFT, WHITE, BLACK, Sheet, curve, cut, each, edge

L = {k: v-A.HEAD for k, v in A.LINES.items() if np.asarray(v).ndim == 2 and v.shape[1] == 3}
RED = '#b4553f'                                 # measures and axes
PLANE = dict(front=[1, 2], side=[0, 2], top=[0, 1])
# Seen from the front, seen from the left side, seen from above.
LOOK = dict(front=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float), side=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float))
GUM, LINING, TONGUE, DEEP, TOOTH, LIP, TEAR = '#dba09c', '#a5625f', '#d397a6', '#2a1719', '#fffbf0', '#4f4642', '#d5a077'
CORNER_Z = M.CORNER[2]
TURNS = (0, 17, 34)                             # degrees an ear turns outwards
AXIS = np.array([9.2, 3.7, .92])                # it turns about an upright line through the front of its root on the side of the crown: in two photos of Beiguo, the head the same, the outer edge comes in while the inner one stays
ROLL, OUT, UP, BACK = .45, .01, .028, .035      # per degree of the turn: how much its lower end swings outwards, and how far it slides out, up and back (BV1w6E16EEtF 19.4 and 21.0 s from the front, turned 28 degrees; BV1PEUPz4EG7 17 and 23 s from the side, about 17)
TOP = 3.68                                      # tip of the ear at rest, above HEAD


class Face(Sheet):
    """`moved` changes points of the present view before they are placed."""
    moved = None
    clips = 0

    def px(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        return super().px(p if self.moved is None else self.moved(p))

    @contextmanager
    def move(self, f):
        self.moved = f
        yield
        self.moved = None

    @contextmanager
    def inside(self, shape):
        Face.clips += 1
        d = ''.join(self.path(g.exterior.coords, True)+''.join(self.path(r.coords, True) for r in g.interiors) for g in each(shape) if g.geom_type == 'Polygon')
        self.out.append(f'<clipPath id="f{Face.clips}"><path d="{d}" clip-rule="evenodd"/></clipPath><g clip-path="url(#f{Face.clips})">')
        yield
        self.out.append('</g>')


@contextmanager
def without(*names):
    """The head drawing with some of its parts left out."""
    was = {n: getattr(S, n) for n in names}
    marks = A.white, A.hollow
    for n in names:
        setattr(S, n, lambda *a, **k: None)
    if 'ear' in names:
        A.white = A.hollow = lambda *a: Polygon()
    yield
    for n, f in was.items():
        setattr(S, n, f)
    A.white, A.hollow = marks


@contextmanager
def alone(yes=True):
    """The head without neck and shoulders."""
    was = S.shapes
    if yes:
        S.shapes = lambda view: {**was(view), 'body': Polygon()}
    yield
    S.shapes = was


def at(view, shape):
    return affinity.translate(shape, *A.HEAD[PLANE[view]])


# ---------------------------------------------------------------- eyes
SEAM = np.array([(1.36, -4.78), (1.7, -4.76), (2.1, -4.69), (2.5, -4.54), (2.9, -4.35)])     # where the lids meet: two photos of Beiguo and one profile


def seam(n=60):
    """Line on which the lids meet, from the inner to the outer corner, on the slope the eye lies on."""
    e = L['eye']
    w, *_ = np.linalg.lstsq(np.c_[np.ones(len(e)), e[:, 1:]], e[:, 0], rcond=None)
    q = curve(SEAM, n)
    k = np.clip(1-((q[:, 0]-e[:, 1].mean())/.8)**2, 0, 1)
    return np.c_[np.c_[np.ones(n), q]@w+.1*k, q]


def lids(view, shut):
    """Edges of the upper and the lower lid in a view, counted from HEAD, from corner to corner, for 0 open to 1 shut; and the open eye itself, as the head sheet draws it."""
    c = A.flat(A.LINES['pupil'], view, 1)[0]
    ball = Polygon(A.flat(A.LINES['eye'], view, 1)).buffer(0) if view == 'front' else affinity.rotate(affinity.scale(Point(c).buffer(1, 40), .27, .49), 8)
    ball = affinity.translate(ball, *-A.HEAD[PLANE[view]])
    m = seam()[:, PLANE[view]]
    m = m[np.argsort(m[:, 0])]
    a, b = ball.bounds[0], ball.bounds[2]
    a, b = a+.4*(m[0, 0]-a), b+.4*(m[-1, 0]-b)                              # the corners are drawn out to a point towards the ends of the line
    u = a+(b-a)*(1-np.cos(np.linspace(0, np.pi, 80)))/2
    line = np.interp(u, *m.T)
    o = ball.centroid.x
    h = np.array([ball.bounds[3], ball.bounds[1]])-np.interp(o, *m.T)       # how far each lid stands off the line when the eye is open
    k = np.sin(np.pi*(u-a)/(b-a)).clip(0)**.62*(1-shut)
    return np.c_[u, line+h[0]*k], np.c_[u, line+h[1]*k], ball, m


def brush(q, w):
    """A line of changing half width."""
    return unary_union([unary_union([Point(a).buffer(r), Point(b).buffer(t)]).convex_hull for a, b, r, t in zip(q, q[1:], w, w[1:])])


def eye(s, view, shut):
    """The eye of the head sheet with the lids drawn over it. The fur of the lid is that of the forehead: only a narrow band along its edge is dark."""
    if not shut:
        return S.eye(s, view, 1)
    h, front = A.HEAD[PLANE[view]], view == 'front'
    up, low, ball, m = lids(view, shut)
    t = np.linspace(0, 1, 80)
    lens = np.sin(np.pi*t)**.7
    line = curve(m[::6], 80)
    lash = np.c_[line[:, 0], line[:, 1]+np.interp(line[:, 0], up[:, 0], up[:, 1]-np.interp(up[:, 0], *line.T))]
    over = lambda q, a: Polygon(np.r_[q+np.c_[0*t, a*lens], q[::-1]]).buffer(0)
    skin = Polygon(L['lid'][:, PLANE[view]]).buffer(0)                               # the skin below the eye reaches up to the lower lid
    q = low[(low[:, 0] > skin.bounds[0]-.02) & (low[:, 0] < skin.bounds[2]+.02)]
    skin = unary_union([skin, LineString(q)]).convex_hull
    i = 0 if front else -1                          # below the inner corner the dark skin runs on to the white of the muzzle
    muzzle = unary_union(S.muzzle_front()) if front else S.ahead('side', 'muzzle', A.head('side'))
    muzzle = affinity.translate(muzzle, *-h)
    c = low[i]
    d = [-1, 0] if front else [1, 0]
    inner = Polygon([c+[0, .04], c+np.multiply(d, 1.2)+[0, -.30], c+np.multiply(d, 1.2)+[0, -1.0], c+[-.45*d[0], -.62], c+[-.45*d[0], .02]])
    skin = unary_union([skin, inner]).convex_hull.difference(Polygon(np.r_[lash, lash[::-1]+[0, 9]])).difference(muzzle).difference(box(*((c[0]-9, c[1]+.05, c[0], 9) if front else (c[0], c[1]+.05, c[0]+9, 9)))).buffer(-.06).buffer(.06)
    skin = max(each(skin.buffer(-.15).buffer(.15).union(skin.intersection(box(-99, -5.0, 99, 9)))), key=lambda v: v.area)
    tear = Polygon(L['tear'][:, PLANE[view]]).buffer(0)
    nook = unary_union([skin, tear, muzzle]).buffer(.2).buffer(-.2).difference(unary_union([tear, muzzle])).intersection(box(-99, -6.3, 99, -4.9))
    skin = unary_union([skin, nook]).buffer(.04).buffer(-.04).difference(muzzle).difference(Polygon(np.r_[lash, lash[::-1]+[0, 9]]))
    skin = max(each(skin), key=lambda v: v.area)
    s.fill(at(view, Polygon(L['lid'][:, PLANE[view]]).buffer(.04).intersection(Polygon(np.r_[lash, lash[::-1]+[0, 9]]).buffer(.02))), PALE)      # the open eye's skin does not reach above the line
    s.fill(at(view, skin), LID)
    s.line(at(view, edge(skin).difference(muzzle.buffer(.05))), SOFT, 1.6)
    v = t if front else 1-t                         # dark short hair above the line: broad over the inner half, gone before the outer corner
    s.fill(at(view, Polygon(np.r_[lash+np.c_[0*t, .34*np.sin(np.pi*np.clip(v/.82, 0, 1)**.75)**1.3], lash[::-1]]).buffer(0)), '#a9805f', .75)
    if shut < 1:
        gap = Polygon(np.r_[up, low[::-1]]).buffer(0)
        c = L['pupil'][0][PLANE[view]]
        s.fill(at(view, unary_union([gap.buffer(.13), brush(lash, .03+.07*lens)]).buffer(.12).buffer(-.12)), '#1f1a18')
        with s.inside(at(view, gap.buffer(-.01))):
            s.fill(at(view, gap), '#4a2f22')
            s.fill(at(view, affinity.scale(Point(c).buffer(.27), 1 if front else .55, 1)), '#120d0b')
            s.fill(at(view, affinity.scale(Point(c+[.13 if front else .05, 0]).buffer(.07), 1 if front else .6, 1)), 'white')
    s.fill(at(view, brush(lash, .03+.07*lens)), '#1f1a18')


def eyes(s, x, y, k):
    s.k = k/A.SIZE
    window = dict(front=(.35, 3.95, -6.0, -2.7), side=(10.9, 14.5, -6.0, -2.7))
    for i, (shut, name) in enumerate(((0, '睁开'), (.5, '半闭'), (1, '全闭'))):
        for j, view in enumerate(('front', 'side')):
            a, b, c, d = window[view]
            x0, y0 = x+i*2*(3.6*k+34)+j*(3.6*k+12), y
            sign = A.VIEWS[view][2]
            h, o = A.HEAD[PLANE[view]], A.PIVOT[PLANE[view]]
            left = o+(np.array([a if sign > 0 else b, d])+h-o)*A.SIZE
            s.view(view, x0-sign*left[0]*s.k, y0+left[1]*s.k)
            with s.head():
                frame = at(view, box(a, c, b, d))
            s.own = True
            with s.inside(frame):
                s.own = False
                with without('eye', 'ear'):
                    S.draw(s, view, True)
                with s.head():
                    eye(s, view, shut)
            s.own = True
            s.line(frame, GUIDE, 1.6)
            s.own = False
            s.text(x0+1.8*k, y0+3.3*k+34, f'{name} · {"正面" if view == "front" else "侧面"}', 24, anchor='middle', bold=True)


# ---------------------------------------------------------------- mouth
STEP = .025


@lru_cache(None)
def masks(view, angle, out=0.):
    R = LOOK[view]
    bx = (-9, 9, -13.4, -3) if view == 'front' else (2, 18, -13.4, -3)
    solids = M.build(angle, out)
    if view == 'side':                              # both sides of the mouth lie behind each other: its lining is not seen, only teeth and tongue
        for k in ('roof', 'floor', 'throat'):
            solids[k] = (*solids[k][:2], solids[k][2][:0])
    D, K, P, Q, B = M.look(solids, R, bx, STEP)
    if view == 'side':
        B = ~B                                      # the side view is drawn as a mirror image
        for i, k in enumerate(solids):              # of the upper row only the corner tooth reaches below the fur of the lip
            if k == 'roof' or k[:2] == 'up' and k not in ('upper', 'upC1', 'upC-1'):
                K[K == i] = -1
    return bx, list(solids), D, K, P, Q, B


# Rear edge of the white of the chin from the side, below the corner, with the mouth shut and wide open. x and z from HEAD.
REAR = np.array([[(10.2, -8.4), (9.95, -8.8), (9.78, -9.3), (9.62, -9.95), (9.5, -10.6)], [(9.72, -8.85), (9.38, -9.35), (9.08, -9.95), (8.9, -10.6), (8.85, -11.6)]])


def white_below(Q):
    """What is white of the muzzle with the chin, and of the cheek, by the place on the closed head."""
    a, b, c = Q[..., 0], Q[..., 1], Q[..., 2]
    mz = S.ahead('side', 'muzzle', A.head('side'))
    mz = unary_union([Polygon(np.array(h.exterior.coords)-A.HEAD[[0, 2]]) for h in each(mz)]).buffer(.05)
    chin = has(mz, a, c) & (c < -7.0)
    cheek = Polygon(L['cheek'][:, 1:]).buffer(0)
    beside = has(cheek, abs(b), c) & has(Polygon(L['cheek'][:, [0, 2]]).buffer(.25), a, c)
    lips = has(Polygon(L['muzzle'][:, 1:]).buffer(0), b, c) & (a > 11)
    return chin | lips, beside


def smooth_below(g, z, sigma=.16):
    """The outline of the opening, evened out below the upper lip."""
    q = max(each(g), key=lambda v: v.area).exterior
    p = np.array([q.interpolate(v).coords[0] for v in np.arange(0, q.length, .02)])
    v = gaussian_filter1d(p, sigma/.02, axis=0, mode='wrap')
    w = M.step((z-p[:, 1])/.25)[:, None]
    p = p+(v-p)*w
    g = Polygon(p).buffer(0)
    return g.union(affinity.scale(g, -1, 1, origin=(0, 0))).buffer(0)


def open_mouth(s, view, angle, out=0.):
    """The open mouth over the closed head; returns the line around the head below the mouth."""
    bx, names, D, K, P, Q, B = masks(view, angle, out)
    n, reach = {k: i for i, k in enumerate(names)}, out
    reg = lambda m, f=.03: at(view, region(m, bx[0], bx[2], STEP, f))
    skin = np.isin(K, [n['lower'], n['jaw']]) & ~B | np.isin(K, [n['lip'], n['web1'], n['web-1']])
    upper = (K == n['upper']) & ~B
    shut = masks(view, 0)
    was = shut[3] >= 0
    gone = was & (K < 0)
    if view == 'side':
        gone[:, :int((8.5-bx[0])/STEP)] = False      # behind the jaw the neck stays
    hole = (K >= 0) & ~skin & ~upper
    low = lower = reg(skin)
    moved = upper & (np.linalg.norm((P-Q)[..., PLANE[view]], axis=-1) > .012) & (Q[..., 0] < 13)         # the cheek that goes along with the corner
    full = lambda q: unary_union([Polygon(g.exterior) for g in each(q)])
    whole = [g for g in each(reg(hole, .02).buffer(-.05).buffer(.08)) if g.area > .12]
    if view == 'side':                              # what of the inside would come through the cheek stays under it
        cheeks = full(unary_union([lower, reg(moved), reg(K == n['upper'])]).buffer(.1).buffer(-.1))
        whole = [g for g in whole if g.intersection(cheeks).area < .6*g.area]
    whole = whole_cave = unary_union(whole) if view == 'front' else Polygon()         # from the side there is only air between the lips, teeth and tongue
    cave = whole
    if view == 'front':                             # the fur of the muzzle hangs over the corners
        e = A.HEAD[2]+bx[2]+(upper[:, int((1.5-bx[0])/STEP)].argmax()+.5)*STEP
        for g in (1, -1):
            cave = cave.difference(Polygon([(1.45*g, e+1.2), (1.45*g, e), (1.9*g, e-.03), (2.4*g, e-.16), (3.6*g, e-.6), (3.6*g, e+1.2)]))
        cave = max(each(cave.buffer(-.12)), key=lambda v: v.area).buffer(.12)
        funnel = cave.intersection(box(-9, 0, 9, e-.25))                    # from the corners to the front the skin is stretched: no dents
        cave = smooth_below(cave.union(funnel.convex_hull), e-.12)
    keep = unary_union([reg(gone, .02).buffer(.12).difference(reg(upper)), reg(hole).buffer(.05)])
    with s.head():
        h = box(*[v for v in (A.HEAD[PLANE[view]][0]-30, 0, A.HEAD[PLANE[view]][0]+30, 60)]).difference(keep)
    s.own = True
    with s.inside(h):
        s.own = False
        S.SHUT = False
        with alone(view == 'front'):
            S.draw(s, view, True)
        S.SHUT = True
        s.out = [o for o in s.out if 'id="fade"' not in o]
    s.own = True
    chin, cheek = white_below(Q)
    chin = chin & ((Q[..., 0] > 11.4) | (M.above(np.nan_to_num(Q.reshape(-1, 3), nan=-99)).reshape(K.shape) < -.45) | upper)
    low = low.buffer(.04).difference(cave)          # no gap to the head above
    low = unary_union([low, whole.difference(cave).buffer(.04)]).difference(cave)
    whole, low = low, unary_union([low, reg(moved).buffer(.14 if view == 'side' else .04)]).buffer(.03).buffer(-.03).difference(cave)
    if view == 'front':
        whole, low = [unary_union([v, v.buffer(.5).buffer(-.5).difference(reg(upper))]).difference(cave) for v in (whole, low)]
        g = unary_union([low, cave]).buffer(.02)
        g = g.union(smooth_below(g, e-1.1, .4)).buffer(-.02) if len(each(g)) == 1 else g
        g = smooth_below(g, e-1.1, .4)
        low = unary_union([low.intersection(box(-9, e-1.1, 9, 60)), g.difference(reg(upper))]).difference(cave).intersection(g)
        whole = low.intersection(whole.buffer(.6))
    if view == 'side':                              # edge of the upper lip, corner and edge of the lower lip are one smooth line
        put = lambda q: np.asarray(q)[:, [0, 2]]+A.HEAD[[0, 2]]
        col = upper.any(0)
        q = np.c_[bx[0]+(np.flatnonzero(col)+.5)*STEP, 0*np.flatnonzero(col), bx[2]+(upper.argmax(0)[col]+.5)*STEP]         # lowest point of the upper side at each place along the head
        q = q[(q[:, 0] > M.corner(angle)[0]-.4) & (q[:, 0] < 14.25)]
        q[:, 2] = gaussian_filter1d(q[:, 2], 5, mode='nearest')
        c, k = M.corner(angle), angle/M.FULL
        u, t = np.linspace(0, 1, 24)[:, None], np.linspace(0, 1, 60)
        top = lambda x: np.array([x, 0, np.interp(x, q[:, 0], q[:, 2])])
        x1 = c[0]+.25+.6*k
        a, m, e = top(x1), top(c[0]+.02), c*[1, 0, 1]
        arc = a*(1-u)**2+2*u*(1-u)*m+e*u*u
        lower_lip = M.lip_curve(angle, t)
        mouth_line = put(np.r_[arc, lower_lip[1:]])
        far = A.HEAD[[0, 2]]+[20, 0]
        above_lip = Polygon(np.r_[put(q), [[put(q)[-1, 0], 60], [put(q)[0, 0], 60]]]).buffer(0)
        gape = Polygon(np.r_[mouth_line, [[far[0], mouth_line[-1, 1]], [far[0], mouth_line[0, 1]]]]).buffer(0)
        web = Polygon(np.r_[mouth_line[:40], put([top(v) for v in np.linspace(c[0]-.3, x1, 12)])]).buffer(0).difference(gape)
        web = unary_union([web, box(*(A.HEAD[[0, 2]]+[c[0]-.6, c[2]-.9]), *(A.HEAD[[0, 2]]+[c[0]+.9, c[2]+.05])).difference(gape)])
        whole, low = [full(unary_union([v, web]).buffer(.05).buffer(-.05)).difference(gape) for v in (whole, unary_union([low, reg(hole)]))]
        front = Point(mouth_line[-1])
        tip = unary_union([g.buffer(.02) for g in each(low.difference(low.buffer(-.2).buffer(.2))) if g.distance(front) < .5 and g.area > .003])        # the front of the chin is blunt
        whole, low = whole.difference(tip), low.difference(tip)
    s.fill(low, PALE)
    nape = curve(S.NAPE[:, [0, 2]], 80)-A.HEAD[[0, 2]]              # border of the dark throat: pushed back by the jaw, the more the lower
    w = M.step((CORNER_Z-nape[:, 1])/3.4)*M.step((nape[:, 0]-2)/7)
    nape = Polygon(np.r_[M._each(np.c_[nape[:, 0], 0*w, nape[:, 1]], .8*angle*w)[:, [0, 2]], [(20, -12.8), (20, 9)]]).buffer(0)
    if view == 'side':
        s.fill(low.buffer(.02).difference(at(view, nape)), DARK)
    else:
        g = reg(skin & ~has(nape, P[..., 0], P[..., 2]) & (P[..., 2] < -8.6) & (abs(P[..., 1]) < 3), .05)
        s.fill(unary_union([h for h in each(g.buffer(-.04)) if h.area > .1]).buffer(.09).intersection(low), DARK)
    every = skin | upper                            # marks are found on the whole face and then cut, so that they run on across the seam
    tear = upper & has(Polygon(L['tear'][:, 1:]).buffer(0), abs(Q[..., 1]), Q[..., 2]) & (Q[..., 0] > 9) & ~chin & ~cheek
    for m, colour in ((tear, TEAR), (chin, WHITE), (cheek, WHITE)):
        g = unary_union([q for q in each(reg(every & m, .06)) if q.area > .15])
        if view == 'side' and m is cheek:
            g = g.buffer(-.3).buffer(.3)
        if view == 'side' and m is tear:
            g = g.buffer(.25).buffer(-.5).buffer(.25)
        if view == 'side' and m is chin:
            # Behind the corner of the mouth there is no white: the white of the chin begins in the corner and its rear edge runs down from there, close behind the lip.
            back_ = REAR[0]+(REAR[1]-REAR[0])*k
            back_ = curve(np.r_[[c[[0, 2]]+[-.02, 0]], back_]+A.HEAD[[0, 2]], 80)
            behind = Polygon(np.r_[back_, [[0, 0], [0, 60], [back_[0, 0], 60]]]).buffer(0)
            ahead_ = Polygon(np.r_[back_, [[99, back_[-1, 1]]], [[99, mouth_line[-1, 1]]], mouth_line[22:][::-1]]).buffer(0)
            g = g.buffer(.3).buffer(-.6).buffer(.3).difference(behind).union(low.intersection(ahead_)).buffer(.02).buffer(-.02)
        if m is chin:
            chin_white = g
        s.fill(g.intersection(low.buffer(.02)), colour, 1)
        s.line(edge(g).intersection(low).difference(edge(unary_union([low, reg(upper)]).buffer(.03).buffer(-.03)).buffer(.06)), SOFT, 1.7)
    low = whole
    k_open = angle/M.FULL if view == 'front' else 0             # seen from the front the patch gets shorter as the jaw goes down
    depth = -M.above(np.nan_to_num(Q.reshape(-1, 3), nan=-99)).reshape(K.shape)
    if view == 'front':                             # bare black edge of the lower lip: broad in the middle, thin at the corner
        q = np.array(max(each(cave), key=lambda v: v.area).exterior.segmentize(.03).coords)
        half = abs(q[:, 0]).max()
        q = q[q[:, 1] <= q[abs(q[:, 0]) > half-.02, 1].mean()]
        lip = unary_union([Point(v).buffer(.04+.12*M.step((1-abs(v[0])/half)/.75)) for v in q]).difference(cave)
        band = unary_union([Point(v).buffer(.05+.47*M.step((1-abs(v[0])/half)/.42)) for v in q])          # white fur of the chin beside the lip: half a centimetre in front, nothing at the corners, as in the yawn of Beiguo
        muzzle = S.muzzle_front()[0]
        was_ = low
        low = unary_union([low, lip, band.intersection(box(-9, 0, 9, e-.3))]).difference(cave)
        low = low.union(unary_union([low, cave]).buffer(.7).buffer(-.7).intersection(box(-9, 0, 9, e-.5))).difference(cave)
        s.fill(low.difference(was_).buffer(-.02).buffer(.04).intersection(low), WHITE)
        low = whole = unary_union([h for h in each(low) if h.area > .2])
        side = band.difference(cave)
        s.fill(side, WHITE)
        stays = muzzle.intersection(unary_union([box(1.2*min(g, 9*g), e-.4, 1.2*max(g, 9*g), e+1.15) for g in (1, -1)])).difference(cave)          # the white of the muzzle itself does not go along with the corner
        s.fill(stays, WHITE)
        m_ = np.array(max(each(muzzle), key=lambda v: v.area).exterior.segmentize(.02).coords)-[0, A.HEAD[2]]
        m_ = m_[(m_[:, 0] > 2.) & (m_[:, 1] < -6)]
        side_ = [m_[np.argmin(abs(m_[:, 1]-z_))] for z_ in (-6.75, -6.95, -7.15)]
        end_ = np.array([half-.02, q[abs(q[:, 0]) > half-.02, 1].mean()-A.HEAD[2]])
        side_ = curve(np.r_[side_, [side_[-1]+(end_-side_[-1])*[.12, .45], side_[-1]+(end_-side_[-1])*[.48, .82], end_]], 60)+[0, A.HEAD[2]]          # from the widest place of the muzzle round into the corner
        for g in (1, -1):
            cap = Polygon(np.r_[side_, [[1.2, side_[-1, 1]], [1.2, side_[0, 1]]]]*[g, 1]).buffer(0).difference(cave)
            s.fill(cap, WHITE)
            over = box(*sorted((1.8*g, 4.2*g))[:1], side_[-1, 1]-.05, sorted((1.8*g, 4.2*g))[1], side_[0, 1]).difference(Polygon(np.r_[side_, [[0, side_[-1, 1]], [0, side_[0, 1]]]]*[g, 1]).buffer(.0)).intersection(muzzle.buffer(.05))
            s.fill(over.intersection(box(-9, 0, 9, A.HEAD[2]-7.2)), PALE)
            s.line(side_*[g, 1], SOFT, 1.7)
        jaw_ = unary_union([side, chin_white.difference(cave)]).buffer(.08).buffer(-.16).buffer(.08)
        s.line(unary_union([h for h in each(edge(jaw_).intersection(low.buffer(-.03)).difference(unary_union([cave.buffer(.035), muzzle]))) if h.length > .25]), SOFT, 1.7)
    if view == 'side':                              # the white of the upper lip ends in the corner, in a point
        mz_ = unary_union(each(S.ahead('side', 'muzzle', A.head('side'))))
        end = curve(np.r_[[(12.16, -6.23), (11.96, -6.62), (11.73, -6.98)], c[[0, 2]]+[(1.36, 1.02), (.86, .62), (.38, .34), (-.02, .06)]]+A.HEAD[[0, 2]], 80)          # it leaves the edge of the muzzle without a bend
        strip = Polygon(np.r_[end, mouth_line[:23][::-1], [[mouth_line[0, 0]+1.5, mouth_line[0, 1]], [mouth_line[0, 0]+1.5, end[0, 1]]]]).buffer(0).difference(gape).intersection(unary_union([low, reg(upper), web]).buffer(.03))
        k_ = np.argmin(abs(end[:, 0]-A.HEAD[0]-11.22))+1
        s.fill(Polygon(np.r_[end[2:k_], (end[2:k_]-[.34, 0])[::-1]]).buffer(0), TEAR)          # the band below the eye reaches the white
        s.fill(strip, WHITE)
        s.line(LineString(end).difference(gape.buffer(.03)), SOFT, 1.7)
        w = .16*M.step(t/.4)*k**.3
        out = np.gradient(mouth_line[23:], axis=0)
        out = np.c_[out[:, 1], -out[:, 0]]/np.linalg.norm(out, axis=1)[:, None]
        out_dir = out
        lip = Polygon(np.r_[mouth_line[23:], (mouth_line[23:]+out*w[:, None])[::-1]]).buffer(0).buffer(.01)
    for w, d, o in S.PATCH:         # below its middle a patch of black fur, fading into the white
        g = reg(skin & (Q[..., 0] > 11.9) & (depth < d*(1-.4*k_open)*(1-(abs(Q[..., 1])/w)**2.)) & (depth > -.1), .05)
        s.fill(unary_union([h for h in each(g) if h.area > .12 and (view == 'front' or h.distance(lip) < .25)]).intersection(low), LIP, o)
    s.fill(lip.intersection(low), LIP)
    under = skin & chin & (Q[..., 2] < -9.0) & (abs(Q[..., 1]) < 1.1) & (Q[..., 0] < 12.4)      # black fur of the throat between the white sides
    if view == 'front' and under.any():
        s.fill(unary_union([g for g in each(reg(under)) if g.area > .4]), BLACK)
    # inside of the mouth
    s.fill(cave, LINING)
    solid = lambda *k: reg(np.isin(K, [n[i] for i in k]) & hole, .01).intersection(cave) if view == 'front' else reg(np.isin(K, [n[i] for i in k]) & hole, .01).difference(cheeks)
    s.fill(solid('roof', 'floor'), GUM)
    s.fill(unary_union([g for g in each(solid('throat')) if g.area > .25]), DEEP)
    if view == 'side':                              # the soft lip hangs away from the jaw: its pink inner side and the gum show above its edge
        lick = Polygon()
        for v_, _, f_ in [q_ for n_, q_ in M.build(angle, reach).items() if n_[:6] == 'tongue']:
            v_ = v_[:, [0, 2]]+A.HEAD[[0, 2]]
            lick = lick.union(unary_union([g_ for g_ in map(Polygon, v_[f_]) if g_.area > 1e-7]).buffer(.012))
        lick = lick.buffer(.12).buffer(-.24).buffer(.12).intersection(gape.union(box(mouth_line[-1, 0]+.03, 0, 99, mouth_line[-1, 1]+.02)).buffer(.1).buffer(-.1)).buffer(.08).buffer(-.16).buffer(.08).difference(above_lip)
        lick = unary_union([g for g in each(lick) if g.area > .3]) if reach else Polygon()
        s.fill(lick, TONGUE); s.line(cut(edge(lick), None, LineString(mouth_line).buffer(.02)), '#8f5566', 1.8)
        w = (.10+.34*np.sin(np.pi*np.clip(t*.86+.1, 0, 1))**.8)*k**.5*M.step((.95-t)/.2)*M.step((t+.02)/.14)
        inner_ = mouth_line[23:]-out_dir*w[:, None]
        put2 = lambda q_: M.turn(q_, angle)[:, [0, 2]]+A.HEAD[[0, 2]]
        feet = curve(np.array([put2(M.tooth(n_, *m_, False, 1)[0])[:17].mean(0) for n_, *m_ in M.LOWER if n_ != 'C']), 60)          # line on which the crowns stand in the gum
        run = LineString(mouth_line[23:])
        down = np.array([run.interpolate(run.project(Point(q_))).coords[0] for q_ in feet])
        gum = Polygon(np.r_[mouth_line[23:], inner_[::-1]]).buffer(0)
        gum = unary_union([gum, *[Polygon([a_, b_, c_, d_]).convex_hull for a_, b_, c_, d_ in zip(feet, feet[1:], down[1:], down)]])
        gum = gum.buffer(.2).buffer(-.26).buffer(.06).intersection(gape).difference(above_lip)
        t = lick
        s.fill(gum, GUM); s.line(cut(edge(gum), None, LineString(mouth_line).buffer(.05)), '#b07a76', 1.6)
    if view == 'front':
        t = solid('tongue0', 'tongue1', 'tongue2')
        s.fill(t, TONGUE)
    ahead = P[..., 0] if view == 'front' else np.full(K.shape, 99.)
    for v in np.linspace(12, 8.2, 36):               # darker with the depth
        g = reg(hole & (ahead < v) & (K != n['throat']), .04)
        if not g.is_empty:
            s.fill(g.intersection(cave), DEEP, .0115 if v > 10.4 else .023)
    if view == 'front':
        s.line(t.buffer(-.01), '#8f5566', 1.8)
        q = M.build(angle, out)['tongue0'][0].reshape(-1, 21, 3)[:, 10]
        q = LineString(q[2:-2, [1, 2]]+A.HEAD[[1, 2]]).intersection(t.buffer(-.1))
        s.line(q, '#a4687a', 2.2)
    teeth = Polygon()
    if view == 'side':                              # each crown keeps its own outline: lips and gum hide only what lies behind them
        for row, a_ in ((M.LOWER, angle), (M.UPPER, 0)):
            for n_, *m_ in row[::-1]:
                v_, f_ = M.tooth(n_, *m_, not a_, 1)
                v_ = (M.turn(v_, a_) if a_ else v_)[:, [0, 2]]+A.HEAD[[0, 2]]
                g = unary_union([g_ for g_ in map(Polygon, v_[f_]) if g_.area > 1e-7]).buffer(.012).intersection(gape).difference(above_lip)
                if g.area > .02:
                    teeth = teeth.union(g.buffer(.05))
                    s.fill(g, TOOTH); s.line(g, '#6b5a50', 1.3)
    for k in names if view == 'front' else ():
        if k[:2] in ('up', 'lo') and k not in ('upper', 'lower'):
            g = reg((K == n[k]) & hole, .01).intersection(cave)
            if g.area > .004:
                deep = np.clip((12.4-np.nanmean(P[K == n[k]][:, 0]))/10, 0, .3)
                teeth = teeth.union(g.buffer(.05))
                s.fill(g, TOOTH); s.fill(g, '#5a3a36', deep)
                s.line(g, '#6b5a50', 1.3)
    # lips
    long = lambda q: unary_union([g for g in each(q) if g.length > .5])
    s.line(cut(edge(cave), low.buffer(.08), None), '#5a4640', 2.6)
    if view == 'front':
        q = np.array(max(each(cave), key=lambda v: v.area).exterior.segmentize(.03).coords)
        half = abs(q[:, 0]).max()
        z = q[abs(q[:, 0]) > half-.02, 1].mean()
        q = q[(q[:, 1] > z)]
        s.line(curve(q[np.argsort(q[:, 0])][::4], 200), INK, 3.2)
        g = cave.bounds[3]
        s.line([(0, A.HEAD[2]-8.05), (0, g)], INK, 2.6) if g < A.HEAD[2]-8.05 else None
    if view == 'side':                              # edge of the upper lip against the open air
        fore = at(view, box((M.CORNER+M.SLIDE*angle/M.FULL)[0]-.05, -20, 20, 20))
        if not web.is_empty:
            fore = box(A.HEAD[0]+14.2, 0, 99, 99)
        s.line(long(cut(edge(reg(upper)).intersection(fore), unary_union([reg(gone).buffer(.08), cave.buffer(.12)]), unary_union([lower.buffer(.05), web.buffer(.01)]))), INK, 2.8)
    rim = long(cut(edge(unary_union([low, cave])), None, reg(upper).buffer(.03)))
    if view == 'side':
        for a, b, d in ((11.95, 13.4, .1), (10.7, 11.85, -.11), (12.75, 13.4, -.11)):            # nothing else beside the line of the upper lip
            v = q[(q[:, 0] > a) & (q[:, 0] < b)]
            s.line(LineString(put(v+[0, 0, d])).difference(unary_union([teeth, t.buffer(.08)])), WHITE, 8)
        s.line(put(q[q[:, 0] >= mouth_line[0, 0]-A.HEAD[0]]), INK, 2.8)
        s.line(LineString(mouth_line).intersection(unary_union([low, reg(upper)]).buffer(.03)).difference(t), INK, 2.8)
        rim = long(cut(rim, None, LineString(mouth_line).buffer(.12)))
        inner = S.of_head(S.shapes(view), view)['body'].buffer(-.12).intersection(at(view, box(-60, -60, 8, 60)))
        rim = long(cut(rim, None, unary_union([inner, t.buffer(-.01)])))
    s.line(rim, INK, 2.6)
    fur = cut(edge(low), None if view == 'front' else rim.buffer(.02), unary_union([reg(upper).buffer(.07), cave.buffer(.35 if view == 'front' else .28)]))
    line = M.follow(M.rim(), angle)
    line = line[(line[:, 1] > 0) | (view == 'front')][:, PLANE[view]]+A.HEAD[PLANE[view]]
    lips = unary_union([lip.buffer(.3), LineString(line).buffer(.35)])
    if view == 'side':
        lips = unary_union([lips, web.buffer(.4)])
    fur = cut(fur, None, lips)
    if view == 'side':
        fur = cut(fur, None, unary_union([inner, t.buffer(.05)]))
    if view == 'front':
        fur = cut(fur, None, box(-.8, 0, .8, 60))
    fur = unary_union([g for g in each(fur) if g.length > .8])
    s.hair(fur, (lambda q: (float(np.clip(q[0]*.5, -.6, .6)), -.9)) if view == 'front' else (lambda q: (-.8, -.6)), .7, .25, .2, INK, 1.2, unary_union([low, cave]))
    if view == 'side':
        body = S.of_head(S.shapes(view), view)['body']          # the skin of the throat is one line, without a notch behind the jaw
        both = unary_union([low, body]).buffer(.02)
        g = both.buffer(1.4).buffer(-1.4).difference(both).intersection(at(view, box(1, -13, 9, -8.6)))
        g = unary_union([h for h in each(g) if h.area > .1])
        if not g.is_empty:
            s.fill(g.buffer(.35).intersection(unary_union([both, g.buffer(.06)])).intersection(at(view, box(1, -13, 7.6, -8.6))).union(g.buffer(.06)), DARK)
            e = unary_union([h for h in each(cut(edge(g), None, both.buffer(.03))) if h.length > .6])
            s.line(e, INK, 2.6); s.hair(e, lambda q: (-.8, -.6), .7, .25, .2, INK, 1.2, both)
    s.own = False
    return low, cave


def mouths(s, x, y, k):
    s.k = k/A.SIZE
    for i, (angle, name) in enumerate(((M.HALF, '半开'), (M.FULL, '全开（打哈欠）'))):
        for j, view in enumerate(('front', 'side')):
            c = x+(2*i+j)*18.7*k+(0 if view == 'front' else .4*k)
            o = A.PIVOT[PLANE[view]]
            mid = np.array([0, A.HEAD[2]-4.5]) if view == 'front' else np.array([A.HEAD[0]+7.4, A.HEAD[2]-4.5])
            g = o+(mid-o)*A.SIZE
            sign = A.VIEWS[view][2]
            s.view(view, c-sign*g[0]*s.k, y+g[1]*s.k)
            s.own = True
            win = at(view, box(-8.9, -13.2, 8.9, 4.4) if view == 'front' else box(-1.3, -13.2, 16., 4.4))
            with s.inside(win):
                s.own = False
                open_mouth(s, view, angle)
            s.own = True
            if view == 'side':
                j0 = M.JOINT[[0, 2]]+A.HEAD[[0, 2]]
                tip = lambda a: M.turn(np.array([13.2, 0, -8.4]), a)[[0, 2]]+A.HEAD[[0, 2]]
                s.line([j0, tip(0)], RED, 2, '10 7'); s.line([j0, tip(angle)], RED, 2, '10 7')
                s.line([(M.turn(np.array([13.6, 0, -8.6]), a))[[0, 2]]+A.HEAD[[0, 2]] for a in np.linspace(0, angle, 30)], RED, 2.2)
                s.dot(j0, 9, RED)
                e = s.px(M.turn(np.array([14.0, 0, -8.6]), angle*.55)[[0, 2]]+A.HEAD[[0, 2]])[0]
                s.text(e[0]-12, e[1]+8, f'{angle}°', 28, RED, 'end', True, halo=True)
                e = s.px(j0)[0]
                s.text(e[0]+16, e[1]-14, '下颌转轴', 23, RED, halo=True)
            s.own = False
            if view == 'side':
                fade(s, c+6.2*k, y-9*k, 2.6*k, 19*k)
            s.text(c, y+9.6*k+36, f'{name} · {"正面" if view == "front" else "侧面"}', 26, anchor='middle', bold=True)


def fade(s, x, y, w, h, way='right'):
    """Lets a cut edge run out into the paper."""
    Face.clips += 1
    a, b, c, d = dict(right=(0, 0, 1, 0), up=(0, 1, 0, 0), down=(0, 0, 0, 1))[way]
    s.out.append(f'<linearGradient id="g{Face.clips}" x1="{a}" y1="{b}" x2="{c}" y2="{d}"><stop offset="0" stop-color="#fdfcf9" stop-opacity="0"/><stop offset=".85" stop-color="#fdfcf9"/></linearGradient><rect x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" fill="url(#g{Face.clips})"/>')


# ---------------------------------------------------------------- the cut through the middle
def section(s, x, y, k, angle, named):
    s.k = k/A.SIZE
    c = A.HEAD[[0, 2]]
    g = A.PIVOT[[0, 2]]+(c+[10.5, -8.5]-A.PIVOT[[0, 2]])*A.SIZE
    s.view('side', x+g[0]*s.k, y+g[1]*s.k)
    s.own = True
    m = {n: v+c for n, v in M.middle(angle).items()}
    win = box(*(c+[4.6, -14.2]), *(c+[16, -2.9]))
    palate, tongue = curve(m['palate'], 60), curve(m['tongue'][::2], 80)
    soft = curve(m['soft'], 30)
    floor = curve(m['floor'], 40)
    throat = c+[(6.6, -6.35), (5.8, -6.5), (4.4, -6.9)]
    with s.inside(win):
        roof = np.r_[palate, soft[1:]]
        upper = Polygon(np.r_[m['up'], roof, throat, [c+[0, -7.4], c+[-2, -5]]]).buffer(0)
        back = np.r_[[tongue[0]], [c+[4.4, -7.9]]]
        lower = Polygon(np.r_[m['under'], floor[::-1], tongue[::-1], back]).buffer(0)
        cave = Polygon(np.r_[roof, throat, back[::-1], tongue, floor]).buffer(0)
        cave = cave.difference(unary_union([upper, lower]))
        s.fill(upper, '#f2dfcb'); s.fill(lower, '#f2dfcb')
        s.fill(cave, '#c98d8b')
        for v in np.linspace(10.2, 5.2, 40):
            s.fill(cave.intersection(box(c[0]-5, 0, c[0]+v, 60)), DEEP, .02)
        teeth = []
        for row, up, a in ((M.UPPER, True, 0), (M.LOWER, False, angle)):        # the teeth of the left side, behind the cut
            for n, *q in row:
                v, f = M.tooth(n, *q, up, 1)
                v = (M.turn(v, a) if a else v)[:, [0, 2]]+c
                h = unary_union([Polygon(v[i]) for i in f if Polygon(v[i]).area > 1e-6]).buffer(.01)
                teeth.append(h)
                s.fill(h, TOOTH, 1 if n[0] in 'IC' else .72); s.line(h, '#6b5a50', 1.5)
        s.fill(lower, '#f2dfcb'); s.fill(upper, '#f2dfcb')
        root_ = M.lay([(11.7, 0, -8.35), (10.6, 0, -8.72), (9.2, 0, -8.75), (7.8, 0, -8.35), (6.7, 0, -7.85)], angle)[:, [0, 2]]+c      # where the tongue is grown to the floor of the mouth
        t = Polygon(np.r_[tongue, curve(np.r_[tongue[-1:], root_, tongue[:1]], 60)]).buffer(0).intersection(lower)
        k_ = floor[:, 0].searchsorted(tongue[-1, 0]) if floor[0, 0] < floor[-1, 0] else 20
        s.fill(Polygon(np.r_[[floor[0]], floor[1:max(k_, 2)], tongue[-1:], [tongue[-12]]]).convex_hull.intersection(lower), '#c98d8b')      # the groove under the tip of the tongue
        s.fill(t, TONGUE); s.line(t, '#8f5566', 1.6)
        for h in teeth:                             # what stands behind the cut flesh
            s.line(edge(h).intersection(unary_union([upper, lower])), '#8d7264', 1.2, '4 4')
        s.line(m['up'], INK, 2.6); s.line(m['under'], INK, 2.6)
        s.line(palate, '#7c4a47', 2.6); s.line(soft, '#7c4a47', 2.6); s.line(np.r_[soft[-1:], throat], '#7c4a47', 2.2)
        s.line(tongue, '#8f5566', 2.4); s.line(back, '#8f5566', 2.2); s.line(floor, '#7c4a47', 2.2)
    s.own = False
    fade(s, x+4.2*k, y-6*k, 1.9*k, 12*k)
    fade(s, x-6.2*k, y-5.7*k, 12.6*k, 1.3*k, 'up')
    s.own = True
    j = M.JOINT[[0, 2]]+c
    s.dot(j, 9, RED)
    P = lambda p: s.px(np.asarray(p, float))[0]
    tag = lambda n, p, dx, dy, colour=INK, anchor='middle': (s.raw(*P(p), P(p)[0]+dx, P(p)[1]+dy, SOFT, 1.4, ''), s.text(P(p)[0]+dx+(6 if anchor == 'start' else -6 if anchor == 'end' else 0), P(p)[1]+dy+(8 if anchor != 'middle' else -8 if dy < 0 else 26), n, 23, colour, anchor, halo=True))
    lo = lambda a, z: M.turn(np.array([a, 0, z]), angle)[[0, 2]]+c
    s.text(P(j)[0]-14, P(j)[1]+34, '下颌转轴', 23, RED, 'end', halo=True)
    if named:
        tag('硬腭', palate[34], -10, -110); tag('软腭', soft[18], 70, -90)
        q = P(M.turn(np.array([10.4, 0, -8.75]), angle)[[0, 2]]+c)
        s.text(q[0], q[1]+8, '舌头', 23, INK, 'middle')
        tag('舌根', tongue[6]-[0, .15], -30, 130)
        a, b = c+[13.2, M.bite(13.2)], lo(13.06, M.bite(13.06))
        gape = np.linalg.norm(a-b)*A.SIZE
        s.line([a, b], RED, 2.4)
        s.text(P((a+b)/2+[1.55, 0])[0]-14, P((a+b)/2)[1]+8, f'门牙间 {gape:.1f}', 24, RED, 'end', True, halo=True)
        a, b = c+[13.2, -8.12], c+[6.6, -6.35]
        s.line([[a[0], c[1]-3.6], [b[0], c[1]-3.6]], RED, 2.4)
        for q in (a, b):
            s.line([[q[0], c[1]-3.4], q], RED, 1.4, '6 6')
        s.text(P([(a[0]+b[0])/2, 0])[0], P([0, c[1]-3.6])[1]-12, f'门牙到喉咙口 {(a[0]-b[0])*A.SIZE:.1f}（估计）', 24, RED, 'middle', True, halo=True)
    s.own = False


# ---------------------------------------------------------------- teeth
def arch(s, x, y, k, row, up):
    """One row of teeth from its biting side, nose up."""
    q = lambda p: np.c_[x+np.atleast_2d(p)[:, 1]*k, y-(np.atleast_2d(p)[:, 0]-10.7)*k]
    path = lambda p: 'M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q(p))+'Z'
    put = lambda p, colour, line, w=1.5, o=1: s.out.append(f'<path d="{path(p)}" fill="{colour}" fill-opacity="{o}" stroke="{line}" stroke-width="{w}" stroke-linejoin="round"/>')
    out = np.array([(a+(.32 if n[0] == 'I' else 0), b+(0 if n[0] == 'I' else e+.17)) for n, a, b, d, e, h in row])
    inn = np.array([(a-(.32 if n[0] == 'I' else .1), max(b-e-.17, 0) if n[0] != 'I' else b*.6) for n, a, b, d, e, h in row])
    out, inn = np.r_[[(out[0, 0], 0)], out, [(out[-1, 0]-.55, out[-1, 1]-.1)]], np.r_[[(inn[0, 0]-.05, 0)], inn[2:], [(inn[-1, 0]-.45, inn[-1, 1])]]
    o = curve(out, 60); i = curve(inn, 60)
    whole = np.r_[o, (o*[1, -1])[::-1]]
    hollow = np.r_[i, (i*[1, -1])[::-1]]
    put(whole, GUM, '#7c4a47', 2)
    if up:
        put(hollow, '#e3b3ad', '#b07a76', 1.4)
        for a in np.arange(12.3, 9.6, -.38):         # ridges of the palate
            w = np.interp(a, i[::-1, 0], i[::-1, 1])*.86
            for g in (1, -1):
                p = curve([(a+.05, .08*g), (a+.1, w*.5*g), (a-.08, w*g)], 14)
                s.out.append('<path d="M'+'L'.join(f'{u:.1f} {v:.1f}' for u, v in q(p))+'" fill="none" stroke="#c08a86" stroke-width="2" stroke-linecap="round"/>')
    else:
        put(hollow, '#c98d8b', '#b07a76', 1.4)
        v = M.tongue()[0][0].reshape(-1, 21, 3)
        w = np.r_[v[:, 0, :2], v[::-1, -1, :2]]
        put(w[w[:, 0] > 8.6], TONGUE, '#8f5566', 2)
        s.out.append('<path d="M'+'L'.join(f'{u:.1f} {v_:.1f}' for u, v_ in q(v[2:-3, 10, :2]))+'" fill="none" stroke="#a4687a" stroke-width="2.4"/>')
    t = np.linspace(0, 2*np.pi, 40)
    for n, a, b, d, e, h in row:
        for g in (1, -1):
            f = 4 if n[0] in 'PM' and n != 'P2' else 2.4
            p = np.c_[a+d*np.sign(np.cos(t))*abs(np.cos(t))**(2/f), g*b+e*np.sign(np.sin(t))*abs(np.sin(t))**(2/f)]
            put(p, TOOTH, '#6b5a50', 1.8)
            if n == 'C':
                u = np.array([a-(.28 if up else -.06), g*(b+(0 if up else .07))])
                put(np.c_[u[0]+.05*np.cos(t), u[1]+.05*np.sin(t)], '#6b5a50', '#6b5a50')
            elif n[0] in 'PM':
                cusps = {'P2': [(0, 0)], 'P3': [(.3, .35), (-.35, .35), (0, -.4)] if up else [(.1, 0), (-.5, 0)], 'P4': [(.45, .5), (-.1, .5), (-.6, .45), (.25, -.45), (-.4, -.45)] if up else [(.5, .2), (0, .3), (-.5, .25), (0, -.4)]}.get(n, [(.5, .55), (-.4, .55), (.5, -.05), (-.4, -.05), (.45, -.6), (-.35, -.6)] if up else [(.65, .4), (.1, .45), (-.5, .4), (.6, -.4), (.05, -.45), (-.5, -.4)])
                for u, v in cusps:
                    put(np.c_[a+d*u+.075*np.cos(t), g*(b+e*v)+.075*np.sin(t)], '#efe2cd', '#a08d7e', 1.2)
    name = {'I': '门牙 3', 'C': '犬牙 1', 'P': '前臼齿 3', 'M': '臼齿 2'}
    for z in 'ICPM':
        m = [r for r in row if r[0][0] == z]
        a, b = np.mean([r[1] for r in m]), max(r[2]+r[4] for r in m)
        u, v = q((a, b+.08))[0]
        w = x+2.62*k
        s.raw(u, v, w, v+(-14 if z == 'I' else 0), SOFT, 1.3, '')
        s.text(w+8, v+(-6 if z == 'I' else 8), name[z], 23)
    c = next(r for r in row if r[0] == 'C')
    b = c[2]+(0 if up else .07)
    u, v = q([(c[1]-(.28 if up else -.06), -b), (c[1]-(.28 if up else -.06), b)])
    top = q((14.05, 0))[0, 1]
    s.raw(u[0], top, v[0], top, RED, 2.4, '')
    for w in (u, v):
        s.raw(w[0], top-8, w[0], w[1], RED, 1.4, '6 6')
    s.text(x, top-14, f'犬牙尖间距 {2*b*A.SIZE:.1f}', 24, RED, 'middle', True)
    a, b = row[0][1]+.13, row[-1][1]-row[-1][3]
    w = x-2.75*k
    s.raw(w, q((a, 0))[0, 1], w, q((b, 0))[0, 1], RED, 2.4, '')
    for z in (a, b):
        s.raw(w-8, q((z, 0))[0, 1], w+60, q((z, 0))[0, 1], RED, 1.4, '6 6')
    s.text(w-12, q(((a+b)/2, 0))[0, 1]+8, f'{(a-b)*A.SIZE:.1f}', 24, RED, 'end', True)


def tongue_out(s, x, y, k):
    s.k = k/A.SIZE
    o = A.PIVOT[[0, 2]]
    g = o+(A.HEAD[[0, 2]]+[11.6, -7]-o)*A.SIZE
    s.view('side', x+g[0]*s.k, y+g[1]*s.k)
    s.own = True
    with s.inside(at('side', box(7.4, -11.3, 16.4, -2.7))):
        s.own = False
        open_mouth(s, 'side', 8, 1.9)
    s.own = False
    fade(s, x+2.4*k, y-5*k, 2.2*k, 10*k)
    fade(s, x-5*k, y-4.6*k, 10*k, 1.5*k, 'up')


# ---------------------------------------------------------------- the lower lip in section
FRONTAL, LATERAL, GROUND = '#2f6f9f', '#4d8a57', '#e6dfd2'


def shoulder(y, half):
    """Width of the white fur that lies level beside the lip, by the distance from the middle: half a centimetre in front, nothing in the corner. The front view uses the same rule."""
    return .05+.47*M.step((1-np.abs(y)/half)/.42)


def lip_sections(s, x, y):
    """The lower jaw wide open, turned back level: from above, then cut in the middle, beside the corner tooth and near the corner of the mouth."""
    rim = M.rim(); rim = rim[len(rim)//2:]
    level = lambda p: M.turn(p, -M.FULL)
    e = level(M.follow(rim, M.FULL))
    e[:-1] = gaussian_filter1d(np.r_[e[:0:-1]*[1, -1, 1], e], 6, axis=0, mode='nearest')[len(e)-1:-1]
    half = e[-1, 1]
    way = lambda p, q: 'M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q(np.asarray(p)))
    def fill(q, p, colour, line='none', w=1.5, o=1):
        s.out.append(f'<path d="{way(p, q)}Z" fill="{colour}" fill-opacity="{o}" stroke="{line}" stroke-width="{w}" stroke-linejoin="round"/>')
    def draw(q, p, colour, w, dash=''):
        s.out.append(f'<path d="{way(p, q)}" fill="none" stroke="{colour}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="{dash}"/>')
    def tag(q, p, to, text, colour=INK, anchor='start'):
        a, b = q(np.array([p]))[0], q(np.array([to]))[0]
        s.raw(*a, *b, SOFT, 1.4, '')
        s.text(b[0]+(8 if anchor == 'start' else -8), b[1]+8, text, 22, colour, anchor, halo=True)
    def arrow(a, b, colour):
        d = (np.array(b)-a)/np.linalg.norm(np.array(b)-a); n = np.array([-d[1], d[0]])
        s.raw(*a, *(b-d*14), colour, 5, '')
        s.out.append('<path d="M'+'L'.join(f'{u:.1f} {v:.1f}' for u, v in (b, b-d*24+n*11, b-d*24-n*11))+f'Z" fill="{colour}"/>')
    def ground(cx, w, h=760):
        s.out.append(f'<rect x="{cx-w/2:.0f}" y="{y:.0f}" width="{w}" height="{h}" rx="14" fill="{GROUND}"/>')

    @contextmanager
    def window(cx, w, h=760):
        Face.clips += 1
        s.out.append(f'<clipPath id="f{Face.clips}"><rect x="{cx-w/2:.0f}" y="{y:.0f}" width="{w}" height="{h}" rx="14"/></clipPath><g clip-path="url(#f{Face.clips})">')
        yield
        s.out.append('</g>')
    # 1. From above.
    cx, k = x+470, 178
    ground(cx, 1080)
    q = lambda p: np.c_[cx+p[:, 1]*k, y+640-(p[:, 0]-11.2)*k]
    edge_ = e[:, :2]
    out = np.gradient(edge_, axis=0); out = np.c_[-out[:, 1], out[:, 0]]/np.linalg.norm(out, axis=1)[:, None]
    out *= np.sign((out*(edge_-[11.5, 0])).sum(1))[:, None]
    both = lambda p: np.r_[p[::-1]*[1, -1], p]
    ring = gaussian_filter1d(both(edge_+out*shoulder(edge_[:, 1], half)[:, None]), 2, axis=0, mode='nearest')
    bare = both(edge_+out*(.03+.10*M.step((1-edge_[:, 1]/half)/.75))[:, None])
    fill(q, ring, '#fffefb', SOFT, 2)
    for i in range(3, len(ring)-3, 2):              # its hairs point outwards
        a, b = both(edge_)[i], ring[i]
        if np.linalg.norm(b-a) > .16:
            draw(q, [a+(b-a)*.35, a+(b-a)*1.08], '#b9b0a4', 1.4)
    patch = np.array([[a, b] for b in np.linspace(-.62, .62, 30) for a in [np.interp(abs(b), edge_[:, 1], edge_[:, 0])]])
    fill(q, np.r_[patch, (patch+np.c_[.42*(1-(patch[:, 1]/.64)**2)**.5-.10*(1-abs(patch[:, 1])/.64), 0*patch[:, 1]])[::-1]], LIP, o=.75)
    fill(q, bare, LIP)
    fill(q, both(edge_), GUM, '#7c4a47', 1.6)
    v = M.tongue()[0][0].reshape(-1, 21, 3)
    w = np.r_[v[:, 0, :2], v[::-1, -1, :2]]
    fill(q, w[w[:, 0] > 11.25], TONGUE, '#8f5566', 2)
    a_ = np.linspace(0, 2*np.pi, 40)
    for n, a, b, d, g_, h in M.LOWER:
        if a > 11.7:
            for g in (1, -1):
                fill(q, np.c_[a+d*np.cos(a_), g*b+g_*np.sin(a_)], TOOTH, '#6b5a50', 1.8)
    s.text(cx, y-22, '下唇的上表面（张大嘴，从正上方看下颌）', 28, anchor='middle', bold=True)
    tag(q, (14.02, .62), (14.42, 1.0), f'白毛：朝上的一圈，前面宽约 {.52*A.SIZE:.1f}')
    tag(q, (13.36, .87), (14.02, 1.55), '裸露的黑边')
    tag(q, (12.75, .95), (13.48, 1.78), '粉色内侧')
    tag(q, (11.85, half-.02), (12.95, 2.0), '到嘴角收成零')
    tag(q, (14.1, -.2), (14.42, -.75), '正中一小块黑毛', anchor='end')
    at_ = dict(B=12.62, C=12.0)
    for n, a in at_.items():
        draw(q, [(a, -2.55), (a, -.0)], RED, 2, '9 7'); s.text(*(q(np.array([[a, -2.68]]))[0]+[0, 9]), n, 27, RED, 'middle', True)
    draw(q, [(12.3, 0), (14.50, 0)], RED, 2, '9 7'); s.text(*(q(np.array([[14.56, .12]]))[0]), 'A', 27, RED, 'middle', True)
    # 2 to 4. The cuts. Out of the mouth is to the right.
    solids = M.build(M.FULL)
    def line(name, axis, at):
        v, _, tt = solids[name]
        v = level(v); d = v[:, axis]-at; r = []
        for tri in tt:
            c = [v[tri[i]]+(v[tri[j]]-v[tri[i]])*d[tri[i]]/(d[tri[i]]-d[tri[j]]) for i, j in ((0, 1), (1, 2), (2, 0)) if (d[tri[i]] > 0) != (d[tri[j]] > 0)]
            r += c
        return np.array(r)
    def cutting(cx, name, title, lip, under, tooth, wide, dark, seen, end):
        """lip: outer edge of the bare rim; under: under side of the flesh from the lip to the far end; wide: width of the level white fur; end: where the black of the throat begins; dark: length of the black hair in front of it."""
        k = 250
        q = lambda p: np.c_[cx+(np.asarray(p)[:, 0]-lip[0]+.35)*k, y+235-(np.asarray(p)[:, 1]-lip[1])*k]
        ground(cx, 860)
        o = np.array(lip)
        top = o+[-.09, .13]
        inside = curve([top, o+[-.24, -.02], o+[-.34, -.30], [tooth[0]+tooth[1]+.05, tooth[2]-.02]], 40)
        far = under[-1]
        flesh = np.r_[inside, [[tooth[0]-tooth[1]-.06, tooth[2]-.02], [far[0], tooth[2]-.10]], under[::-1], [o]]
        t_ = np.gradient(under, axis=0); n_ = np.c_[-t_[:, 1], t_[:, 0]]/np.linalg.norm(t_, axis=1)[:, None]
        n_ *= np.sign((n_*(under-[far[0], tooth[2]-.5])).sum(1))[:, None]
        i = len(under)//2
        skirt = under[i:]+n_[i:]*.30
        coat = curve(np.r_[[o+[.02, .02], o+[.45*wide, .10], o+[wide, .02], o+[wide+.10, -.30]], skirt[::12]], 200)
        with_ = np.r_[coat, under[::-1], [o]]
        clip = window(cx, 860); clip.__enter__()
        fill(q, with_, '#fffefb', SOFT, 2.2)
        for g in each(Polygon(with_).buffer(0).intersection(box(-9, -99, end, tooth[2]-.15))):
            fill(q, np.array(g.exterior.coords), S.BLACK, SOFT, 2.2)
        for j in range(8, 190, 5):                  # hairs: out from the lip over the shoulder, then down
            d = coat[min(j+9, 199)]-coat[j]; d /= np.linalg.norm(d)
            m = np.array([d[1], -d[0]])
            p = coat[j]+m*.03
            black = np.linalg.norm(coat[j]-o) < dark
            draw(q, curve([p-d*.10+m*.10, p, p+d*.13-m*.045], 8), LIP if black or p[0] < end+.06 else '#a9a094', 3.2 if black else 1.5)
        a, b, c_, h = tooth
        u_ = np.linspace(0, np.pi, 40)
        fill(q, np.r_[[(a+b, c_-.05)], np.c_[a+b*np.sign(np.cos(u_))*np.abs(np.cos(u_))**.8, c_+h*np.sin(u_)**1.25], [(a-b, c_-.05)]], TOOTH, '#6b5a50', 2)
        fill(q, flesh, '#f2dfcb', INK, 2)
        draw(q, np.r_[inside, [[tooth[0]-tooth[1]-.06, tooth[2]-.02], [far[0], tooth[2]-.10]]], '#c9716f', 9)
        draw(q, curve([top, top+[.075, .0], o+[.03, .02], o+[.0, -.07]], 20), LIP, 13)
        clip.__exit__(None, None, None)
        m = np.argmax(coat[:120, 0])
        lift = np.array([0, .09])
        i0 = np.argmax(np.linalg.norm(coat-o, axis=1) > max(dark, .08))
        if seen and m > i0+3:
            draw(q, coat[i0:m]+lift, FRONTAL, 7)
        side = coat[m+4:m+(75 if seen else 90)]+[.10, 0]
        draw(q, side, LATERAL if seen else FRONTAL, 7)
        s.text(cx, y-22, f'{name} · {title}', 28, anchor='middle', bold=True)
        return q, o, coat, m, inside
    def under_of(axis, at, o):
        p = line('jaw', axis, at)
        p = p[:, [1, 2]] if axis == 0 else p[:, [0, 2]]
        if axis == 0:
            p = p[p[:, 0] >= 0]
            p = p[np.argsort(-p[:, 0]+.0*p[:, 1])]
            c = p[p[:, 1] < p[:, 1].max()-.25]
        else:
            c = p[(p[:, 0] > 11.6) & (p[:, 1] < -8.55)]; c = c[np.argsort(-c[:, 0])]
        c = c[np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > 1e-4]]
        c = c[np.linspace(0, len(c)-1, 7).astype(int)]
        return gaussian_filter1d(curve(np.r_[[o, o+(c[0]-o)*.45+[.04, 0]], c], 120), 3, axis=0, mode='nearest')
    o = e[0, [0, 2]]
    q, o, coat, m, ins = cutting(x+1490, 'A', '正中', o, under_of(1, .01, o), (13.06, .07, -8.36, .27), .30, .42, False, S.UNDERCHIN[0, 0]-A.HEAD[0])
    s.text(x+1490-405, y+60, '右边是嘴外面', 21, SOFT)
    tag(q, o+[-.02, .10], o+[-.62, .52], '裸露的黑边', anchor='start')
    tag(q, coat[22], o+[.42, .42], '黑毛', anchor='start')
    tag(q, coat[np.argmin(abs(coat[:, 0]-13.35)+9*(coat[:, 1] > o[1]-.2))]-[.0, -.05], o+[.45, -1.0], '白毛：只有一小段', anchor='start')
    tag(q, coat[np.argmin(abs(coat[:, 0]-12.6)+9*(coat[:, 1] > o[1]-.2))]+[0, .08], o+[-.9, -1.75], '近黑', anchor='start')
    tag(q, ins[24], o+[-1.35, -.62], '粉色内侧', anchor='start')
    d = np.array([np.cos(np.radians(M.FULL)), np.sin(np.radians(M.FULL))])*[1, -1]
    p1 = q(np.array([o+[.55, .12]]))[0]; arrow(p1+d*150, p1+d*30, FRONTAL); s.text(p1[0]+30, p1[1]-105, '正面看过来', 23, FRONTAL, 'start', True)
    for cx, n, title in ((x+2400, 'B', '犬牙后面'), (x+3310, 'C', '靠近嘴角')):
        a = at_[n]
        i = np.argsort(e[:, 0])
        o = np.array([np.interp(a, e[i, 0], e[i, 1]), np.interp(a, e[i, 0], e[i, 2])])
        row = min((r for r in M.LOWER if r[0][0] in 'CP'), key=lambda r: abs(r[1]-a))
        w_ = float(shoulder(o[0], half))
        q, o, coat, m, ins = cutting(cx, n, title, o, under_of(0, a, o), (row[2], row[4], float(M.bite(row[1]))-.42, row[5]), w_, 0, True, np.interp(a+A.HEAD[0], S.UNDERCHIN[::-1, 0], S.UNDERCHIN[::-1, 1]))
        p1 = q(np.array([o+[w_*.6, .30]]))[0]; arrow(p1+[0, -95], p1, FRONTAL)
        s.text(p1[0]+18, p1[1]-62, '正面看到的白：上表面', 23, FRONTAL, 'start', True)
        p2 = q(np.array([coat[m+34]+[.26, 0]]))[0]; arrow(p2+[95, 0], p2, LATERAL)
        s.text(p2[0]-10, p2[1]+42, '侧面看到的白', 23, LATERAL, 'start', True)
        r0, r1 = q(np.array([o, o+[w_, 0]]))
        s.raw(r0[0], r0[1]+34, r1[0], r1[1]+34, RED, 3, ''); s.text((r0[0]+r1[0])/2, r0[1]+62, f'{w_*A.SIZE:.1f}', 23, RED, 'middle', True, halo=True)
        s.text(cx-405, y+60, '右边是嘴外面', 21, SOFT)
    s.text(x+1060, y+800, '蓝线：从正面看得到的毛；绿线：从侧面看得到的毛。毛圈宽度照贝果打哈欠的正面画面，截面的弧度是估计。', 23, SOFT)


# ---------------------------------------------------------------- the dark middle of the lower lip
BARE, SKIN_DARK = '#2b2526', '#4a403e'


def pens(s, y, H, W):
    """What a row of close-ups is drawn with: a panel, a filled shape, one hair and a label with its line."""
    def panel(cx, title):
        s.text(cx, y-22, title, 28, anchor='middle', bold=True)
        s.out.append(f'<rect x="{cx-W/2:.0f}" y="{y:.0f}" width="{W}" height="{H}" rx="14" fill="{GROUND}"/>')
        Face.clips += 1
        s.out.append(f'<clipPath id="f{Face.clips}"><rect x="{cx-W/2:.0f}" y="{y:.0f}" width="{W}" height="{H}" rx="14"/></clipPath><g clip-path="url(#f{Face.clips})">')
    def poly(p, colour, o=1, line='none', w=1):
        s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in p)+f'Z" fill="{colour}" fill-opacity="{o}" stroke="{line}" stroke-width="{w}" stroke-linejoin="round"/>')
    def hair(a, d, n, colour, w, bend=0., o=1.):
        """A hair from a, along d, n long in pixels, thick at the root and thin at the tip."""
        d = np.asarray(d, float)/np.linalg.norm(d); m = np.array([-d[1], d[0]])
        u = np.linspace(0, 1, 7)[:, None]
        c = a+d*n*u+m*bend*n*u*u
        r = m*w/2*(1-u**1.6)
        poly(np.r_[c+r, (c-r)[::-1]], colour, o)
    def note(a, b, text, anchor='start', colour=INK):
        s.raw(*a, *b, SOFT, 1.5, '')
        s.out.append(f'<circle cx="{a[0]:.0f}" cy="{a[1]:.0f}" r="4" fill="{SOFT}"/>')
        s.text(b[0]+(8 if anchor == 'start' else -8), b[1]+8, text, 23, colour, anchor, halo=True)
    return panel, poly, hair, note


def lip_middle(s, x, y):
    """Close-ups of the middle of the lower lip: a rim without hair, below it dark skin with short thin black hair, and long white hairs that reach in from its edges."""
    rng = np.random.default_rng(5)
    w0, d0, _ = S.PATCH[0]
    H, W = 780, 1180
    panel, poly, hair, note = pens(s, y, H, W)
    white = lambda: ('#ffffff', '#f7f3ec', '#e6dfd4', '#cfc6b9')[rng.integers(4)]
    black = lambda: ('#1f1a1a', '#332b2a', '#4a403d', '#6a5f5a')[rng.integers(4)]
    def chin(q, lip, far, first=0., w0=w0, d0=d0):
        """Fur of the chin below the line lip(u): it grows away from the lip, the hairs near the lip lie over those below."""
        inside_ = lambda u, d: d/np.maximum(d0*(1-(u/w0)**2), .02)       # 1 on the edge of the dark patch
        u = np.linspace(-far, far, 90)
        poly([*q(np.c_[u, lip(u)]), *q(np.c_[u[::-1], lip(u[::-1])-2.2])], '#f3ede3')
        for o in np.linspace(1.25, .45, 9):         # the dark skin has no sharp edge
            v = np.linspace(-w0, w0, 60)*min(o, 1.05)
            r = d0*o*(1-(v/(w0*min(o, 1.05)))**2)
            poly([*q(np.c_[v, lip(v)]), *q(np.c_[v, lip(v)-r])[::-1]], SKIN_DARK, .17)
        n = 5200
        a, d = rng.uniform(-far, far, n), rng.uniform(first, 1.9, n)**1.0
        for i in np.argsort(-d):
            r = inside_(a[i], d[i]) if abs(a[i]) < w0 else 9
            dark = rng.random() < 1-M.step((r-.45)/.75)
            if dark and rng.random() < .35:         # thin: the skin shows between
                continue
            root = q(np.array([[a[i], lip(a[i])-d[i]]]))[0]
            side = np.array([a[i]*.75+rng.normal(0, .16), 1.])
            if dark:
                hair(root, side, rng.uniform(34, 58), black(), 2.6, rng.normal(0, .12))
            else:
                near = np.clip(r-.4, 0, 1) if r < 2 else 1
                hair(root, side, rng.uniform(85, 135)*(.55+.45*near), white(), 4.2, rng.normal(0, .12)+.10*np.sign(a[i]))
    # 1. Mouth open, looking straight at the chin.
    cx, k = x+590, 330
    rim = M.rim(); rim = rim[len(rim)//2:]
    e = M.follow(rim, M.FULL)
    e[:-1] = gaussian_filter1d(np.r_[e[:0:-1]*[1, -1, 1], e], 6, axis=0, mode='nearest')[len(e)-1:-1]
    z = lambda u: np.interp(np.abs(u), e[:, 1], e[:, 2])-e[0, 2]
    q = lambda p: np.c_[cx+np.asarray(p)[:, 0]*k, y+290-np.asarray(p)[:, 1]*k]
    panel(cx, '正中放大 · 张嘴，正对下巴')
    chin(q, z, 1.8)
    u = np.linspace(-1.8, 1.8, 90)
    poly([*q(np.c_[u, z(u)+.10]), *q(np.c_[u[::-1], 0*u+1.2])], GUM)
    for n, a, b, d, g_, h in M.LOWER[:4]:
        for g in (1, -1):
            v = np.linspace(0, np.pi, 30)
            base = .36+.06*(n == 'C')
            c = q(np.r_[[(g*b+g_, base-.02)], np.c_[g*b+g_*np.sign(np.cos(v))*np.abs(np.cos(v))**.8, base+h*.9*np.sin(v)], [(g*b-g_, base-.02)]])
            poly(c, TOOTH, 1, '#6b5a50', 1.8)
    band = .03+.10*M.step((1-np.abs(u)/e[-1, 1])/.75)
    poly([*q(np.c_[u, z(u)+.11]), *q(np.c_[u, z(u)-band*.55])[::-1]], BARE)
    v = np.linspace(-.55, .55, 40)
    s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q(np.c_[v, z(v)+.065]))+'" fill="none" stroke="#a9a3a6" stroke-width="5" stroke-linecap="round" stroke-opacity=".55"/>')
    s.out.append('</g>')
    note(q([(.78, z(.78)+.03)])[0], (cx+345, y+150), '唇沿：无毛的黑皮')
    note(q([(-.06, z(0)-.30)])[0], (cx-330, y+560), '深色皮肤，黑毛短而稀', 'end')
    note(q([(.50, z(.5)-.36)])[0], (cx+190, y+640), '长白毛从两边插进来，没有硬边')
    a, b = q([(-w0, 0), (w0, 0)]); h_ = y+735
    s.raw(a[0], h_, b[0], h_, RED, 3, ''); s.text(cx, h_-10, f'宽约 {2*w0*A.SIZE:.1f}', 24, RED, 'middle', True, halo=True)
    a = q([(-w0-.12, z(0)), (-w0-.12, z(0)-d0)])
    s.raw(*a[0], *a[1], RED, 3, ''); s.text(a[0][0]-10, a.mean(0)[1]+8, f'高约 {d0*A.SIZE:.1f}', 24, RED, 'end', True, halo=True)
    # 2. Mouth shut.
    cx = x+1850
    m = A.LINES['mouth']-A.HEAD
    i = np.argsort(np.abs(m[:, 1])); m = m[i]
    far = np.linspace(-2.2, 2.2, 241)
    line = gaussian_filter1d(np.interp(np.abs(far), np.abs(m[:, 1]), m[:, 2]), 4)
    mz = lambda a: np.interp(a, far, line)-m[0, 2]
    q2 = lambda p: np.c_[cx+np.asarray(p)[:, 0]*k, y+330-np.asarray(p)[:, 1]*k]
    panel(cx, '正中放大 · 闭嘴，正面')
    chin(q2, mz, 1.8, .02, .50, .30)              # the upper lip hangs over the upper half of the patch
    u = np.linspace(-1.8, 1.8, 120)
    fade_ = 1-M.step((np.abs(u)-.55)/1.1)
    poly([*q2(np.c_[u, mz(u)+.02+.05*fade_]), *q2(np.c_[u, mz(u)-.01-.07*fade_])[::-1]], BARE, .85)
    poly([*q2(np.c_[u, mz(u)+.03]), *q2(np.c_[u[::-1], 0*u+1.6])], '#f6f1e8')
    n = 3600
    a, d = rng.uniform(-1.8, 1.8, n), rng.uniform(0, 1.3, n)
    for i in np.argsort(-d):
        if abs(a[i]) < .035:
            continue
        root = q2(np.array([[a[i], mz(a[i])+d[i]+.03]]))[0]
        n_ = rng.uniform(55, 95)
        if d[i] < .22:
            n_ = min(n_, d[i]*k+rng.uniform(6, 20+34*M.step((abs(a[i])-.25)/.7)))        # over the dark line they hang down, the more the farther from the middle
        hair(root, [a[i]*.55+.18*np.sign(a[i])+rng.normal(0, .12), 1.], n_, white(), 3.8, rng.normal(0, .1))
    p = A.LINES['nose']-A.HEAD
    p = p[p[:, 1] > -.01][:, 1:]-[0, m[0, 2]]
    nose = Polygon(np.r_[p, (p*[-1, 1])[::-1]]).convex_hull
    poly(q2(np.array(nose.exterior.coords)), '#1f1b1c')
    low = p[:, 1].min()
    poly(q2([(-.035, low+.05), (.035, low+.05), (.06, mz(0)-.02), (-.06, mz(0)-.02)]), BARE, .9)
    hair(q2([(0, -1.0)])[0], [0, 1], 130, '#b99472', 9, 0, .75)
    s.out.append('</g>')
    note(q2([(.0, low*.45)])[0], (cx+250, y+175), '鼻下的沟：黑皮')
    note(q2([(-.20, mz(.2)-.13)])[0], (cx-215, y+575), '黑毛块上半被唇盖住', 'end')
    note(q2([(1.05, mz(1.05))])[0], (cx+215, y+560), '往两边变淡，被白毛盖住')
    note(q2([(0, -1.15)])[0], (cx+260, y+735), '下巴正中一道浅棕细线')
    # 3. The cut through the middle.
    cx, k3 = x+3110, 450
    q3 = lambda p: np.c_[cx-60+np.asarray(p)[:, 0]*k3, y+175-np.asarray(p)[:, 1]*k3]
    panel(cx, '正中放大 · 剖面')
    skin_ = curve([(0, 0), (.09, -.10), (.13, -.32), (.09, -.62), (-.06, -.98), (-.36, -1.4), (-.62, -1.62)], 300)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(skin_, axis=0), axis=1))]
    bare = .13
    for i in np.argsort(-along):
        if along[i] < bare+.03:
            continue
        g = skin_[min(i+3, 299)]-skin_[max(i-3, 0)]; g /= np.linalg.norm(g)
        out = np.array([-g[1], g[0]])               # out of the skin, to the right
        r = (along[i]-bare)/d0
        dark = rng.random() < 1-M.step((r-.55)/.7)
        for _ in range(1 if dark else 2):
            tilt = g*1.+out*(rng.uniform(.25, .6) if dark else rng.uniform(.45, 1.15))
            hair(q3([skin_[i]])[0], tilt*[1, -1], rng.uniform(48, 76) if dark else rng.uniform(140, 210), black() if dark else ('#ffffff', '#f4efe6', '#b7ad9f')[rng.integers(3)], 4 if dark else 6, .10)
    flesh = np.r_[curve([(0, 0), (-.06, .12), (-.17, .06), (-.27, -.16)], 30), [(-1.5, -.12), (-1.5, -1.62)], skin_[::-1]]
    poly(q3(flesh), '#f2dfcb', 1, INK, 2)
    path = lambda p, c, w: s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q3(p))+f'" fill="none" stroke="{c}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"/>')
    path(np.r_[curve([(-.06, .12), (-.17, .06), (-.27, -.16)], 20), [(-1.5, -.12)]], '#c9716f', 12)
    i1, i2 = np.searchsorted(along, bare), np.searchsorted(along, bare+d0)
    path(skin_[i1:i2], SKIN_DARK, 9)
    path(np.r_[curve([(-.07, .11), (-.02, .10), (0, 0)], 12), skin_[:i1]], BARE, 17)
    s.out.append('</g>')
    note(q3([(-.01, .09)])[0], (cx+130, y+95), f'无毛的黑皮，约 {bare*A.SIZE*10:.0f} 毫米')
    note(q3([skin_[(i1+i2)//2]+[.05, -.03]])[0], (cx+230, y+300), '黑毛：短、稀、贴着皮')
    note(q3([skin_[min(i2+10, 299)]+[.20, -.12]])[0], (cx+200, y+560), '白毛：长两三倍')
    note(q3([(-.60, -.14)])[0], (cx-330, y+95), '粉色内侧', 'end')
    s.text(x, y+H+42, '块的宽和高量自三张张嘴照片（用下犬牙尖间距 1.9 当尺子）：两张宽约 1.5、高约 0.6，一张更大；个体之间不一样。毛的长短和剖面弧度是看照片估的。', 23, SOFT)


def lip_upper(s, x, y):
    """Close-ups of the upper lip: the corner of the open mouth from the front, and a cut behind the corner tooth. Fur ends at the bare dark rim, inside there is none."""
    rng = np.random.default_rng(8)
    H = 780
    white = lambda: ('#ffffff', '#f7f3ec', '#e6dfd4', '#cfc6b9')[rng.integers(4)]
    brown = lambda: ('#c98f5e', '#b87a4a', '#d9a878', '#a5673a')[rng.integers(4)]
    path = lambda q, p, c, w, o=1: s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q(p))+f'" fill="none" stroke="{c}" stroke-width="{w}" stroke-opacity="{o}" stroke-linecap="round" stroke-linejoin="round"/>')
    # 1. The left corner of the open mouth, counted from the corner; the middle of the face is to the left.
    W, k = 1720, 400
    cx = x+860
    panel, poly, hair, note = pens(s, y, H, W)
    q = lambda p: np.c_[cx+130+np.asarray(p, float)[:, 0]*k, y+400-np.asarray(p, float)[:, 1]*k]
    top = curve([(-2.6, .02), (-1.7, .06), (-.95, .15), (-.45, .11), (-.15, .05), (0, 0)], 200)
    low = curve([(0, 0), (-.27, -.42), (-.62, -.90), (-1.1, -1.42), (-1.7, -1.95)], 200)
    chin = curve([(0, 0), (-.08, -.44), (-.24, -.92), (-.58, -1.42), (-1.1, -2.0)], 200)
    muzzle = curve([(0, 0), (.24, .10), (.46, .34), (.60, .70), (.64, 1.2)], 120)
    face = np.r_[[(-2.6, 1.2), (2.4, 1.2)], curve([(2.4, .52), (1.5, .02), (.75, -.40), (.25, -.62), (-.10, -.72)], 80), chin[90:], low[::-1], top[::-1]]
    snout, strip = Polygon(np.r_[top, muzzle, [(-2.6, 1.2)]]).buffer(0), Polygon(np.r_[low, chin[::-1]]).buffer(0)
    mouth = Polygon(np.r_[top, low, [(-2.6, -1.95)]]).buffer(0)
    panel(cx, '上嘴角放大 · 张大嘴，从正面看（左边是嘴里）')
    poly(q(face), '#e3bd92')
    poly(q(np.array(snout.exterior.coords)), '#f3ede3')
    poly(q(np.array(strip.exterior.coords)), '#f3ede3')
    head = Polygon(face).buffer(0)
    roots = rng.uniform((-2.62, -1.6), (2.2, 1.2), (16500, 2))
    roots = roots[np.argsort(roots[:, 1])]          # the upper hairs lie over the lower ones
    edge_ = LineString(np.r_[top, low])
    for a in roots:
        g = Point(a)
        if not head.contains(g):
            continue
        pale = snout.contains(g) or strip.contains(g)
        gap = edge_.distance(g)
        d = np.array([.35+.35*max(a[0], 0)+rng.normal(0, .12), -1.]) if not strip.contains(g) else np.array([1., -.75+rng.normal(0, .15)])
        n = rng.uniform(70, 115) if pale else rng.uniform(90, 140)
        if a[1] > np.interp(a[0], top[:, 0], top[:, 1], right=-9) and a[0] < 0:
            n = min(n, gap*k+rng.uniform(2, 16))    # over the edge of the lip they reach by a millimetre at most
        if n > 14:
            hair(q([a])[0], d*[1, -1], n, white() if pale else brown(), 4 if pale else 3.4, rng.normal(0, .1))
    poly(q(np.array(mouth.exterior.coords)), '#8a4f50')
    poly(q(np.r_[top[:125]-[0, .16], curve([(-1.0, -.02), (-.70, -.22), (-.78, -.66), (-1.15, -1.1), (-1.7, -1.6)], 60), [(-2.6, -1.95)]]), '#5d3337', .8)
    for a, b, h in ((-1.02, .30, .66), (-1.52, .28, .56), (-2.0, .26, .5)):          # back teeth above
        v = np.linspace(0, np.pi, 30)
        z0 = float(np.interp(a, top[:, 0], top[:, 1]))-.05
        poly(q(np.c_[a+b*.8*np.sign(np.cos(v))*np.abs(np.cos(v))**.7, z0-h*.7*np.sin(v)**.8]), TOOTH, 1, '#6b5a50', 1.8)
    n_ = lambda p: np.gradient(p, axis=0)/np.linalg.norm(np.gradient(p, axis=0), axis=1)[:, None]
    for p, w in ((top, .05+.05*np.linspace(1, 0, 200)), (low, .05+.10*np.linspace(0, 1, 200))):          # the rim without hair, inside the edge of the fur
        t = n_(p)
        poly(q(np.r_[p+np.c_[-t[:, 1], t[:, 0]]*.012, (p+np.c_[t[:, 1], -t[:, 0]]*w[:, None])[::-1]]), BARE)
    s.out.append('</g>')
    note(q([(.13, .16)])[0], (cx+430, y+90), '白毛一直长到上嘴角')
    note(q([(.52, -.10)])[0], (cx+510, y+560), '嘴角后面是棕毛，没有白')
    note(q([(-.20, -.42)])[0], (cx+300, y+700), '下唇的白：到嘴角收成零')
    note(q([(-1.32, .10)])[0], (cx-560, y+90), '上唇边：无毛的黑皮', 'end')
    note(q([(-.50, -.34)])[0], (cx-420, y+640), '黑边里面没有毛', 'end')
    # 2. The cut behind the corner tooth.
    W, k3 = 1180, 450
    cx = x+2500
    panel, poly, hair, note = pens(s, y, H, W)
    q3 = lambda p: np.c_[cx+90+np.asarray(p, float)[:, 0]*k3, y+560-np.asarray(p, float)[:, 1]*k3]
    skin_ = curve([(0, 0), (.10, .10), (.20, .34), (.28, .66), (.30, 1.0), (.27, 1.35)], 300)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(skin_, axis=0), axis=1))]
    bare = .11
    panel(cx, '上唇剖面 · 犬牙后面')
    for i in np.argsort(-along):                    # the fur lies down over the skin, the lower hairs on the inside
        if along[i] < bare+.02:
            continue
        for _ in range(2):
            hair(q3([skin_[i]])[0], [rng.uniform(.18, .55), 1.], min(rng.uniform(110, 165), (along[i]+.16)*k3), ('#ffffff', '#f4efe6', '#b7ad9f')[rng.integers(3)], 6, rng.uniform(-.12, 0))
    inner = curve([(0, 0), (-.09, .0), (-.15, .12), (-.17, .38), (-.30, .52)], 40)
    tooth = curve([(-.36, .50), (-.38, .22), (-.50, .02), (-.62, .22), (-.64, .50)], 60)
    poly(q3(tooth), TOOTH, 1, '#6b5a50', 2)
    flesh = np.r_[inner, [(-.36, .50), (-.64, .50), (-1.35, .72), (-1.35, 1.35)], skin_[::-1]]
    poly(q3(flesh), '#f2dfcb', 1, INK, 2)
    path(q3, np.r_[inner[8:], [(-.36, .50)]], '#c9716f', 12)
    path(q3, [(-.64, .50), (-1.35, .72)], '#c9716f', 12)
    path(q3, np.r_[inner[14::-1], skin_[:np.searchsorted(along, bare)]], BARE, 17)
    s.out.append('</g>')
    note(q3([(.42, .62)])[0], (cx+300, y+150), '白毛：只在唇外面')
    note(q3([(.03, .0)])[0], (cx+130, y+700), f'无毛的黑皮，约 {bare*A.SIZE*10:.0f} 毫米')
    note(q3([(-.16, .22)])[0], (cx-300, y+640), '粉色内侧，没有毛', 'end')
    s.text(cx-W/2+20, y+H-24, '右边是嘴外面', 21, SOFT)
    s.text(x, y+H+42, '上唇和下唇的黑边在嘴角接成一圈。位置照打哈欠的照片和三维模型，剖面的弧度是估计。从正下方看的下巴：白毛的宽度照两张下颌底面的画面和侧面的哈欠照片，张开后的位置按下颌转动推算，没有正好这个角度的照片。', 23, SOFT)


def chin_below(s, x, y):
    """The wide open mouth from straight below: the white of the chin is a band along the lip that ends in the corners of the mouth, the throat behind it is black."""
    rng = np.random.default_rng(11)
    H, W, k = 780, 620, 80
    white = lambda: ('#ffffff', '#f7f3ec', '#e6dfd4', '#cfc6b9')[rng.integers(4)]
    brown = lambda: ('#c98f5e', '#b87a4a', '#d9a878', '#a5673a')[rng.integers(4)]
    black = lambda: ('#1f1a1a', '#332b2a', '#3a3130', '#574b49')[rng.integers(4)]
    cx = x+3455
    panel, poly, hair, note = pens(s, y, H, W)
    q = lambda p: np.c_[cx+np.asarray(p, float)[:, 1]*k, y+40+(15.3-np.asarray(p, float)[:, 0])*k]
    mirror = lambda p: Polygon(np.r_[p, (np.asarray(p)*[1, -1])[::-1]]).buffer(0)
    rim = M.rim(); rim = rim[len(rim)//2:]
    L, U = (gaussian_filter1d(np.r_[e[:0:-1]*[1, -1, 1], e], 5, axis=0, mode='nearest')[len(e)-1:, :2] for e in (M.follow(rim, M.FULL), M.follow(rim, M.FULL, False)))
    v = S.UNDERCHIN_OPEN[:-1]-[A.HEAD[0], 0]
    v = M.turn(np.c_[v, np.interp(v[:, 0], A.JAW[:, 0], A.JAW[:, 2])], M.FULL)[:, :2]
    end = L[-1]
    v = v[v[:, 0] > end[0]-.55]
    rear = curve([end, end-[.42, .06], end-[.72, .42], (min(end[0]-.70, v[-1, 0]-.05), v[-1, 1]+.35), v[-1]], 40)          # round from the corner of the mouth inwards: there the band is as wide as in front
    chin = mirror(np.r_[L, rear, curve(v[::-1], 40)])
    lower = mirror(np.r_[L, curve([end, (9.3, 2.42), (8.2, 2.30), (6.6, 1.9)], 40), [(6.6, 0)]])
    whole = Polygon([(a-A.HEAD[0], b) for a, b in A.head('bottom').exterior.coords]) if A.head('bottom').geom_type == 'Polygon' else None
    snout = Polygon([(a-A.HEAD[0], b) for a, b in max(each(S.lips_below(A.head('bottom'))), key=lambda g: g.area).exterior.coords]).buffer(0)
    dark = mirror(curve(np.array(S.THROAT)-[A.HEAD[0], 0], 60)[:, :2]).buffer(.05)
    mouth = mirror(np.r_[U, L[::-1]])
    panel(cx, '张大嘴 · 从正下方看')
    poly(q(np.array(whole.exterior.coords)), '#e3bd92')
    poly(q(np.array(dark.exterior.coords)), BLACK)
    poly(q(np.array(snout.exterior.coords)), '#f3ede3')
    poly(q(np.array(lower.exterior.coords)), BLACK)
    poly(q(np.array(chin.exterior.coords)), '#f3ede3')
    for o in (1., .8, .6, .45):                     # dark skin under the middle of the lip
        w = np.linspace(-.62*o, .62*o, 30)
        lip_ = np.interp(np.abs(w), L[:, 1], L[:, 0])
        poly(q(np.r_[np.c_[lip_, w], np.c_[lip_-.55*o*(1-(w/.62/o)**2), w][::-1]]), SKIN_DARK, .3)
    patch = L[0]
    roots = rng.uniform((5.4, -4.2), (15, 4.2), (15000, 2))
    roots = roots[np.argsort(roots[:, 0])]          # the front hairs lie over those behind
    for a in roots:
        g = Point(a)
        if mouth.contains(g) or not whole.contains(g):
            continue
        low = lower.contains(g)
        pale = chin.contains(Point(a-[.22, 0])) if low else snout.contains(g)          # the white hairs reach that far over the black
        rust = (low and not pale and chin.buffer(.12).contains(g)) or (not low and not pale and not dark.contains(g))
        r = np.hypot((a[1])/.62, (a[0]-patch[0])/.42) if low else 9
        if low and r < 1.15 and rng.random() < 1-M.step((r-.5)/.6):
            hair(q([a])[0], [a[1]*.5+rng.normal(0, .2), 1], rng.uniform(12, 20), black(), 2.4)
            continue
        d = [a[1]*(.10 if low else .16)+rng.normal(0, .14), 1.]
        hair(q([a])[0], d, rng.uniform(26, 44)*(.8 if pale else 1.1), white() if pale else brown() if rust else black(), 2.6, rng.normal(0, .1))
    poly(q(np.array(mouth.exterior.coords)), '#8a4f50')
    for row in (M.UPPER,):
        for n, a, b, d, g_, h in row:
            for g in (1, -1):
                w = np.linspace(0, 2*np.pi, 30)
                o = np.c_[a+d*np.cos(w), g*b+g_*np.sin(w)]
                if mouth.contains(Point(a, g*b)):
                    poly(q(np.array(Polygon(o).intersection(mouth.buffer(-.04)).exterior.coords)), TOOTH, 1, '#6b5a50', 1.4)
    for e, w in ((U, 9), (L, 8)):
        e = np.r_[e[:0:-1]*[1, -1], e]
        s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q(e))+f'" fill="none" stroke="{BARE}" stroke-width="{w}" stroke-linejoin="round" stroke-linecap="round"/>')
    w = np.linspace(0, 2*np.pi, 60)
    poly(q(np.c_[14.35+.75*np.sin(w), .98*np.sign(np.cos(w))*np.abs(np.cos(w))**.8]), '#1f1b1c')
    s.out.append('</g>')
    note(q([(9.75, -1.5)])[0], (cx-150, y+610), '白：贴着下唇', 'end')
    note(q([(8.5, .0)])[0], (cx+70, y+710), '中间近黑')
    note(q([(9.2, 1.0)])[0], (cx+110, y+640), '棕只有一条细边')


# ---------------------------------------------------------------- ears
def spin(side, angle):
    """Turns points of an ear, counted from HEAD, outwards about its upright axis. On the way the whole ear, with the white lock below it, slides up and back on the head and its lower end swings
    outwards: seen from the front it grows narrower and rises, and the tip of the lock rises most. The 3D rig turns its ears the same way."""
    a, b = np.radians(angle)*side, np.radians(ROLL*angle)*side
    o = AXIS*[1, side, 1]
    T = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])@np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return lambda p: (np.asarray(p, float)-o)@T.T+o+np.array([-BACK, OUT*side, UP])*angle


@contextmanager
def turned(angle):
    """The lines of the ear, turned: for the view from above, where a flat picture cannot be turned in space."""
    was = {k: A.LINES[k] for k in ('ear_band', 'ear_tuft', 'ear_front', 'ear_tip', 'ear_lock')}
    A.LINES.update({k: spin(1, angle)(v-A.HEAD)+A.HEAD for k, v in was.items()})
    try:
        yield
    finally:
        A.LINES.update(was)


DEPTH = {}


def ear(s, view, side, angle, own):
    """The ear of the head sheet, turned."""
    if not angle and view == 'side':
        return S.ear(s, view, side, own, True)
    if view == 'top':
        with turned(angle):
            return S.ear(s, view, side, own, True)
    f = spin(side, angle)
    if side not in DEPTH:
        DEPTH[side] = ear_depth(side)
    if view == 'front':
        def go(p):
            y, z = p[:, 0], p[:, 1]-A.HEAD[2]
            q = f(np.c_[DEPTH[side](y, z), y, z])
            return q[:, 1:]+A.HEAD[1:]
    else:                                           # what the front view shows of the ear, turned towards the eye
        go = lambda p: f(np.c_[DEPTH[side](p[:, 0], p[:, 1]-A.HEAD[2]), p[:, 0], p[:, 1]-A.HEAD[2]])[:, [0, 2]]+A.HEAD[[0, 2]]
    if view == 'front' and angle:                   # its black back comes into view beside the inner edge
        solids = rear.ears()
        solids = [(spin(1 if i < 3 else -1, angle)(v), t) for i, (v, t) in enumerate(solids)]
        bx = (-10.5, 10.5, -6, 4.8)
        _, _, _, K = U.look(U.turned(0), box=bx, h=.03, more=solids)
        g = at('front', region(K == (4 if side > 0 else 7), bx[0], bx[2], .03, .03)).difference(own['head'].buffer(.05))
        g = unary_union([h for h in each(g) if h.area > .3])
        s.fill(g, BLACK); s.line(cut(edge(g), None, at('front', region(np.isin(K, (2, 3, 5, 6)), bx[0], bx[2], .03, .03)).buffer(.12)), INK, 1.6)
    if view == 'side':
        patch = curve(np.r_[A.LINES['ear_black'], A.LINES['ear_black'][:1]][:, [0, 2]], 120)
        q = patch-A.HEAD[[0, 2]]                    # the turned ear drags the black fur of the head back a little, its upper edge more than its lower one
        patch[:, 0] -= np.interp(q[:, 1], (-3, 0, 2.5), (.72, .86, 1.5))*np.clip((8.2-q[:, 0])/2, 0, 1)*np.clip((q[:, 1]+5.6)/2.2, 0, 1)*np.tanh(angle/18)
        patch = Polygon(patch).buffer(0).intersection(unary_union([own['body'], own['head']]).buffer(-.1))
        rim_ = curve(A.flat(A.LINES['ear_front'], 'front', side), 70)          # the black fur of the head stays; the ear uncovers a narrow strip of it in front of the lock
        q = go(rim_)[12:]
        q = q+np.c_[.62*np.sin(np.pi/2*np.clip(np.linspace(0, 2.2, len(q)), 0, 1)), 0*q[:, 0]]
        q = curve(np.r_[q[::8], [q[-1]+[-.25, -1.1], q[-1]+[-.9, -2.2], q[-1]+[-1.6, -3.4]]], 90)
        patch = patch.intersection(Polygon(np.r_[q, [q[-1]-[9, 0], q[0]+[-9, 6], q[0]+[0, 6]]]).buffer(0))
        patch = max(each(patch.buffer(-.15).buffer(.15)), key=lambda h: h.area)
        s.fill(patch, BLACK)
        s.hair(cut(edge(patch), own['body'].buffer(-.4), None), lambda _: (-.8, -.6), .8, .35, .2, BLACK, 1.5)
        bx = (-2, 14, -6, 5)
        K = U.look(LOOK['side'], box=bx, h=.03, more=[(f(v), t) for v, t in rear.ears()[:3]])[3]
        g = at('side', region(np.isin(K, (2, 3, 4)), bx[0], bx[2], .03, .03))
        s.fill(g, BLACK)
        s.line(cut(edge(g), None, patch), INK, 1.8); s.line(cut(edge(g), patch, None), '#d8d0ca', 1.8, '10 7')
    with s.move(go):
        S.ear(s, 'front' if view == 'side' else view, side, own, True)
    if view == 'side':
        inner = np.array([(6.5, 21.6), (5.2, 22.2), (4.4, 23.5), (4.05, 24.6), (4.1, 25.1)])*[side, 1]
        over = Polygon(go(np.r_[rim_, inner])).buffer(0)
        s.fill(over.union(LineString(go(np.r_[rim_, inner[:1]])[-2:]).buffer(.06)).intersection(patch), BLACK)
        s.hair(cut(edge(patch), None, unary_union([Polygon(np.r_[go(rim_), [go(rim_)[-1]-[9, 0], go(rim_)[0]-[9, 0]]]).buffer(.2), box(A.HEAD[0]-9, 0, A.HEAD[0]+20, q[-1, 1]+1.6), Polygon(go(curve(A.flat(A.LINES['ear_band'], 'front', side), 90))).buffer(0).buffer(.5)])), lambda _: (-.45, -.9), .5, .3, .2, BLACK, 1.5)


DOWN = 22.4                                     # of the view from above, below the front view


def ears(s, x, y, k):
    s.k = k/A.SIZE
    gap = 28.8*k
    for i, angle in enumerate(TURNS):
        for view, dy in (('front', 0), ('side', 13.2*k), ('top', DOWN*k)):
            c = x+i*gap
            o = A.PIVOT[PLANE[view]]
            mid = np.array([0, A.HEAD[2]]) if view == 'front' else np.array([A.HEAD[0]+7.2, A.HEAD[2]]) if view == 'side' else np.array([A.HEAD[0]+8.5, 0])
            g = o+(mid-o)*A.SIZE
            if view == 'front':
                s.view(view, c-g[0]*s.k, y+g[1]*s.k)
            elif view == 'side':
                s.view(view, c+g[0]*s.k, y+dy+g[1]*s.k)
            else:                                   # the nose points down, as in the front view above it
                s.name, s.at, s.sign = 'top', (0, 0), 1
            p = S.shapes(view)
            own = S.of_head(p, view)
            if view == 'top':
                s.out.append(f'<g transform="translate({c:.1f} {y+dy+8.2*k:.1f}) rotate(90) translate({-g[0]*s.k:.1f} 0)">')
            s.own = True
            win = at(view, box(-10.6, -6.2, 10.6, 5.8) if view == 'front' else box(-2.2, -6.2, 16.4, 5.8) if view == 'side' else box(-1.0, -10.6, 15.4, 10.6))
            with s.inside(win):
                s.own = False
                with without('ear'), alone(view == 'front'):
                    S.draw(s, view, True)
                s.out = [o for o in s.out if 'id="fade"' not in o]
                s.own = True
                for side in (1, -1)[:1 if view == 'side' else 2]:
                    ear(s, view, side, angle, own)
            s.own = True
            for side in (1, -1)[:1 if view == 'side' else 2]:
                a = AXIS*[1, side, 1]+[-BACK*angle, OUT*side*angle, 0]+A.HEAD
                if view == 'top':
                    s.dot(a[:2], 8, RED)
                    way = lambda l, w: a[:2]+l*np.array([np.cos(np.radians(w)), side*np.sin(np.radians(w))])
                    s.line([a[:2], way(5.2, angle)], RED, 2.2, '10 7')
                    if angle:
                        s.line([a[:2], way(5.2, 0)], RED, 1.6, '4 6')
                        s.line([way(4.4, w) for w in np.linspace(0, angle, 24)], RED, 2.4)
                else:
                    u = a[PLANE[view][0]]
                    s.line([[u, A.HEAD[2]-2.6], [u, A.HEAD[2]+4.4]], RED, 2, '14 5 3 5')
                    if angle and (side > 0 or view == 'front'):          # where the tip of the ear stands at rest
                        z = A.HEAD[2]+TOP; w = (3.6 if view == 'front' else 3.0)
                        m = A.HEAD[0]+8.6 if view == 'side' else side*7.4
                        s.line([[m-w, z], [m+w, z]], RED, 1.8, '4 6')
            s.own = False
            if view == 'top':
                s.out.append('</g>')
                fade(s, c-11*k, y+dy-1.8*k, 22*k, 3.4*k, 'up')
            else:
                fade(s, c-11*k, y+dy+4.6*k, 22*k, 2.6*k, 'down')
                if view == 'side':
                    fade(s, c+6.6*k, y-6*k+dy, 3.4*k, 14*k)
            if i == 0:
                s.text(x-11.1*k, y+dy-(1.0 if view == 'top' else 4.6)*k, dict(front='正面', side='侧面（左）', top='俯视')[view], 26, SOFT)
        t = f'往外转 {angle} 度' if angle else '朝前（平时）'
        s.text(x+i*gap, y+DOWN*k+16.4*k, t, 28, anchor='middle', bold=True)
        v = np.vstack([q for q, _ in rear.ears()[:2]])
        rim = spin(1, angle)(rear.ears()[0][0])
        up = max(spin(1, angle)(v)[:, 2])-max(v[:, 2])
        print('ear', angle, 'width seen from the front %.1f cm, higher by %.1f' % (np.ptp(rim[:, 1])*A.SIZE, up*A.SIZE))
        s.text(x+i*gap, y+DOWN*k+16.4*k+38, f'从正面看宽 {np.ptp(rim[:, 1])*A.SIZE:.1f}'+(f'，耳尖高了 {up*A.SIZE:.1f}' if angle else ''), 24, RED, 'middle')


NOTES = ('眼皮：闭上时是一条深色线，在睁眼时的中心附近，外角比内角高约 5 毫米；上面的毛和额头同色，只有内眼角那半边贴着线的一窄条发暗。两张贝果闭眼照片和一张侧面照片一致。左右眼可以不一样。',
         f'张嘴：两张侧面照片量到 10 度和 24 度，贝果打哈欠的正面视频推算 22 到 33 度，图上全开取 {M.FULL} 度。下颌整块绕转轴转，长度不变；下唇是软的，从嘴角到下巴前端连成一条弧线，比牙床垂得低，露出粉色内侧。',
         '脸上的白毛：白脸颊和嘴套的白都长在上颌一侧，张嘴时不动；只有下巴的白跟着下颌走。两块白在嘴角碰到一点，嘴角后面直接是棕毛；下巴的白是贴着下嘴唇的一圈，宽约 1.1 厘米，到嘴角收尖，不往嘴角后面伸，照侧面、正面的哈欠照片和下颌底面的画面。从正面看到的下唇两边的白是毛翻过唇沿朝上的那一面，见下唇剖面。下唇边是一圈裸露的黑皮，正中往下有一小块深色皮肤，长着又短又稀的黑毛，两边的长白毛插进来，没有硬边。上唇的白毛只在唇外面，一直到上嘴角；黑边里面没有毛。',
         '牙和下颌：牙的大小按一具雄性头骨标本（密歇根大学 114841 号），牙列往后上翘的角度和转轴按另一具带下颌的头骨扫描（NSMT-M13747），跟侧面照片里露出的下牙相差约 2 毫米。舌根留在喉咙里，只有舌头前部跟着下颌下去。',
         '耳朵：每只单独转，大约四分之一秒转完；耳朵和耳下白毛是一整块，一起动。它绕耳根靠头顶前缘的竖轴往外转，同时整体往上、往后滑，下端往外摆，所以正面看变窄、变高，白毛的尖往外翘起。耳背的黑毛跟着耳朵走；耳后头上的黑毛不转，只被往后带一点，转 17 度时上缘约 1.2 厘米、下缘约 0.6 厘米，白毛前面露出一窄条黑。依据是贝果头不动、只转一只耳朵的画面，正面和侧面各两帧。贝果的画面里没有耳朵往后倒的，打哈欠时也没有。',
         '估计、没有直接量到的：软腭和喉咙的形状、伸舌头的长度。')


def lines(text, wide=146):
    """The text in lines of at most `wide` Chinese characters; a Latin letter or digit counts about half."""
    out, n = [''], 0
    for c in text:
        n += 1 if ord(c) > 0x2e80 else .55
        if n > wide and c not in '，。；：）、':
            out.append('　　')
            n = 3
        out[-1] += c
    return out


def page(stem='14-face'):
    s = Face(3900, 8400, 50)
    s.text(60, 66, '表情图：眼皮、张嘴、口腔、牙、耳朵转动', 36, bold=True)
    s.text(60, 106, '嘴缝以上、眼皮以外都是头部五视图原样；会动的部分在同一个头上变形，所以正面、侧面、剖面的位置互相对得上。单位厘米。红色是尺寸和转轴。', 23, SOFT)
    eyes(s, 100, 150, 165)
    mouths(s, 520, 1330, 49)
    s.raw(2452, 1604, 2510, 1664, SOFT, 1.6, '')
    s.text(2518, 1674, '下唇两边的白：朝上的面', 23, SOFT)
    s.text(2518, 1704, '见下面的下唇剖面', 23, SOFT)
    y = 2010
    s.text(470, y, '正中剖面 · 闭嘴', 28, anchor='middle', bold=True); section(s, 470, y+440, 70, 0, False)
    s.text(1330, y, '正中剖面 · 全开', 28, anchor='middle', bold=True); section(s, 1330, y+440, 70, M.FULL, True)
    s.text(2130, y, '上牙（从下往上看）', 28, anchor='middle', bold=True); arch(s, 2130, y+480, 92, M.UPPER, True)
    s.text(2830, y, '下牙（从上往下看）', 28, anchor='middle', bold=True); arch(s, 2830, y+480, 92, M.LOWER, False)
    s.text(3510, y, '伸舌头 · 侧面', 28, anchor='middle', bold=True); tongue_out(s, 3510, y+440, 72)
    lip_sections(s, 100, 2890)
    lip_middle(s, 100, 3850)
    lip_upper(s, 100, 4810)
    chin_below(s, 100, 4810)
    ears(s, 700, 5980, 43)
    for i, n in enumerate(sum(map(lines, NOTES), [])):
        s.text(100, 7945+i*46, n, 25)
    s.save(stem)


if __name__ == '__main__':
    page()
