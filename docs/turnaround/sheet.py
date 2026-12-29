"""Draws the four views of panda.py. Usage: sheet.py   writes 1-body.svg/png, 2-structure.svg/png, 3-head.svg/png beside itself."""
import os
from pathlib import Path
from contextlib import contextmanager
from functools import lru_cache
import numpy as np
import resvg_py
from scipy.interpolate import PchipInterpolator
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box
from shapely.ops import unary_union, linemerge
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()

HERE = Path(__file__).parent
# Name of the letters and the files that hold them: that of the Mac, or that of Windows with its bold letters in a file of their own.
FONT, FILES = 'Hiragino Sans GB', ['/System/Library/Fonts/Hiragino Sans GB.ttc']
if os.name == 'nt':
    FONT, FILES = 'Microsoft YaHei', [f'{os.environ.get("WINDIR", "C:/Windows")}/Fonts/{k}.ttc' for k in ('msyh', 'msyhbd')]
INK, SOFT, GUIDE, BUILD, BONE = '#2b2723', '#6d625a', '#9fb4c9', '#3d7fc0', '#c2502e'
RUST, PALE, DARK, WHITE, RING = '#efc9a6', '#f6e0c6', '#8a807b', '#fffdf8', '#e2ad80'
FAWN, LID = '#e3bd90', '#bb8a68'          # light brown brow above the eye, fold of the lower lid
BLACK = '#8a807b'
# Wool of the sole, the tan spot behind the toes and the wool on the toes: grey under the hind foot, browner under the forefoot
WOOL, SPOT, TOE = dict(fore='#c9b7a4', hind='#cfc9c1'), dict(fore='#d2ab88', hind='#e3c08d'), dict(fore='#dcc8b1', hind='#ddd3c3')
each = lambda g: [x for x in getattr(g, 'geoms', [g]) if not x.is_empty]


class Sheet:
    own = False

    def __init__(self, width, height, scale):
        self.w, self.h, self.k, self.out, self.rng = width, height, scale, [], np.random.default_rng(4)

    def view(self, name, x, y):
        """Following lines are in centimetres of this view, whose zero lies at (x, y) on the sheet."""
        self.name, self.at, self.sign, self.own = name, (x, y), A.VIEWS[name][2], False

    @contextmanager
    def head(self):
        """Inside, points are in the measure of the head tables and are drawn as large as the head is on the animal."""
        self.own = True
        yield
        self.own = False

    def px(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        if self.own:
            c = A.PIVOT[list(A.VIEWS[self.name][:2])]
            p = c+(p-c)*A.SIZE
        return np.c_[self.at[0]+self.sign*p[:, 0]*self.k, self.at[1]-p[:, 1]*self.k]

    def path(self, p, close=False):
        return 'M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in self.px(p))+('Z' if close else '')

    def fill(self, shape, colour, opacity=1):
        for g in each(shape):
            if g.geom_type == 'Polygon':
                self.out.append(f'<path d="{self.path(g.exterior.coords, True)}{"".join(self.path(r.coords, True) for r in g.interiors)}" fill="{colour}" fill-rule="evenodd" fill-opacity="{opacity}"/>')

    def line(self, p, colour=INK, width=2.2, dash='', opacity=1):
        for g in each(p) if hasattr(p, 'geom_type') else [p]:
            q = g.coords if hasattr(g, 'geom_type') and g.geom_type != 'Polygon' else g.exterior.coords if hasattr(g, 'geom_type') else g
            if len(q) > 1:
                self.out.append(f'<path d="{self.path(q)}" fill="none" stroke="{colour}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round" stroke-opacity="{opacity}"'
                                +(f' stroke-dasharray="{dash}"' if dash else '')+'/>')

    def hair(self, line, lay, long=.9, lift=.22, gap=.34, colour=INK, width=1.2, inside=None):
        """Short strokes that leave a line the way the coat lies: `lay` gives that direction at a point."""
        for g in each(line):
            n = int(g.length/gap)
            for s in (np.arange(n)+self.rng.random(n))*gap:
                a, b = np.array(g.interpolate(s).coords[0]), np.array(g.interpolate(min(s+.05, g.length)).coords[0])
                t = b-a
                if not t.any():
                    continue
                t = t/np.linalg.norm(t)
                d = np.asarray(lay(a), float)
                d = d/np.linalg.norm(d)
                t = t*np.sign(t@d or 1)
                out = np.array([-t[1], t[0]])
                if inside is not None and inside.contains(_point(a+.15*out)):
                    out = -out
                L = long*self.rng.uniform(.6, 1.25)
                m, e = a+.5*L*t+.30*lift*out*L, a+L*t+(lift+self.rng.normal(0, .06))*L*out
                a = a-.12*L*t
                p = self.px([a, m, e])
                self.out.append(f'<path d="M{p[0,0]:.1f} {p[0,1]:.1f}Q{p[1,0]:.1f} {p[1,1]:.1f} {p[2,0]:.1f} {p[2,1]:.1f}" fill="none" stroke="{colour}" stroke-width="{width*self.rng.uniform(.7,1.15):.2f}" stroke-linecap="round"/>')

    def dot(self, p, r=5, colour=BONE, hollow=False):
        x, y = self.px(p)[0]
        self.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{"white" if hollow else colour}" stroke="{colour}" stroke-width="2"/>')

    def ball(self, c, r, colour=BUILD):
        x, y = self.px(c)[0]
        self.out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r*self.k:.1f}" fill="none" stroke="{colour}" stroke-width="2.4"/>')

    def text(self, x, y, words, size=22, colour=INK, anchor='start', bold=False, halo=False):
        """`halo` puts a pale edge around the letters, for labels that lie on lines."""
        look = ' font-weight="bold"' if bold else ''
        edge = ' stroke="#fdfcf9" stroke-width="7" stroke-linejoin="round"'
        for more in ((edge, '') if halo else ('',)):
            self.out.append(f'<text x="{x:.0f}" y="{y:.0f}" font-family="{FONT}" font-size="{size}" fill="{colour}" text-anchor="{anchor}"{look}{more}>{words}</text>')

    def raw(self, x1, y1, x2, y2, colour=GUIDE, width=1.3, dash='7 6'):
        self.out.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{colour}" stroke-width="{width}"'+(f' stroke-dasharray="{dash}"' if dash else '')+'/>')

    def save(self, stem):
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}"><rect width="100%" height="100%" fill="#fdfcf9"/>'+''.join(self.out)+'</svg>'
        (HERE/f'{stem}.svg').write_text(svg, encoding='utf-8')
        (HERE/f'{stem}.png').write_bytes(bytes(resvg_py.svg_to_bytes(svg_string=svg, font_files=FILES, skip_system_fonts=True)))


def _point(p):
    from shapely.geometry import Point
    return Point(p)


def cut(line, keep=None, away=None):
    g = line if keep is None else line.intersection(keep)
    g = g if away is None else g.difference(away)
    g = unary_union([x for x in each(g) if 'Line' in x.geom_type])
    return linemerge(g) if g.geom_type == 'MultiLineString' else g


def edge(shape):
    return unary_union([LineString(g.exterior.coords) for g in each(shape)])


def shapes(view):
    p = dict(A.parts(view))
    legs = [v for k, v in p.items() if k[:4] in ('fore', 'hind')]
    trunk = unary_union([p['trunk'], p['tail']])
    if view in ('top', 'bottom'):
        trunk = trunk.buffer(5).buffer(-5)          # the rump runs into the tail without a corner
    trunk = A.round_off(trunk, 2.2 if view == 'side' else 1.2)
    if view == 'side':
        trunk = unary_union([trunk, p['head']]).buffer(1.8).buffer(-1.8).difference(box(48.5, 0, 70, 40)).union(p['head'])      # hair fills the nape and the throat
        body = unary_union([trunk, *legs])
        body = unary_union([body, body.intersection(box(36, 9, 48, 21)).buffer(2.6).buffer(-2.6)])      # chest into foreleg
        body = body.buffer(1.1).buffer(-1.1).difference(box(48.5, 0, 70, 40)).union(p['head'])
    else:
        body = unary_union([trunk, *legs])
        if view == 'front':                         # between the forelegs the end of the tail closes the outline: one level line
            low = p['tail'].bounds[1]
            body = body.union(box(-1.3, low, 1.3, low+2))
        else:
            body = body.buffer(2.5).buffer(-2.5)
        body = A.round_off(body, .5)
    p['body'], p['bulk'] = body, trunk
    return p


def of_head(p, view):
    """The outlines of a view in the measure of the head."""
    return {k: A.resized(g, view, 1/A.SIZE) for k, g in p.items()} | dict(head=A.head(view))


def curve(points, n=60):
    from scipy.interpolate import CubicSpline
    p = np.array(points, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return CubicSpline(s, p)(np.linspace(0, s[-1], n))


# Border between red and black fur, from the photographs of the animal in Chongqing: on the flank (x, z) and across the shoulders (y, z).
BORDER = [(43.9, 20.6), (43.2, 20.5), (42.2, 20.4), (41, 20.3), (39.4, 20.1), (36.5, 19.5), (33.5, 18.6), (30.5, 17.3), (28, 15.9), (25.5, 14.2), (22.5, 12.9), (18.57, 12.8), (14.5, 14.3), (10, 16.8), (5.5, 18.6), (1.8, 19.4)]
YOKE = [(-9.6, 16.6), (-8.4, 17.3), (-7.0, 18.6), (-5.6, 20), (-4, 20.9), (4, 20.9), (5.6, 20), (7.0, 18.6), (8.4, 17.3), (9.6, 16.6)]
NAPE = np.array([(2.9, 0, 2.7), (3.0, 3.5, 1.9), (3.3, 5.8, .2), (3.5, 6.8, -2.2), (3.6, 6.9, -4.0), (3.95, 6.85, -5.3), (4.9, 6.4, -6.45), (6.0, 5.7, -7.3), (7.2, 5.0, -8.0), (8.4, 4.1, -8.75), (9.6, 3.0, -9.15)])+A.HEAD      # back edge of the head
FOLDS = dict(elbow=[(30.9, 12.4), (31.4, 13.8), (32.6, 15.3)], shoulder=[(41.0, 11.6), (41.2, 13.2), (40.7, 15)], thigh=[(15.0, 12.9), (15.3, 14.4), (14.6, 16.3), (13.0, 17.9)])


# Tail of Beiguo (BV1jMUGzKE2c, 57.7-58.7 s), measured along the straightened tail: middle of each dark ring and how strong it is; way along the axis, the root is at 2.9.
# The two rings next to the root are faint. Behind the last one the tail darkens step by step to the black tip.
TAILRINGS = [(5.2, .3), (7.9, .4), (11.0, .75), (15.5, 1), (19.5, 1), (23.1, 1), (27.4, 1)]
RINGWIDE, DUSK, GOLD, TIP = 2.0, (29.4, 34.6), '#f3d3ab', '#8d807a'


def mix(a, b, t):
    a, b = [[int(c[i:i+2], 16) for i in (1, 3, 5)] for c in (a, b)]
    return '#'+''.join(f'{round(u+(v-u)*t):02x}' for u, v in zip(a, b))


def coat(at):
    """Colour of the tail at a distance along its axis."""
    if at >= DUSK[0]:
        return mix(mix(RUST, RING, .8), TIP, min(1, (at-DUSK[0])/(DUSK[1]-DUSK[0])))
    base = mix(RUST, GOLD, float(np.clip((at-6)/5, 0, 1)))       # the light bands turn golden away from the body
    for c, k in TAILRINGS:
        if abs(at-c) < RINGWIDE/2:
            return mix(base, RING, k)
    return base


def rings(s, view, p, soft=False):
    way, line = A.axis()
    r = np.interp(way, *A.TAIL.T)
    i, j, _ = A.VIEWS[view]

    def arc(at):
        q = min(np.searchsorted(way, at), len(way)-1)
        c, t = line[q][[i, j]], (line[q]-line[q-2])[[i, j]]
        t = t/np.linalg.norm(t)
        a = np.linspace(-np.pi/2, np.pi/2, 24)
        return c+r[q]*1.15*(np.sin(a)[:, None]*[-t[1], t[0]]+.08*np.cos(a)[:, None]*t)
    edges = sorted({3.5, *[c+e*RINGWIDE/2 for c, _ in TAILRINGS for e in (-1, 1)], *np.linspace(*DUSK, 25)})
    for a, b in zip(edges, edges[1:]+[None]):       # each colour runs on to the tip and the next one covers it, so no seams show
        s.fill(Polygon(np.r_[arc(a), [(-60, -20), (-60, 40)]]).buffer(0).intersection(p['tail']), coat(a+1e-3 if b is None else (a+b)/2))


def eye(s, view, side):
    ball, c = Polygon(A.flat(A.LINES['eye'], view, side)).buffer(0), A.flat(A.LINES['pupil'], view, side)[0]
    if view == 'side':
        from shapely import affinity
        ball = affinity.rotate(affinity.scale(_point(c).buffer(1, 40), .27, .49), 8)
    rim = ball.buffer(.17, join_style='round')
    if view == 'front':     # the lids: a heavier upper one, and dark points where they meet, the outer one longer
        from shapely import affinity
        ends = np.array([(2.86, -4.45), (1.36, -4.77)])*[side, 1]+[0, A.HEAD[2]]
        rim = unary_union([rim, affinity.translate(ball.buffer(.15), 0, .06), *[unary_union([ball.buffer(.14), _point(q).buffer(.03)]).convex_hull for q in ends]]).buffer(.12).buffer(-.12)
    s.fill(rim, '#1f1a18')
    s.fill(ball.buffer(-.02), '#4a2f22')
    from shapely import affinity
    s.fill(affinity.scale(_point(c).buffer(.27), .55 if view == 'side' else 1, 1).intersection(ball), '#120d0b')
    s.fill(affinity.scale(_point(c+[.05 if view == 'side' else .13, .16]).buffer(.09), .6 if view == 'side' else 1, 1), 'white')


def half(key):
    """Left half of a mark that runs across the middle, from its upper to its lower end."""
    q = A.LINES[key]
    n = len(q)
    k = next(i for i in range(n) if q[i, 1] <= 0 < q[(i+1) % n, 1])
    out = []
    while q[(k+1) % n, 1] > 0:
        k += 1
        out.append(q[k % n])
    out = np.array(out)
    return out if out[0, 2] > out[-1, 2] else out[::-1]


def ahead(view, key, head):
    """Part of the head that lies in front of a mark which runs across the middle."""
    q = half(key)
    if view == 'side':
        if key == 'nose':
            p = np.r_[curve(A.LINES['nose_side'][:, [0, 2]], 40), [(A.TIP+1, A.HEAD[2]-8.1), (A.TIP+1, A.HEAD[2]-6.0)]]
            return Polygon(p).buffer(0).intersection(head).buffer(-.05).buffer(.05)
        q = q[q[:, 2] > A.HEAD[2]-8.3][:, [0, 2]]
        h = A.HEAD[[0, 2]]
        p = np.r_[[q[0]+[.4, .03]], q, curve(h+[(11.3, -8.55), (11.05, -8.95), (10.55, -9.3), (9.95, -9.62), (9.6, -9.8)], 30), h+[(16, -9.8), (16, -4.7)]]     # on the chin the white runs back as far as from below
        return Polygon(p).buffer(0).buffer(.12).buffer(-.12).intersection(head)
    if key == 'muzzle':     # from above the steep forehead hides where the white begins: it shows from the front edge of the forehead on
        y = np.linspace(.2, 6, 90)
        x = [max(a for a in np.arange(9, 14.9, .04) if A.side_of(A.SKULL, a+A.HEAD[0], A.HEAD[2]-4.6, A.HEAD) >= b or a < 9.02) for b in y]
        e = np.c_[gaussian(x, 3)+A.HEAD[0], y]
        e = np.r_[[(e[0, 0]+.02, 0)], e]
        p = Polygon(np.r_[e, [(60, 6), (60, -6)], (e*[1, -1])[::-1]]).buffer(0)
        return p.intersection(head)
    if key == 'nose':       # the pad with its wing: seen from above its upper edge, from below its lower one
        q = (q[::-1] if view == 'bottom' else q)[:, :2]
        q = q[:np.argmax(q[:, 1])+1]
        p = np.r_[[(q[0, 0], 0)], q, [(q[-1, 0]+.05, 1.02), (60, 1.02), (60, -1.02), (q[-1, 0]+.05, -1.02)], (q*[1, -1])[::-1]]
        return Polygon(p).buffer(0).intersection(head).buffer(-.05).buffer(.1).buffer(-.05)
    q = q[:np.argmax(q[:, 1])+1]
    p = np.r_[[(q[0, 0]-.1, 0)], q[1:, :2], [(q[-1, 0], 9), (60, 9), (60, 0)]]
    p = Polygon(p).buffer(0)
    from shapely import affinity
    return unary_union([p, affinity.scale(p, 1, -1, origin=(0, 0))]).buffer(.33).buffer(-.6).buffer(.3).intersection(head)


def muzzle_front():
    """White of the upper lips and nose bridge above the mouth, and the white of the chin below it."""
    m = Polygon(A.flat(A.LINES['muzzle'], 'front')).buffer(0)
    q = A.flat(A.LINES['mouth'], 'front')
    edge_ = np.r_[(q*[-1, 1])[::-1], q[1:]]+[0, -.05]
    upper = Polygon(np.r_[[(-5, 40), (-5, q[-1, 1]-.5), (-2.8, q[-1, 1]-.5)], edge_, [(2.8, q[-1, 1]-.5), (5, q[-1, 1]-.5), (5, 40)]])
    return m.intersection(upper).buffer(.15).buffer(-.3).buffer(.15), A.tube(A.JAW, 'front', A.HEAD, False)


@lru_cache(None)
def from_above():
    """The surface of the head seen from straight above: place and part of every cell."""
    import surface as U
    x0, x1, y0, y1 = 6, 16, -7, 7
    _, _, P, K = U.look(np.eye(3), box=(x0, x1, y0, y1), h=.03)
    return x0, y0, .03, P, K


def top_mark(key, side):
    """What the forehead leaves to see from above of a mark of the front view."""
    from oblique import has, region
    from shapely import affinity
    x0, y0, h, P, K = from_above()
    q = Polygon((A.LINES[key]-A.HEAD)[:, 1:]).buffer(0)
    m = (K == 0) & (P[..., 0] > 9) & has(q, P[..., 1]*side, P[..., 2])
    return affinity.translate(region(m, x0, y0, h), *A.HEAD[:2])


@lru_cache(None)
def mixed():
    """Hairs of the pale patch over the outer half of the eye, left side: mostly brown at its inner end, white outside, all lying outwards."""
    rng, L = np.random.default_rng(3), A.LINES['fawn']
    form = lambda y, z: np.stack([y*0+1, y, z, y*y, y*z, z*z], -1)
    c = np.linalg.lstsq(form(*L[:, 1:].T), L[:, 0], rcond=None)[0]
    inside, out = Polygon(L[:, 1:]).buffer(-.03), []
    while len(out) < 54:
        q = rng.uniform(L[:, 1:].min(0), L[:, 1:].max(0))
        if inside.contains(Point(q)):
            p = q+np.linspace(0, 1, 5)[:, None]*[rng.uniform(.28, .46), rng.uniform(-.09, .02)]
            white = rng.random() < np.interp(q[0], (1.9, 2.3, 2.75), (.15, .5, .85))
            out.append((WHITE if white else '#a8744a', np.c_[form(*p.T)@c, p]))
    return out


def face(s, view, side, big=False):
    f = lambda k: Polygon(A.flat(A.LINES[k], view, side)).buffer(0)
    w = 1.7 if big else 1.1
    if view == 'top':       # the forehead hides cheeks, tear marks and eyes from above
        for k, c in (('brow', WHITE), ('fawn', FAWN)):
            g = unary_union([g for g in each(top_mark(k, side)) if g.area > .03])
            if not g.is_empty:
                s.fill(g, c); s.line(g, SOFT, w)
        for k in ('cheek', 'eye'):
            s.line(f(k).convex_hull, INK if k == 'eye' else SOFT, w*(1.2 if k == 'eye' else .9), '7 5' if big else '4 3')
        return
    white = unary_union(muzzle_front()) if view == 'front' else ahead(view, 'muzzle', A.head(view)) if view == 'side' else Polygon()
    tear = f('tear').difference(white)
    s.fill(tear, '#c98a5c', .75); s.line(tear, SOFT, w*.8)
    for k in ('cheek', 'brow'):
        if view != 'bottom' or k == 'cheek':
            g = f(k).intersection(A.head(view).buffer(-.05)).difference(unary_union(muzzle_front())) if view == 'front' else f(k)
            s.fill(g, WHITE); s.line(g, SOFT, w)
    if view != 'bottom':
        s.fill(f('fawn'), FAWN, .8); s.line(f('fawn'), SOFT, w*.5)
        for colour, q in mixed():
            s.line(A.flat(q, view, side), colour, w*(1.2 if big else .8))
        s.fill(f('lid'), LID); s.line(f('lid'), SOFT, w*.8)
        s.line(curve(A.flat(A.LINES['crease'], view, side), 12), SOFT, w)
        eye(s, view, side)


LIP = '#4f4642'
PATCH = ((.62, .66, .75),)                       # black fur below the middle of the lower lip: half width, depth from the mouth line, strength
RIM = .75                                        # strength of the bare dark rim of the lower lip


@lru_cache(None)
def chin_patch(view):
    """The black fur below the middle of the lower lip, the same patch as in the open mouth."""
    import mouth as M
    import surface as U
    from oblique import region
    from shapely import affinity
    box_ = dict(front=(-3, 3, -11, -6), side=(9, 15, -11, -6), bottom=(9, 15, -3, 3))[view]
    R = dict(front=[[0, 1, 0], [0, 0, 1], [1, 0, 0]], side=[[1, 0, 0], [0, 0, 1], [0, 1, 0]], bottom=[[1, 0, 0], [0, 1, 0], [0, 0, -1]])[view]
    _, K, P = [U.look(np.array(R, float), box=box_, h=.02)[i] for i in (0, 3, 2)]
    d = -M.above(np.nan_to_num(P.reshape(-1, 3), nan=-99)).reshape(P.shape[:2])
    on = (K >= 0) & (P[..., 0] > 11.9) & (d > 0)
    c = A.HEAD[dict(front=[1, 2], side=[0, 2], bottom=[0, 1])[view]]
    return [affinity.translate(region(on & (d < q*(1-(abs(P[..., 1])/w)**2)), box_[0], box_[2], .02, .03), *c) for w, q, _ in PATCH]


SHUT = True              # the expression sheet leaves the line of the closed mouth out


def nose(s, view, head, big=False):
    w = 1.7 if big else 1.1
    n = Polygon(A.flat(A.LINES['nose'], view)).buffer(0) if view == 'front' else ahead(view, 'nose', head)
    s.fill(n, '#2a2523'); s.line(n, INK, w)
    if view == 'front':
        for k in (1, -1):
            s.fill(A.nostril(view, k), '#0a0807')
            s.line(curve(np.array([(.33, -7.33), (.43, -7.2), (.6, -7.11), (.82, -7.09)])*[k, 1]+[0, A.HEAD[2]], 20), '#8b7f79', w)
        s.line([(0, 17.55), (0, 16.85)], '#5a504b', w)
        if not SHUT:
            return
        lip = [curve(A.flat(A.LINES['mouth'], view, k)) for k in (1, -1)]
        rim = [curve(A.flat(A.LINES['underlip'], view, k), 30) for k in (1, -1)]
        dark = unary_union([Polygon(np.r_[lip[1][:34][::-1], lip[0][1:34], rim[0][::-1], rim[1][1:]]).buffer(0), *chin_patch(view)])
        s.fill(dark, LIP, RIM)                                  # bare rim of the lower lip and the black fur below its middle
        s.line(A.flat(A.LINES['groove'], view), INK, w*1.5)
        for q, r in zip(lip, rim):
            s.line(q, INK, w*1.5); s.line(cut(LineString(r), None, dark.buffer(-.03)), SOFT, w*.8)
        z = A.HEAD[2]
        chin = A.tube(A.JAW, 'front', A.HEAD, False)
        low = cut(edge(chin), box(-1.5, 0, 1.5, z-9.05), None)
        for g in each(low):                     # brown tips along the lower edge, where the white meets the black throat
            for t in s.rng.uniform(.02, .98, 30 if big else 8):
                a = np.array(g.interpolate(t, normalized=True).coords[0])+[0, .05]
                s.line(curve([a, a+[a[0]*.05, -.1], a+[a[0]*.16, -s.rng.uniform(.14, .32)]], 6), '#8a6244', w*.55)
    elif view == 'side':
        q = A.HEAD[[0, 2]]
        s.fill(A.nostril(view), '#0a0807')
        s.line(curve(q+[(14.92, -7.13), (14.76, -7.08), (14.56, -7.11)], 20), '#8b7f79', w)
        if not SHUT:
            return
        lip, rim = curve(A.flat(A.LINES['mouth'], view)), curve(A.flat(A.LINES['underlip'], view), 30)
        i = lip[:, 1].argmin()                                  # in front the near lip hides the notch below the nose: the line runs straight on to the outline
        ahead_ = head.intersection(LineString([(q[0]+12, lip[i, 1]+.04), (q[0]+20, lip[i, 1]+.04)])).bounds[2]
        lip = curve(np.r_[[(ahead_, lip[i, 1]+.04)], lip[i+2::6], lip[-1:]], 60)
        s.fill(unary_union([Polygon(np.r_[lip[:52], rim[::-1]]).buffer(0), *chin_patch(view)]).intersection(Polygon(np.r_[lip, [(lip[-1, 0], 0), (99, 0), (99, lip[0, 1])]]).buffer(0)).intersection(head.buffer(-.02)), LIP, RIM)       # bare rim of the lower lip and the black fur below its middle
        s.line(lip, INK, w*1.4)
    elif big:
        for k in (1, -1):
            s.fill(A.nostril(view, k).intersection(n), '#0a0807')


def plush(s, line, off, flow, w, gap=.07, long=.2, colour=INK, field=None):
    """Outline of thick soft hair: a fine line, and short hairs that lean the way the coat runs. `field` gives, at a point, the share by which another direction takes over, and that direction."""
    s.line(line, SOFT, w*.8)
    for g in each(line):
        n = max(int(g.length/gap), 2)
        for i in range(n):
            q = np.array(g.interpolate((i+s.rng.random())/n, normalized=True).coords[0])
            d = off(q)
            d = d/max(np.linalg.norm(d), 1e-6)
            d = d+flow(q)*s.rng.uniform(.5, 1.3)
            d = d/np.linalg.norm(d)
            if field is not None:
                k, e = field(q)
                d = d*(1-k)+e*k
                d = d/max(np.linalg.norm(d), 1e-6)
            L = long*s.rng.uniform(.5, 1.5)
            s.line(curve([q-d*L*.6, q-d*L*.1, q+d*L*.55], 6), colour if i % 3 == 0 else SOFT, w*s.rng.uniform(.5, .85))


def slope(z, foot, tip):
    """How far the hairs below the ear point down, in radians: level at the foot of the ear, about 32 degrees at the tip of the tuft."""
    return np.radians(np.interp((foot-z)/max(foot-tip, .1), [-.3, 0, .5, 1], [0, 0, 5, 32]))


def lean(t):
    """Direction of the hairs under the ear going outwards, in degrees, + is upwards; t runs from the end of the short arm (0) to the tip of the tuft (1).
    Inside the ear nearly level, the tips a little lower, as in four pictures of Beiguo; below the ear level, as in the designer's review."""
    return np.interp(t, [.05, .2, .32, .53, .85, 1], [16, 10, 2, -4, -14, -32])


FALL = np.array([(21.8, 31), (22.3, 25), (22.7, 19), (23.1, 15), (23.7, 13), (24.2, 18), (24.6, 24), (25.1, 30), (25.6, 33), (26.4, 28), (27.2, 5)])


def fall(z):
    """How far the pale hairs from the lower arm of the ear to the tip of the tuft point down on their way outwards, in degrees, at a height in the front view.
    One field without a seam: the arrows of the review of head sheet 9, both ears averaged; the close-up of Beiguo's ear runs the same way."""
    return np.interp(z+earmove.down, *FALL.T)


def wisps(view, side):
    """The tuft as a brush: a core, and strands that leave its outer side and end in points."""
    down = A.flat(A.LINES['ear_tuft'], view, side)
    if view == 'front':         # a clear outline with a waist and one corner; only short tips leave it
        lock = A.flat(A.LINES['ear_lock'], view, side)
        g = [Polygon(np.r_[curve(lock[:7], 50), curve(lock[6:10], 24), lock[10:]]).buffer(0)]
        rim, low = curve(lock[:7], 50), curve(lock[6:10], 24)
        for i, L in ((24, .16), (29, .22), (34, .18), (39, .26), (44, .22)):
            f = np.radians(np.interp(i, [20, 49], [8, 30]))
            c, d = rim[i], np.array([side*np.cos(f), -np.sin(f)])
            n = np.array([-d[1], d[0]])
            g.append(Polygon([c-n*.13-d*.2, c+d*L, c+n*.13-d*.2]).buffer(0))
        for i, L in ((4, .2), (9, .15), (14, .18)):
            f = np.radians(40)
            c, d = low[i], np.array([side*np.cos(f), -np.sin(f)])
            n = np.array([-d[1], d[0]])
            g.append(Polygon([c-n*.12-d*.2, c+d*L, c+n*.12-d*.2]).buffer(0))
        return unary_union(g)
    axis = LineString(down)
    k = int(len(down)*.72)
    c = [_point(q).buffer(r) for q, r in zip(down[:k], np.interp(np.linspace(0, 1, len(down)), *A.TUFT.T)[:k])]
    core = unary_union([unary_union(q).convex_hull for q in zip(c, c[1:])])
    way = down[-1]-down[0]
    long = np.linalg.norm(way)
    way = way/max(long, 1e-6)
    out = np.array([side, 0.]) if view == 'front' else np.array([-1., 0]) if view == 'side' else np.array([-.35, side*(-1 if view == 'bottom' else 1)])
    g = [core]
    for i, t in enumerate(np.linspace(.12, .86, 7) if view != 'side' else np.linspace(.35, .75, 3)):
        c = np.array(axis.interpolate(t*.9, normalized=True).coords[0])
        mix = {'front': .52+.42*t, 'side': .8+.2*t}.get(view, .55)
        d = way*mix+out*(1-mix)
        if view == 'front':
            f = slope(c[1], down[0][1], down[-1][1])*1.35
            d = np.array([side*np.cos(f), -np.sin(f)])
        d = d/np.linalg.norm(d)
        nrm = np.array([-d[1], d[0]])
        r = np.interp(t*.9, *A.TUFT.T)
        L = r*.95+(.85 if i % 2 else .5)*(1.1-.35*t)*(.45 if view in ('top', 'bottom') else .7)       # the tuft ends as far from the middle as in the front view
        if view == 'front':
            L = r*(1.05+.35*t)+(.22, .5, .3, .62, .34, .55, .3)[i]
        b = .27-.12*t
        e = c+d*L
        g.append(Polygon([c-nrm*b-d*.1, c+d*L*.6-nrm*b*.62, e, c+d*L*.6+nrm*b*.62, c+nrm*b-d*.1]).buffer(0))
    c, e = np.array(axis.interpolate(.55, normalized=True).coords[0]), down[-1]
    q = curve([c, (c+e)/2+out*.08, e], 12)          # the last strand is the tip
    nrm, r = np.array([way[1], -way[0]]), np.linspace(.42, .01, 12)[:, None]
    g.append(Polygon(np.r_[q+nrm*r, (q-nrm*r)[::-1]]).buffer(0))
    return unary_union(g)


def ear_back(s, view, side, shell, head, front, w):
    """The black back of the ear: one slope from the rim to the root, the same black as the fur of the head behind it.
    It has an outline only where it stands out from the head; the dashed line is where the slope of its fur comes down on the head."""
    s.fill(shell, BLACK)
    line = cut(edge(shell), None, head.buffer(-.04) if front is None else unary_union([head.buffer(-.04), front.buffer(.03)]))
    s.line(line, INK, w*.8)
    was = s.rng.bit_generator.state             # the other hairs of the sheet stay as they are
    s.hair(line, lambda _: (-.9, -.45), .3, .14, .2, INK, w*.45)
    root = LineString(A.flat(A.LINES['ear_root'], view, side))
    s.line(root if front is None else root.difference(front), '#d9cfc5', w*.6, '9 7')
    s.rng.bit_generator.state = was


def ear(s, view, side, p, big=False):
    """A white band bent like the handle of a walking stick, dark between its arms, black behind; a small tuft goes on from its long arm."""
    w, dn = 2.6 if big else 1.8, earmove.down
    band, hollow, shell, tuft = A.band(view, side), A.hollow(view, side), A.shell(view, side), wisps(view, side)
    mid, down = (A.flat(A.LINES[k], view, side) for k in ('ear_band', 'ear_tuft'))
    ring, out = LineString(mid), 1 if view == 'side' else side
    way = (down[-1]-down[0])/max(np.linalg.norm(down[-1]-down[0]), 1e-6)

    def off(q):
        c = np.array(ring.interpolate(ring.project(_point(q))).coords[0])
        return q-c if np.linalg.norm(q-c) > 1e-3 else np.array([out, 0.])
    if view == 'side':       # black fur behind the ear, down to the neck
        patch = Polygon(curve(np.r_[A.LINES['ear_black'], A.LINES['ear_black'][:1]][:, [0, 2]], 120)).buffer(0).intersection(unary_union([p['body'], p['head']]).buffer(-.1))
        s.fill(patch, BLACK)
        s.hair(cut(edge(patch), p['body'].buffer(-.4), None), lambda _: (-.8, -.6), .8, .35, .2, BLACK, 1.5 if big else 1.1)
        ear_back(s, view, side, shell, unary_union([p['head'], p['body']]), unary_union([band, tuft]), w)
    elif view in ('top', 'bottom'):
        ear_back(s, view, side, shell, unary_union([p['head'], p['bulk']]), None, w)
    def comb(q):
        f = np.radians(fall(q[1])+s.rng.normal(0, 4))
        return np.array([side*np.cos(f), -np.sin(f)])
    s.fill(tuft, WHITE)
    s.line(cut(edge(tuft), None, unary_union([band.buffer(-.05), box(-20, 23.3-dn, 20, 40)]) if view == 'front' else band.buffer(-.05)), INK, w*.42)
    s.fill(band, WHITE)
    if view == 'front':
        # Inside: cream at the edge, then grey, darkest under the short arm. The dark goes on down along the brown fur and fades out at the waist; the pure white begins only there.
        brown = LineString(A.flat(A.LINES['ear_front'], view, side))
        x = np.array([side, 0.])
        # Below the hollow pale hair runs along the lower edge of the ear, flat on the head, out to the tip of the tuft.
        foot, start, tip = mid[-1], mid[0], down[-1]
        top = curve([start+x*.42+[0, -.05], start+x*.95+[0, .22], start+x*1.6+[0, .2], foot-x*.75+[0, .75], foot-x*.3+[0, .8]], 40)
        low = curve([start+x*.32+[0, -.45], start+x*.75+[0, -1.2], start+x*1.6+[0, -2.05], start+x*2.8+[0, -3.0], tip+[-side*.12, .02]], 60)
        under = Polygon(np.r_[top, foot[None], tip[None], low[::-1]]).buffer(0)
        go = tip-start
        share = lambda q: float((q-start)@go/(go@go))
        nrm = np.array([-go[1], go[0]])/np.linalg.norm(go)
        # One soft shade for the hollow and the place under it: darkest beside the short arm, white towards the long arm and the tuft.
        # Next to the short arm the hairs are thin and the shade shows between them.
        inner = hollow.buffer(-.2)
        whole = unary_union([inner, unary_union([under, hollow]).difference(band.buffer(-.1))]).buffer(.04).buffer(-.04)
        whole = whole.difference(box(-20, 0, 20, foot[1]-.35).difference(tuft.buffer(-.03)))      # further down only the hairs themselves are white
        wall = unary_union([edge(whole).intersection(band.buffer(.12)), edge(inner).intersection(band.buffer(.12))])      # where it meets the white band: the shade fades there
        long_arm = LineString(mid[int(len(mid)*.45):])
        x0, y0, x1, y1 = whole.bounds
        h = .06
        gx, gy = np.arange(x0-.3, x1+.3, h), np.arange(y0-.3, y1+.3, h)
        v, m = np.zeros((len(gy), len(gx))), np.zeros((len(gy), len(gx)))
        for r, b in enumerate(gy):
            for c, a in enumerate(gx):
                q = _point((a, b))
                if whole.contains(q):
                    m[r, c] = 1
                    away = np.clip((long_arm.distance(q)-.5)/.95, 0, 1)
                    d = hollow.exterior.distance(q) if hollow.contains(q) else 0
                    below = np.interp(share(np.array([a, b])), [0, .2, .36, .52, .68], [.62, .56, .36, .12, 0])*away
                    high = b-A.HEAD[2]+dn
                    below = max(below, .95*np.interp(high, (-1.5, -.6, .5), (0, .55, 1))*np.clip(1.25-brown.distance(q)/np.interp(high, (-1.3, .3), (.5, 1.7)), 0, 1))
                    soft = np.clip(wall.distance(q)/.42, 0, 1)
                    v[r, c] = max(.14+.95*np.clip(d/.85, 0, 1)**.8*(.35+.65*away) if d else 0, below)*(.12+.88*soft*soft*(3-2*soft))*np.clip((b-foot[1]+.45)/.8, 0, 1)
        from scipy.ndimage import gaussian_filter
        v = gaussian_filter(v, .13/h)/np.maximum(gaussian_filter(m, .13/h), .05)
        tone = np.array([(250, 244, 234), (224, 215, 203), (176, 169, 162), (122, 116, 112), (76, 72, 70)], float)
        s.fill(whole, '#fdf9f2')
        for k in np.linspace(.04, .96, 22):
            cells = [box(gx[c]-h*.55, gy[r]-h*.55, gx[c]+h*.55, gy[r]+h*.55) for r, c in zip(*np.nonzero((v > k) & (m > 0)))]
            if cells:
                g = unary_union(cells).buffer(.09).buffer(-.09).intersection(whole)
                s.fill(g, '#%02x%02x%02x' % tuple(int(np.interp(k*4, range(5), tone[:, i])) for i in range(3)))

        def strand(a, L, more=0.):
            q = [np.array(a, float)]
            for _ in range(8):
                t = share(q[-1])
                k = np.clip((t-.25)/.3, 0, 1)
                f = np.radians(lean(t)*(1-k)-fall(q[-1][1])*k+more)
                q.append(q[-1]+np.array([side*np.cos(f), np.sin(f)])*L/8)
            return np.array(q)
        area = unary_union([band, tuft, hollow, under]).buffer(.03)
        n = 120 if big else 26
        for i in range(n):                  # roots along the lower edge and the forehead side of the ear
            t = (i+s.rng.random())/n
            u = s.rng.random()**1.6*.8
            a = low[int(t*56)]*(1-u)+top[int(min(t*.9, .99)*39)]*u
            q = strand(a, s.rng.uniform(.7, 1.35), s.rng.normal(0, 5))
            if np.linalg.norm(tip-a) > .7 and (a[1] > foot[1]-.35 or tuft.contains(LineString(q))) and not band.buffer(-.3).intersects(_point(q[-1])) and area.contains(LineString(q)):
                d = share(a)
                if d > .5:
                    s.line(q, ('#ffffff', '#d3c6b6', '#b5a797')[i % 3], w*.36)
                elif i % 2:                     # thin and few, or they would stand out from the dark
                    s.line(q, '#c9c1b8' if i % 4 == 1 else '#a59c94', w*s.rng.uniform(.25, .42))
        for i in range(12 if big else 4):   # a few reach from the inner side of the short arm over the hollow
            a = np.array(ring.interpolate(s.rng.uniform(0, .2), normalized=True).coords[0])+x*.38
            q = strand(a, s.rng.uniform(.6, 1.15), s.rng.normal(0, 3))
            if not band.buffer(-.12).intersects(LineString(q[2:])):
                s.line(q, '#ddd6cd' if i % 3 else '#b3a99f', w*.34)
    if view == 'side':       # the short arm stands in front and shows its shaded inner side
        n = len(mid)
        inner = unary_union([_point(q).buffer(r) for q, r in zip(mid[:n//2], np.interp(np.linspace(0, .5, n//2), *A.BAND.T))]).intersection(band)
        far = unary_union([_point(q).buffer(.62) for q in mid[int(n*.42):]])
        g = inner.difference(far).buffer(-.06).buffer(.06)
        s.fill(g, '#cfc6bd')
        e = cut(edge(far), g.buffer(.05), None)
        s.line(e, SOFT, w*.4)
    # A shade of beige at the end of the long arm; there the plush ends and the longer, purer white tuft begins.
    if view != 'bottom':
        n = 40 if big else 8
        for i in range(n):
            a = np.array(ring.interpolate(s.rng.uniform(.86, 1), normalized=True).coords[0])+s.rng.uniform(-.55, .55, 2)
            if band.contains(_point(a)) and (view != 'front' or a[1] > down[0][1]+.45):
                s.line([a, a+(comb(a)*.3 if view == 'front' else way*.22+s.rng.normal(0, .05, 2))], '#cdb391', w*.4)
    if view == 'front':      # one outline from the ear down the waist to where the points of the tuft begin
        rim = cut(edge(band.union(tuft).buffer(.05).buffer(-.05)), box(-20, 23.3-dn, 20, 40), unary_union([hollow.buffer(.02), under.difference(tuft.buffer(.1)), box(min(side*4.9, side*(6.6+dn)), 20-dn, max(side*4.9, side*(6.6+dn)), 25.7-dn)]))
        rim = unary_union([g for g in each(rim) if g.length > .3])
    else:
        rim = cut(edge(band), None, tuft.buffer(-.08))

    def flow(q):
        t = ring.project(_point(q))
        e = np.array(ring.interpolate(min(t+.1, ring.length)).coords[0])-np.array(ring.interpolate(max(t-.1, 0)).coords[0])
        return e/max(np.linalg.norm(e), 1e-6)*(1 if t > ring.length*.35 else -.4)
    plush(s, rim, off, flow, w*.6, *((.06, .24) if big else (.2, .3)), field=(lambda q: (np.clip((26.2-dn-q[1])/1.4, 0, 1)*(abs(q[0]) > 5.5), comb(q))) if view == 'front' else None)
    if view == 'front':
        inside = cut(edge(band), hollow.buffer(-.02), under.buffer(.05))
        for g in each(inside):
            n = int(g.length/(.12 if big else .3))
            for i in range(n):
                q = np.array(g.interpolate((i+s.rng.random())/n, normalized=True).coords[0])
                d = off(q)/max(np.linalg.norm(off(q)), 1e-6)
                s.line([q-d*.3, q+d*s.rng.uniform(.05, .3)], '#fbf6ec' if i % 3 else '#b7a898', w*.4)
    if big:
        for i in range(60):                 # a few hairs inside the plush
            t = s.rng.random()
            q = np.array(ring.interpolate(t, normalized=True).coords[0])
            e = np.array(ring.interpolate(min(t+.02, 1), normalized=True).coords[0])-np.array(ring.interpolate(max(t-.02, 0), normalized=True).coords[0])
            nrm = np.array([-e[1], e[0]])/max(np.linalg.norm(e), 1e-6)
            nrm = nrm*np.sign(nrm@off(q+nrm*.1))
            if view == 'front' and hollow.contains(_point(q+nrm*.2)):
                nrm = -nrm
            a = q+nrm*s.rng.uniform(-.1, .35)
            s.line([a, a+nrm*.18+e/max(np.linalg.norm(e), 1e-6)*.05], '#cbbfb1', w*.3)
    # Hairs of the tuft: outwards at its root, turning down towards the tip.
    axis = LineString(down)
    n = 0 if view == 'front' else 42 if big else 11
    o = np.array([side, 0.]) if view == 'front' else np.array([-1., 0]) if view == 'side' else np.array([-.35, side*(-1 if view == 'bottom' else 1)])
    for i in range(n):
        t = (i+s.rng.random())/n
        mix = {'front': .52+.42*t, 'side': .8+.2*t}.get(view, .55)
        d = way*mix+o*(1-mix)
        d = d/np.linalg.norm(d)
        a = np.array(axis.interpolate(t*.9, normalized=True).coords[0])+np.array([-d[1], d[0]])*np.interp(t*.9, *A.TUFT.T)*s.rng.uniform(-.75, .75)
        q = curve([a, a+d*.3+[0, .02], a+d*s.rng.uniform(.5, .9)], 8)
        if tuft.buffer(.12).contains(LineString(q)):
            s.line(q, '#a3968b' if i % 3 else SOFT, w*.3)
    if view == 'front':
        coat = unary_union([band, tuft]).intersection(box(-20, 20-dn, 20, 26.4-dn)).buffer(-.03)       # from the lower arm to the tip the pale hairs are one coat
        x0, y0, x1, y1 = coat.bounds
        for i in range(620 if big else 90):
            q = [np.array([s.rng.uniform(x0, x1), s.rng.uniform(y0, y1)])]
            if s.rng.random() > np.interp(q[0][1]+dn, [24.6, 26.3], [1, .15]):
                continue
            L, e = s.rng.uniform(.4, .95), s.rng.normal(0, 3)
            for _ in range(8):
                f = np.radians(fall(q[-1][1])+e)
                q.append(q[-1]+np.array([side*np.cos(f), -np.sin(f)])*L/8)
            if coat.contains(LineString(q)):
                s.line(np.array(q), ('#b3a698', '#cfc3b5', '#ddd3c7', '#a3968b')[i % 4], w*s.rng.uniform(.26, .42))
        rim_ = curve(A.flat(A.LINES['ear_front'], view, side), 70)
        inner = np.array([(6.5, 21.6), (5.2, 22.2), (4.4, 23.5), (4.05, 24.6), (4.1, 25.1)])*[side, 1]-[0, dn]
        s.fill(Polygon(np.r_[rim_, inner]).buffer(0).difference(band.difference(box(-20, 0, 20, 25.35-dn))), PALE)
        n = 110 if big else 26
        for i in range(n):
            t = (i+s.rng.random())/n
            k = min(int(t*69), 68)
            d = rim_[k+1]-rim_[k]
            d = d/np.linalg.norm(d)*.55+np.array([side*.8, .1])
            a = rim_[k]-d*.18
            L = s.rng.uniform(.22, .42)
            s.line(curve([a, a+d*L*.5+[0, .02], a+d*L], 8), '#a5774f' if i % 3 else '#7d5a3e', w*.4)
    if view == 'side':                      # the fur of the head laps over the inner side of the tuft: it lies on the head
        inwards = np.array([1., 0]) if view == 'side' else np.array([-side, 0.])
        n = 40 if big else 12
        for i in range(n):
            t = (i+s.rng.random())/n
            q = np.array(axis.interpolate(t*.85, normalized=True).coords[0])
            a = q+inwards*(np.interp(t*.85, *A.TUFT.T)+.35)+[0, .1]
            d = -inwards*.6+way*.8
            L = s.rng.uniform(.4, .7)
            s.line(curve([a, a+d*L*.5+[0, .03], a+d*L], 8), '#a5774f', w*.4)


def blob(c, a, b, turn=0.):
    from shapely import affinity
    return affinity.rotate(affinity.scale(_point(c).buffer(1, 32), a, b), turn, origin=tuple(c))


SPLAY = (-24, -7, -2, 2, 9)             # how far each toe points inwards or outwards, degrees


def paw(foot):
    """Outline of a paw from above and the five toes as (x, y, size, x of the front edge there), left side of the animal; the first toe is the innermost."""
    f = A.FOREFOOT if foot == 'fore' else A.HINDFOOT
    d = A.dense(f)
    whole = Polygon(np.r_[np.c_[d[:, 0], d[:, 2]+d[:, 3]], np.c_[d[:, 0], d[:, 2]-d[:, 3]][::-1]]).buffer(0)
    x1, c = f[-1, 0], f[-3, 2]
    T = [(x1-a, c-b, r) for a, b, r in (A.FORETOES if foot == 'fore' else A.HINDTOES)]
    palm = whole.intersection(Polygon([(0, -20), (T[0][0]-1.0, -20), (T[0][0]-.5, T[0][1]), (T[1][0]-.6, T[1][1]), (T[2][0]-.7, c), (T[4][0]-.2, T[4][1]), (T[4][0]-1.2, 20), (0, 20)])).buffer(-.9).buffer(.9)
    whole = unary_union([palm, *[blob((x+.05, y), 1.3*r, .72*r, SPLAY[k]) for k, (x, y, r) in enumerate(T)]]).buffer(1.5).buffer(-1.62).buffer(.12)      # wool fills the gaps between the toes: one rounded front edge with shallow notches
    return whole, T, c


def talon(x, y, r, out=0., long=1.):
    """A claw seen from above or below: broad root, sharp tip. `out` turns it away from the direction of the foot."""
    q = np.r_[curve([(-.2, -.15), (.35*long, -.14), (.95*long, 0)], 10), curve([(.95*long, 0), (.35*long, .14), (-.2, .15)], 10)]*r
    a = np.radians(out)
    return np.array([x, y])+q@np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def root(x, y, r, k):
    a = np.radians(SPLAY[k])
    return x+.05+1.02*r*np.cos(a), y+1.02*r*np.sin(a)


def underside(s, foot, put, w=1., n=0):
    """Sole of a left paw: wool all over and no bare pads. `put` carries (x, y) to the sheet; `n` is how many hairs show the wool."""
    from shapely.ops import transform
    whole, T, c = paw(foot)
    f = A.FOREFOOT if foot == 'fore' else A.HINDFOOT
    move = lambda g: transform(lambda x, y, z=None: tuple(put(np.c_[x, y]).T), g)
    show = lambda g, colour: s.fill(move(g), colour)
    for k, (x, y, r) in enumerate(T):           # claws first: their roots are under the fur
        q = put(talon(*root(x, y, r, k), r, SPLAY[k], .95))
        s.fill(Polygon(q), WHITE); s.line(np.r_[q, q[:1]], INK, 1.1*w)
    show(whole, DARK)
    back = f[0, 0]+(.75 if foot == 'fore' else .55)
    front = curve([(T[0][0]-1.1, c-3.4), (T[0][0]-.35, T[0][1]), (T[1][0]-1.15, T[1][1]), (T[2][0]-1.35, c), (T[4][0]-1.0, T[4][1]), (T[4][0]-1.7, c+3.4)], 40)
    wool = Polygon(np.r_[[(back, c-3.4)], front, [(back, c+3.4)]]).intersection(whole.buffer(-.45)).buffer(-.5).buffer(.5)
    show(wool, WOOL[foot])
    x0 = f[-1, 0]-(5.4 if foot == 'fore' else 4.25)       # measured on photographs of the soles
    spot = unary_union([blob((x0-.15, c-.1), .85, 1.35), blob((x0+.45, c), .8, .75)]).buffer(.8).buffer(-.8)       # a tan spot in the wool behind the toes
    show(spot, SPOT[foot])
    pads = [blob((x-.05, y), .68*r, .52*r, SPLAY[k]) for k, (x, y, r) in enumerate(T)]
    for g in pads:
        show(g, TOE[foot])
    flat = move(whole.buffer(-.15))
    for i in range(n):
        x, y = s.rng.uniform(f[0, 0], f[-1, 0]), s.rng.uniform(c-3.3, c+3.3)
        if whole.buffer(-.35).contains(_point((x, y))):
            L, a = s.rng.uniform(.2, .42), s.rng.normal(0, .16)
            s.line(put(np.array([(x, y), (x+L*.5, y+.5*a*L), (x+L, y+a*L)])), SOFT, .8*w*s.rng.uniform(.6, 1.1), opacity=.55)
    d = put(np.array([(0, 0), (1, 0)])); d = d[1]-d[0]
    for g in [*pads, spot]:
        s.hair(edge(move(g)), lambda _: d, .4, .15, .26 if n else .4, SOFT, .8*w)
    s.line(edge(move(whole)), INK, 1.6*w)
    return move(whole), [put(np.array([(x, y)]))[0] for x, y, _ in T], flat


def upperside(s, foot, put, w=1., hairy=True):
    """Back of a left paw from above: five furry toes, claws that do not draw in all the way."""
    from shapely.ops import transform
    whole, T, c = paw(foot)
    move = lambda g: transform(lambda x, y, z=None: tuple(put(np.c_[x, y]).T), g)
    for k, (x, y, r) in enumerate(T):
        q = put(talon(*root(x, y, r, k), r, SPLAY[k], 1.05))
        s.fill(Polygon(q), WHITE); s.line(np.r_[q, q[:1]], INK, 1.1*w)
    s.fill(move(whole), DARK); s.line(edge(move(whole)), INK, 1.6*w)
    for k, (x, y, r) in enumerate(T):           # the grooves between the toes
        for e in (1, -1):
            q = curve([(x-1.25*r, y+e*.42*r), (x-.4*r, y+e*.56*r), (x+.45*r, y+e*.42*r)], 16)
            q = LineString(q).intersection(whole.buffer(-.12))
            if not q.is_empty and 'Line' in q.geom_type:
                s.line(move(q), INK, 1.1*w, opacity=.75)
        s.line(put(curve([(x+.3*r, y-.2*r), (x+.48*r, y), (x+.3*r, y+.2*r)], 8)), INK, w)
    if hairy:
        d = put(np.array([(0, 0), (1, 0)])); d = d[1]-d[0]
        s.hair(move(cut(edge(whole), box(0, -9, T[0][0]-.6, 9).union(box(0, c+1, T[4][0]-.6, 9)))), lambda _: d, .5, .22, .3, INK, 1.0*w, move(whole))
    return move(whole), [put(np.array([(x, y)]))[0] for x, y, _ in T]


def sole(s, side, foot, big=False):
    underside(s, foot, lambda q: np.asarray(q, float)*[1, -side])


def toes(s, view, side, foot, big=False, put=None, fill=DARK, line=INK, width=1.):
    """Toes as the front and the side view show them, the farthest first. `put` moves the points of a toe (x, z, and its place across the foot) with a posed foot."""
    _, T, c = paw(foot)
    if view == 'front':
        for k in (0, 4, 1, 3, 2):
            x, y, r = T[k]
            y, up = side*y, .1+.16*(T[2][0]-x)
            g = Polygon(np.r_[curve([(y-.56*r, up*.4), (y-.52*r, up+.95*r), (y-.2*r, up+1.5*r), (y+.2*r, up+1.5*r), (y+.52*r, up+.95*r), (y+.56*r, up*.4)], 40)]).buffer(0)
            s.fill(g, DARK); s.line(cut(edge(g), box(-20, .22, 20, 9)), INK, 1.2)
            claw = np.r_[curve([(y-.17*r, up+.95*r), (y-.14*r, up+.45*r), (y-.02*side, .06)], 12), curve([(y-.02*side, .06), (y+.14*r, up+.45*r), (y+.17*r, up+.95*r)], 12)]
            s.fill(Polygon(claw).buffer(0), WHITE); s.line(claw, INK, 1.1)
    elif view == 'side':
        for k in (2, 3, 4) if side > 0 else (2, 1, 0):      # from its left side a left paw shows the third, fourth and fifth toe, a right one the third, second and first
            x, y, r = T[k]
            at = (lambda q, y=y: q) if put is None else lambda q, y=y: put(q, y)
            a = x+.55*r+(.12 if k == 2 else 0)
            g = Polygon(at(curve([(a, .25), (a+.12, .8), (a-.15, 1.4*r), (a-.8, 1.75*r), (a-1.5, 1.6*r), (a-1.75, .7), (a-1.7, .2)], 40))).buffer(0)
            s.fill(g, fill); s.line(at(curve([(a, .25), (a+.12, .8), (a-.15, 1.4*r), (a-.8, 1.75*r), (a-1.5, 1.6*r)], 30)), line, 1.2*width)
            claw = np.r_[curve([(a-.12, 1.15), (a+.5, 1.02), (a+.88, .12)], 14), curve([(a+.88, .12), (a+.42, .6), (a-.05, .72)], 14)]
            s.fill(Polygon(at(claw)).buffer(0), WHITE); s.line(at(claw), line, 1.1*width)


def lay(view):
    """Which way the coat lies: back along the body, down on the legs, along the tail to its tip."""
    def f(p):
        a, b = p
        if view == 'side':
            return (-1, -.35) if b > 14 or a < -1 else (-.15, -1)
        if view == 'front':
            return (.35*np.sign(a), -1)
        return (-1, .12*np.sign(b))
    return f


def gaussian(v, k=2):
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(np.asarray(v, float), k)


# From below, between the white of the two sides of the chin: how far forward the near-black fur of the throat reaches (x), by the distance from the middle.
# The white is a band along the lower lip, about 1.1 cm wide: the point of the V lies 0.75 cm behind the front of the lip. The coat of the model reads the same line.
UNDERCHIN = np.array([(53.08, 0), (52.92, .25), (52.5, .58), (52.0, .92), (51.5, 1.22), (51.0, 1.48), (50.5, 1.72), (50.0, 1.9)])
# The same edge with the mouth wide open, in the frame of the jaw (it turns with it): the skin of the chin goes along with the lip, so the white stays one band
# from corner to corner with the black point in the middle, just as in the shut mouth.
UNDERCHIN_OPEN = np.array([(53.2, 0), (53.08, .2), (52.85, .4), (52.6, .6), (52.38, .8), (52.18, .95), (51.9, 1.1), (51.58, 1.3), (51.25, 1.55), (50.95, 1.9), (50.8, 2.4)])
# Edge of the black throat on the underside of the head, left half: behind the chin, inside the cheeks. From frames of the animal on its back and with its head raised.
THROAT = [(51.05, 0), (51.0, 1.3), (50.6, 2.1), (49.6, 3.0), (48.4, 4.0), (47.2, 4.9), (46.0, 5.55), (44.9, 6.1), (43.6, 6.6), (41, 6.9)]


def lips_below(head):
    """The white upper lips as seen from below, ahead of the corner of the mouth."""
    q = half('muzzle')
    q = q[(q[:, 2] < A.HEAD[2]-6.4) & (q[:, 2] > A.HEAD[2]-8.3)][:, :2]
    p = np.r_[[(q[0, 0], 9), ], q, [(51.3, 2.2), (51.2, 0), (60, 0), (60, 9)]]
    from shapely import affinity
    p = Polygon(p).buffer(0)
    return unary_union([p, affinity.scale(p, 1, -1, origin=(0, 0))]).buffer(.1).buffer(-.1).intersection(head)


def jaw(s, big=False):
    """Lower jaw from below: two white sides; between them the near black fur of the throat runs forward to a point, with a brown edge."""
    w = 1.7 if big else 1.1
    d = A.dense(A.JAW, smooth=False)
    d = d[d[:, 0] > 10.9]
    x, y = d[:, 0]+A.HEAD[0], d[:, 3]*.96
    j = Polygon(np.r_[np.c_[x, y], np.c_[x, -y][::-1]]).buffer(0)
    for k in (1, -1):                           # the white runs out backwards in a slant, not in a cut
        j = j.union(Polygon([(x[0]+.1, k*y[0]), (x[0]-.95, k*(y[0]+.02)), (x[0]-.55, k*(y[0]-.45)), (x[0]+.1, k*1.2)]).buffer(.05))
    s.fill(j, WHITE)
    for i in range(70 if big else 22):          # the white fur points backwards and laps over the black throat
        a = np.array([s.rng.uniform(50.95, 51.3), s.rng.choice([-1, 1])*s.rng.uniform(1.9, 2.3)])
        L = s.rng.uniform(.35, .8)
        s.line(curve([a, a+[-L*.5, .02*np.sign(a[1])], a+[-L, .06*np.sign(a[1])]], 6), WHITE, w*s.rng.uniform(.9, 1.6))
    side = curve(UNDERCHIN[::-1], 50)
    g = Polygon(np.r_[[(48, 1.95)], side, (side*[1, -1])[::-1], [(48, -1.95)]]).buffer(0)
    s.fill(g.intersection(box(49.8, -5, 60, 5)), BLACK)
    q = curve(np.array(THROAT), 60)
    back = Polygon(np.r_[q, (q*[1, -1])[::-1]]).buffer(.05)          # there the throat is black from side to side
    for c, r in (((172, 138, 108), 0), ((157, 131, 110), .07), ((147, 130, 118), .15), ((138, 128, 123), .24)):      # brown only along the edge
        s.fill(g.buffer(-r).difference(back), '#%02x%02x%02x' % c)
    dark = unary_union([q.intersection(j) for q in chin_patch('bottom')])
    s.fill(dark, LIP, PATCH[0][2])
    s.line(LineString([(UNDERCHIN[0, 0], 0), (53.35, 0)]).difference(dark.buffer(.03)), '#b99472', w*1.2)      # thin line in the middle of the chin
    for k in (1, -1):
        for i in range(60 if big else 14):      # white hairs lean over the brown edge, brown ones into the black
            t = int(47-41*s.rng.random()**1.3)
            a = side[t]*[1, k]
            L = s.rng.uniform(.18, .42)
            q = a+[.08, .1*k] if i % 2 else a-[.05, .1*k]
            s.line([q, q+[-L, -.05*k*(i % 2)]], WHITE if i % 2 else '#94704f', w*.6)
    s.line(LineString(np.r_[np.c_[x, y], np.c_[x, -y][::-1]]), INK, w*1.4)
    for k in (1, -1):
        s.line(curve([(x[0], k*y[0]), (x[0]-.45, k*(y[0]+.05)), (x[0]-.95, k*(y[0]+.05))], 10), SOFT, w*.8)
    for k in (1, -1):                       # the slit of the mouth runs on to its corner
        q = A.LINES['mouth'][4:, :2]*[1, k]
        s.line(curve(q, 20), INK, w)
    if big:
        for i in range(60):
            a = np.array([s.rng.uniform(50.6, 53.2), s.rng.uniform(-1.9, 1.9)])
            if j.buffer(-.15).contains(_point(a)):
                s.line([a, a+[-.35, .06*np.sign(a[1])]], SOFT, w*.5)


def brush(s, view, shape):
    """The tail is the longest, loosest fur of all: long hairs stand off all along its outline."""
    kept, s.rng = s.rng, np.random.default_rng(7)          # its own chance, so that the other hairs of a sheet stay where they are
    for x, long, lift, gap in ((.5, .8, .45, .30), (-3., 1.0, .85, .20), (-6., 1.5, .62, .24)):          # longer and longer from the root on
        s.hair(edge(shape).intersection(box(-60, -20, x, 40)), lay(view), long, lift, gap, '#7d5138', 1.5, shape)
    s.rng = kept


def draw(s, view, big=False, hairy=True):
    """One view, painted from the back to the front. `big` is the head alone."""
    p = shapes(view)
    own = of_head(p, view)                      # the same outlines in the measure of the head, for `with s.head()`
    head, small, body, bulk, W = p['head'], own['head'], p['body'], p['bulk'], 3.0
    locks = unary_union([A.white(view, k) for k in (1, -1)])
    hollows = unary_union([A.hollow(view, k) for k in (1, -1)])
    nape = curve(A.flat(NAPE, view), 80)
    if view == 'side':
        s.fill(body, RUST)
        rings(s, view, p)
        B = curve(BORDER, 120)
        low = Polygon(np.r_[B, [(A.RUMP-1.6, 16), (A.RUMP-1.6, -1), (53.0, -1), (53.0, 16.4), (47.6, 18)]]).buffer(0)
        black = low.difference(p['tail'].buffer(-.1))
        black = unary_union([black.buffer(-1.3).buffer(1.3), black.intersection(box(9, -1, 60, 30))]).intersection(body).buffer(-.05).buffer(.05)      # no corner where it ends under the tail
        s.fill(black, DARK)
        with s.head():
            s.fill(small.intersection(Polygon(np.r_[nape, [(60, 12.0), (60, 31)]]).buffer(0)), PALE)
            mz = ahead(view, 'muzzle', small)
            s.fill(mz, WHITE); s.line(cut(edge(mz), small.buffer(-.12)), SOFT, 1.7 if big else 1.1)
        s.line(edge(body), INK, W)
        q = cut(LineString(B), None, p['tail'].buffer(-.1))
        s.line(q, SOFT, 1.1, '2 5'); s.hair(q, lambda _: (-.8, -.6), 1.0, .45, .42, SOFT, 1.0, body.difference(low))
        s.hair(cut(edge(p['tail'].buffer(-.1)), black.buffer(.05).intersection(body.buffer(-.4))), lambda _: (-1, -.5), .7, .35, .3, SOFT, 1.0, p['tail'])      # fur of the root of the tail over the black
        with s.head():
            s.hair(LineString(nape[24:]), lambda _: (-.7, -.7), 1.0, .5, .24, SOFT, 1.2, Polygon(np.r_[nape, [(60, 12.0), (60, 31)]]).buffer(0))
        for q in FOLDS.values():
            q = LineString(curve(q, 30)).intersection(black)
            s.line(q, SOFT, 1.3); s.hair(q, lambda _: (-.3, -1), .8, .25, .3, SOFT, 1.0)
        if hairy:
            s.hair(cut(edge(body), None, box(50.5, 0, 70, 22).union(box(-5, -1, 60, .3))), lay(view), 1.0, .2, .36, INK, 1.2, body)
            brush(s, view, body)
        toes(s, view, 1, 'fore'); toes(s, view, 1, 'hind')
        with s.head():
            face(s, view, 1, big); nose(s, view, small, big); ear(s, view, 1, own, big)
    elif view == 'front':
        if not big:
            s.fill(body, RUST)
            yoke = curve(YOKE, 90)
            s.fill(body.intersection(Polygon(np.r_[yoke, [(12, -1), (-12, -1)]]).buffer(0)), DARK)
            s.hair(cut(LineString(yoke), body.buffer(-.3), None), lambda q: (.3*np.sign(q[0]), -1), .9, .3, .3, SOFT, 1.0, above(yoke))
            s.line(edge(body), INK, W)
            for g, k in ((p['foreL'], 1), (p['foreR'], -1)):
                toes(s, view, k, 'fore')
            s.line(cut(edge(body), box(-20, -1, 20, .5)), INK, W)
            chest = curve([(-3.3, 12.6), (-1.8, 11.3), (0, 10.9), (1.8, 11.3), (3.3, 12.6)], 40)
            s.hair(LineString(chest), lambda _: (0, -1), .9, .15, .3, SOFT, 1.0)
            if hairy:
                s.hair(cut(edge(body), None, head.buffer(.2).union(box(-20, -1, 20, .4))), lay(view), 1.0, .2, .36, INK, 1.2, body)
        if big:                                              # neck and shoulders behind the head, on which the locks rest
            s.fill(body, RUST, .75)
            yoke = curve(YOKE, 90)
            s.fill(body.intersection(Polygon(np.r_[yoke, [(12, -1), (-12, -1)]]).buffer(0)), DARK)
            s.line(edge(body), SOFT, 1.6)
            s.hair(cut(edge(body), box(-20, 15, 20, 40), head), lay(view), .8, .2, .3, SOFT, 1.0, body)
            x0, y0 = s.px((-12, 16.2))[0]; x1, y1 = s.px((12, 10.6))[0]
            s.out.append(f'<linearGradient id="fade" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fdfcf9" stop-opacity="0"/><stop offset=".72" stop-color="#fdfcf9"/></linearGradient><rect x="{x0:.0f}" y="{y0:.0f}" width="{x1-x0:.0f}" height="{y1-y0+4:.0f}" fill="url(#fade)"/>')
        with s.head():
            s.fill(small, PALE)
            m, chin = muzzle_front()
            white = unary_union([m, chin]).buffer(.15).buffer(-.15)
            s.fill(white, WHITE); s.line(edge(white), SOFT, 1.7 if big else 1.1)
            rim = cut(edge(small), None, unary_union([locks, hollows]))
            s.line(rim, INK, W*.85)
            if hairy:
                s.hair(rim, lambda q: (np.sign(q[0])*.9, .55 if q[1] > 25 else -.8), .8, .26, .26, INK, 1.2, small)
            for k in (1, -1):
                face(s, view, k, big)
            nose(s, view, small, big)
            for k in (1, -1):
                ear(s, view, k, own, big)
    elif view == 'bottom':
        rings_under = p['tail']
        s.fill(rings_under, RUST); s.line(edge(rings_under), INK, W)
        with s.head():
            for k in (1, -1):
                ear(s, view, k, own, big)
        s.fill(bulk.difference(p['tail']).union(p['trunk']), RUST); rings(s, view, p)
        s.line(edge(bulk), INK, W)
        with s.head():
            s.fill(small, PALE)
        x = np.linspace(A.RUMP+.4, 47, 160)
        z = np.interp(x, [a for a, _ in BORDER[::-1]], [b for _, b in BORDER[::-1]])
        y = gaussian([A.side_of(A.TRUNK, a, b) for a, b in zip(x, z)], 3)
        belly = Polygon(np.r_[np.c_[x, y], np.c_[x, -y][::-1]]).buffer(0)
        t = curve(A.PIVOT[:2]+(np.array(THROAT)-A.PIVOT[:2])*A.SIZE, 60)
        throat = Polygon(np.r_[t, (t*[1, -1])[::-1]]).buffer(0)
        black = unary_union([belly, throat]).buffer(1.5).buffer(-1.5).intersection(unary_union([bulk, head]))
        s.fill(black, BLACK)
        s.hair(edge(black), lambda q: (-1, .5*np.sign(q[1])), 1.0, .35, .22, BLACK, 1.4, black)
        s.line(cut(edge(bulk), None, head), INK, W)
        with s.head():
            mz = lips_below(small)
            s.fill(mz, WHITE); s.line(cut(edge(mz), small.buffer(-.1)), SOFT, 1.7 if big else 1.1)
            for k in (1, -1):
                face(s, view, k, big)
            s.line(cut(edge(small), None, own['bulk'].buffer(-.06)), INK, W*.9)
            jaw(s, big)
            nose(s, view, small, big)
        if hairy:
            s.hair(cut(edge(bulk), None, head), lay(view), 1.0, .2, .36, INK, 1.2, bulk)
            brush(s, view, bulk)
            s.hair(cut(edge(head), box(45.0, -20, 52.0, 20)), lambda q: (-1, .3*np.sign(q[1])), .9, .3, .3, INK, 1.1, head)
        if hairy and not big:                   # coat of the belly: back and outwards from the middle line
            for i in range(170):
                a = np.array([s.rng.uniform(A.RUMP+2.6, 42), s.rng.uniform(-6, 6)])
                if black.contains(_point(a)):
                    d = np.array([-1, .22*a[1]/6])
                    s.line(curve([a, a+d*.6, a+d*1.2+[0, .05]], 6), SOFT, 1.0)
        for k in (() if big else (1, -1)):
            for n in ('hind', 'fore'):
                v = p[n+('L' if k > 0 else 'R')]
                s.fill(v, DARK); s.line(v, INK, 2)
                if hairy:
                    s.hair(edge(v), lambda _: (-1, 0), .7, .2, .36, INK, 1.0, v)
                sole(s, k, n, big)
    else:
        for k, v in p.items():
            if k[:4] in ('fore', 'hind'):
                s.fill(v, DARK); s.line(v, INK, 2)
        s.fill(bulk, RUST); rings(s, view, p)
        s.line(edge(bulk), INK, W)
        if hairy:
            brush(s, view, bulk)
        with s.head():
            q = nape[:np.argmax(nape[:, 1])+1]
            back = np.r_[(q*[1, -1])[::-1], q[1:]]
            s.fill(small, RUST)
            s.fill(small.intersection(Polygon(np.r_[back, [(back[-1, 0], 9), (60, 9), (60, -9), (back[-1, 0], -9)]]).buffer(0)), PALE)
            s.hair(LineString(back), lambda q: (-1, .15*np.sign(q[1])), 1.0, .3, .3, SOFT, 1.1, Polygon(np.r_[back, [(60, 9), (60, -9)]]).buffer(0))
            for k in (1, -1):                       # black fur behind the ear: from its upper edge on the crown to the side of the head
                q = A.LINES['ear_black'][:9]
                x = np.linspace(q[-1, 0], q[0, 0], 40)
                z = np.interp(x, q[::-1, 0], q[::-1, 2])
                y = gaussian([max(A.side_of(A.SKULL, a, b, A.HEAD), 4.1+2.4*np.clip((A.HEAD[0]+7.6-a)/5, 0, 1)**1.6) for a, b in zip(x, z)])
                far = np.array([A.side_of(A.SKULL, a, A.HEAD[2]-4.8, A.HEAD) for a in x])+.6
                far = y+(far-y)*np.clip((x-x[0])/2.2, 0, 1)**.6
                g = Polygon(np.r_[np.c_[x, k*y], np.c_[x, k*far][::-1]]).buffer(0).intersection(unary_union([small, own['bulk']]))
                slope = A.shell(view, k)               # no notch where the slope of the ear runs into it
                g = unary_union([g, unary_union([g, slope]).buffer(1.6).buffer(-1.6).difference(slope.buffer(.02))])
                g = unary_union([g.buffer(-.9).buffer(.9), g.intersection(box(-99, -99, A.HEAD[0]+6.4, 99))])        # its front end is round
                s.fill(g, BLACK); s.hair(edge(g), lambda q: (-1, .1*np.sign(q[1])), .7, .3, .2, BLACK, 1.3, g)
            mz = ahead(view, 'muzzle', small)
            s.fill(mz, WHITE); s.line(cut(edge(mz), small.buffer(-.1)), SOFT, 1.7 if big else 1.1)
            s.line(cut(edge(small), None, own['bulk'].buffer(-.06)), INK, W*.9)
            if hairy:
                s.hair(cut(edge(own['bulk']), None, small), lay(view), 1.0, .2, .36, INK, 1.2, own['bulk'])
                s.hair(cut(edge(small), box(43.5, -20, 52.0, 20)), lambda q: (-1, .3*np.sign(q[1])), .9, .3, .3, INK, 1.1, small)
            for k in (1, -1):
                face(s, view, k, big)
            nose(s, view, small, big)
            for k in (1, -1):
                ear(s, view, k, own, big)
    return p


# Border of the black fur from behind, left half: from under the tail out over the thigh. The heights are those of BORDER where the trunk is that wide, so the side and the back agree; views of Beiguo from behind show the same flat start under the tail.
SEAT = [(0, 19.75), (2.5, 19.65), (4.9, 19.35), (6.7, 18.7), (8.05, 17.4), (8.9, 16.2), (9.6, 15.2)]


def above(line):
    """Everything over a line that runs from side to side: the fur there lies over what is below."""
    line = np.asarray(line)
    return Polygon(np.r_[line, [(line[-1, 0], 60), (line[0, 0], 60)]]).buffer(0)


def behind(s, x, y, tail=True):
    """The whole animal from behind. Seen level, the back hides the head; only the hair tufts below the ears reach past it."""
    s.view('front', x, y)                    # mirrored, the front view is the back view
    p = shapes('front')
    with s.head():
        for k in (1, -1):
            s.fill(A.shell('front', k), BLACK); s.line(edge(A.shell('front', k)), INK, 1.8)       # the black back of the ear, and the white hair that reaches past its rim
            g = A.white('front', k).difference(A.shell('front', k).buffer(-.35)).buffer(-.06).buffer(.12).buffer(-.06)
            s.fill(g, WHITE); s.line(edge(g), INK, 1.2); s.hair(edge(g), lambda q: (.5*np.sign(q[0]), .8), .24, .5, .16, INK, .9, g)
    trunk = A.tube(A.TRUNK, 'front')
    body = A.round_off(unary_union([trunk, p['hindL'], p['hindR']]), .5)
    for n in ('foreR', 'foreL'):                # of the forelegs only what clearly reaches past the hind legs, else two lines run into one
        g = p[n].difference(body).buffer(-.17).buffer(.17)
        s.fill(g.buffer(.1), DARK); s.line(cut(edge(p[n]), g.buffer(.1)), INK, 2)
    s.fill(body, RUST)
    q = curve(SEAT, 60)
    seat = np.r_[(q*[-1, 1])[::-1], q[1:]]
    s.fill(body.intersection(Polygon(np.r_[seat, [(12, -1), (-12, -1)]]).buffer(0)), DARK)
    s.hair(cut(LineString(seat), body.buffer(-.3)), lambda q: (.35*np.sign(q[0]), -1), .9, .3, .26, SOFT, 1.0, above(seat))
    s.line(edge(body), INK, 3)
    for k in (1, -1):                           # inner side of the thigh, heel
        g = LineString(curve([(k*.9, 13.2), (k*1.4, 15.2), (k*2.6, 17.0)], 30))
        s.line(g, SOFT, 1.4); s.hair(g, lambda _: (0, -1), .7, .25, .3, SOFT, 1.0, Polygon([*g.coords, (k*9, 17), (k*9, 13.2)]))
        s.line(curve([(k*2.6, .3), (k*2.9, 1.7), (k*4.4, 2.3), (k*5.9, 1.7), (k*6.2, .3)], 30), SOFT, 1.4)
    s.hair(cut(edge(body), None, box(-20, -1, 20, .3)), lay('front'), 1.0, .2, .36, INK, 1.2, body)
    way, line = A.axis()
    r = PchipInterpolator(*A.TAIL.T)(way)
    if not tail:                                # cut through the root of the tail
        d = A.dense(A.TRUNK); d = d[np.argmin(abs(d[:, 0]-A.RUMP+1.4))]
        g = Polygon(A.ring(d[3], d[1], d[2], *d[4:]))
        s.fill(g, '#fdfcf9'); s.line(edge(g), INK, 1.8, '9 6')
        return
    seen = unary_union([_point((0, line[i, 2])).buffer(r[i]) for i in range(0, len(way), 2)])
    for i in range(0, len(way), 2):             # from the root to the tip, which is nearest to the eye
        s.fill(_point((0, line[i, 2])).buffer(r[i]), coat(way[i]))
    s.line(edge(seen), INK, 2.4)
    s.hair(edge(seen), lambda q: (.4*np.sign(q[0]), -1), .7, .25, .34, INK, 1.1, seen)


def bones(s, view):
    s.line(curve(A.flat(A.SPINE, view)), BONE, 3)
    way, line = A.axis()
    s.line(A.flat(line[way < A.TAILBONES], view), BONE, 3)
    for side in ((1,) if view == 'side' else (1, -1)):
        for limb in A.JOINTS.values():
            q = A.flat([c for _, c in limb], view, side)
            s.line(q, BONE, 3)
            for c in q:
                s.dot(c, 5.5)
    for c, r in A.BALLS.values():
        s.ball(A.flat(c, view)[0], r)
    # The cross of the head: middle line and eye line on its ball, and the small ball of the muzzle.
    (c, r), z = A.BALLS['head'], A.grown(A.LINES['pupil'][0])[2]
    c, t = np.array(c), np.linspace(-np.pi/2, np.pi/2, 60)
    low = np.sqrt(r*r-(z-c[2])**2)
    s.line(A.flat(np.c_[c[0]+low*np.cos(t), low*np.sin(t), 0*t+z], view), BUILD, 1.8)
    s.line(A.flat(np.c_[c[0]+r*np.cos(t), 0*t, c[2]+r*np.sin(t)], view), BUILD, 1.8)
    s.ball(A.flat(A.grown((51.9, 0, 17.7)), view)[0], 2.6*A.SIZE)
    s.dot(A.flat(A.ROOT, view)[0], 5.5)
    if view == 'side':
        x, y = s.px(A.flat(A.ROOT, view))[0]
        s.text(x+10, y-14, '尾巴关节', 21, BONE, 'start', True, True)
        for limb, names in dict(fore=[('肩胛骨上缘', -1), ('肩', 1), ('肘', -1), ('腕', -1), ('', 0)], hind=[('髋', -1), ('膝', -1), ('踝', -1), ('', 0), ('', 0)]).items():
            for (n, d), (_, q) in zip(names, A.JOINTS[limb]):
                if n:
                    x, y = s.px(A.flat(q, view))[0]
                    s.text(x-14*d, y+(7 if d*d*len(n) < 4 else -12), n, 21, BONE, 'end' if d > 0 else 'start', True, True)


def body_sheet(stem, build):
    s = Sheet(3180 if build else 4240, 1700 if build else 2150, 22)
    end = s.w-220
    fx, sx, gz, ty, by = 420, 2040, 940, 1330, 1840        # zero of each view on the sheet
    K = s.k
    tip = A.axis()[1][-1]
    up = lambda z: A.grown([0, 0, z])[2]
    H = [('地面', 0), ('肚子', A.UNDER), ('下巴', up(A.HEAD[2]+A.CHIN)), ('眼睛', up(A.LINES['pupil'][0][2])), ('头顶', up(A.HEAD[2]+A.SKULL[:, 1].max())), ('背最高点', A.BACK)]
    X = [('鼻尖', A.NOSE), ('眼睛', A.grown(A.LINES['pupil'][0])[0]), ('肩关节', 38.5), ('背最高点', A.TRUNK[A.TRUNK[:, 1].argmax(), 0]), ('髋关节', A.JOINTS['hind'][0][1][0]), ('尾根（毛）', A.RUMP), ('尾尖', A.tail('side').bounds[0])]
    for n, z in H:
        s.raw(110, gz-z*K, end, gz-z*K, dash='' if z == 0 else '7 6', width=2 if z == 0 else 1.2)
        s.text(end+12, gz-z*K+7, f'{n} {z:.1f}' if z else n, 21, SOFT)
    for i, (n, x) in enumerate(X):
        s.raw(sx-x*K, 150, sx-x*K, 1580 if build else 2070, width=1.2); s.text(sx-x*K, 138, n, 21, SOFT, 'middle')
    s.raw(fx, 150, fx, gz+10, dash='14 5 3 5'); s.raw(720, ty, 2960, ty, dash='14 5 3 5')
    if not build:
        s.raw(720, by, 2960, by, dash='14 5 3 5')
    for name, x, y in (('side', sx, gz), ('front', fx, gz), ('top', sx, ty))+(() if build else (('bottom', sx, by),)):
        s.view(name, x, y)
        if build:
            for shape in shapes(name).values():
                s.line(edge(shape), '#b9b2aa', 1.4)
            p = shapes(name)
            s.fill(p['body'], '#fffdf8', .45); s.line(edge(p['body']), INK, 2.4)
            s.line(edge(p['head']) if name == 'front' else cut(edge(p['head']), None, p['body'].buffer(-.06)), INK, 2.4)
            for side in ((1,) if name == 'side' else (1, -1)):
                s.line(A.resized(edge(A.white(name, side)), name), INK, 1.8)
            bones(s, name)
            for side in ((1,) if name == 'side' else (1, -1)):
                for k in ('eye', 'nose', 'muzzle'):
                    s.line(A.flat(A.grown(A.LINES[k]), name, side), SOFT, 1.3)
        else:
            draw(s, name)
    if not build:
        for x, whole, n in ((3240, True, '背面'), (3730, False, '背面（去掉尾巴）')):
            s.raw(x, 150, x, gz+10, dash='14 5 3 5')
            behind(s, x, gz, whole)
            s.text(x, gz+48, n, 26, anchor='middle', bold=True)
        s.text(3485, gz+88, '平视时头被背挡住，只露出耳朵的外沿；虚线圈是尾根的切口', 21, SOFT, 'middle')
    s.text(60, 62, '成年中华小熊猫 · '+('结构图：三个球、中线、骨点' if build else '五视图'), 36, bold=True)
    s.text(60, 100, '单位厘米，量到毛的外沿。中性站姿：四脚平踩、头放平、耳朵自然朝前外、闭嘴、尾巴在正中。'+('三' if build else '五')+'个视图由同一张尺寸表投影。', 21, SOFT)
    s.text(fx, gz+48, '正面', 26, anchor='middle', bold=True); s.text(1470, gz+48, '侧面（左侧，左右腿重合）', 26, anchor='middle', bold=True, halo=True); s.text(1400, 1575, '顶面', 26, anchor='middle', bold=True)
    if not build:
        s.text(1400, 2085, '底面（从地面往上看；脚底是绒毛，没有肉垫，见手脚图）', 26, anchor='middle', bold=True, halo=True)
    F, p_trunk = shapes('front'), A.tube(A.TRUNK, 'front')
    wide = lambda g: g.bounds[2]-g.bounds[0]
    way, line = A.axis()
    long = (way+PchipInterpolator(*A.TAIL.T)(way)).max()-np.interp(-A.RUMP, -line[:, 0], way)
    rows = [('鼻尖到尾根（毛）', A.NOSE-A.RUMP), ('尾长（尾根到毛尖）', long), ('背高', A.BACK), ('躯干厚', A.BACK-A.UNDER), ('躯干宽', wide(p_trunk)), ('肩、肘外侧宽', wide(unary_union([F['foreL'], F['foreR']]))), ('胯外侧宽', wide(unary_union([F['hindL'], F['hindR']]))),
            ('头宽（脸颊）', wide(F['head'])), ('两耳外侧宽', A.SIZE*wide(unary_union([A.band('front', 1), A.band('front', -1)]))), ('两撮白毛外侧宽', A.SIZE*wide(unary_union([A.tuft('front', 1), A.tuft('front', -1)]))), ('头长（鼻尖到后脑的毛）', A.SIZE*(A.TIP-A.HEAD[0]-A.SKULL[0, 0])), ('肩到髋', np.linalg.norm(np.subtract(A.JOINTS['fore'][1][1], A.JOINTS['hind'][0][1])[[0, 2]])), ('左右脚中心距', 8.8), ('尾巴粗', 2*A.TAIL[:, 1].max())]
    for i, (n, v) in enumerate(rows):
        y = 1100+i*37
        s.text(90, y, n, 22); s.text(430, y, f'{v:.1f}', 22, anchor='end', bold=True)
        s.raw(90, y+10, 430, y+10, '#ddd5ca', 1, '')
    s.save(stem)


def head_sheet(stem):
    own = 64                                    # scale of the head tables: the head fills the sheet, the centimetres are those of the animal
    s = Sheet(2860, 4180, own/A.SIZE)
    xm, _, z0 = A.grown((48.6, 0, 22.2))
    K, big, up = s.k, A.SIZE, lambda z: A.grown([0, 0, z])[2]
    fx, sx, gz, ty, by = 770, 2090, 800, 2120, 3450
    P = lambda k: A.LINES[k]
    s.text(60, 106, f'头放平：鼻尖比眼睛低 {(P("pupil")[0][2]-P("nose")[:, 2].mean())*big:.0f} 厘米。五官、花纹和耳朵是同一组三维曲线在五个方向的投影。虚线：从上方被额头挡住的眼睛和白脸颊。下巴中间的黑毛从正面和侧面看，被两边垂下来的白毛挡住。正面图后面浅色的是颈和肩；背面图没有画颈和身体。', 23, SOFT)
    H = [(n, up(z), d) for n, z, d in [('头顶', A.HEAD[2]+A.SKULL[:, 1].max(), -2), ('耳尖', A.band('front', 1).bounds[3], 20), ('白眉上端', P('brow')[:, 2].max(), 8), ('眼睛', P('pupil')[0][2], 8), ('鼻头', P('nose')[:, 2].mean(), 8), ('嘴缝', P('mouth')[0, 2], 8), ('下巴', A.HEAD[2]+A.CHIN, 14)]]
    for n, z, d in H:
        y = gz-(z-z0)*K
        s.raw(110, y, 2700, y); s.text(2712, y+d, n, 23, SOFT)
    for n, x in [('鼻尖', A.NOSE), ('眼睛', A.grown(P('pupil')[0])[0]), ('耳朵', A.grown(P('ear_band').mean(0))[0])]:
        s.raw(sx-(x-xm)*K, 210, sx-(x-xm)*K, 4060); s.text(sx-(x-xm)*K, 198, n, 23, SOFT, 'middle')
    s.raw(fx, 210, fx, 1330, dash='14 5 3 5'); s.raw(1500, ty, 2700, ty, dash='14 5 3 5'); s.raw(1500, by, 2700, by, dash='14 5 3 5')
    clip = dict(side=box(41.2, 12.6, 60, 32), front=box(-11, 11.8, 11, 32), top=box(41.2, -10.4, 60, 10.4), bottom=box(41.2, -10.4, 60, 10.4))
    for name, x, y in (('side', sx+xm*K, gz+z0*K), ('front', fx, gz+z0*K), ('top', sx+xm*K, ty), ('bottom', sx+xm*K, by)):
        s.view(name, x, y)
        a, b, c, d = A.resized(clip[name], name).bounds
        q = s.px([(a, b), (c, d)])
        l, r = sorted(q[:, 0]); t, u = sorted(q[:, 1])
        s.out.append(f'<clipPath id="{name}"><rect x="{l:.0f}" y="{t:.0f}" width="{r-l:.0f}" height="{u-t:.0f}"/></clipPath><g clip-path="url(#{name})">')
        draw(s, name, True)
        s.out.append('</g>')
    s.text(60, 66, '头部五视图', 36, bold=True)
    for x, y, n in ((fx, 1450, '正面'), (1990, 1340, '侧面（左侧）'), (1420, 2110, '顶面'), (1420, 3510, '底面')):
        s.text(x, y, n, 28, anchor='middle', bold=True)
    two = lambda k: 2*P(k)[:, 1].max()*big
    high, low = (P('brow')[k(P('brow')[:, 2]), 0]-P('pupil')[0][0] for k in (np.argmax, np.argmin))
    e = A.band('front', 1).bounds
    rows = [('两瞳孔距离', 2*P('pupil')[0][1]*big), ('眼睛露出部分（宽 × 高）', f'{1.11*big:.1f} × {1.03*big:.1f}'), ('鼻头（宽 × 高）', f"{two('nose'):.1f} × {np.ptp(P('nose')[:, 2])*big:.1f}"), ('眼睛到鼻尖的前后距离', (A.TIP-P('pupil')[0][0])*big), ('白眉上端在眼睛前面', high*big), ('白眉下端在眼睛前面', low*big), ('白嘴套宽', two('muzzle')),
            ('两块白脸颊外侧宽', two('cheek')), ('头宽', 2*A.SKULL[:, 3].max()*big), ('头宽 ÷ 瞳孔距', f"{A.SKULL[:, 3].max()/P('pupil')[0][1]:.2f}"), ('头高（头顶到下巴）', (A.SKULL[:, 1].max()-A.CHIN)*big), ('下巴宽', 2*A.JAW[:, 3][A.JAW[:, 0] == 12.4][0]*big), ('耳朵（宽 × 高）', f'{(e[2]-e[0])*big:.1f} × {(e[3]-e[1])*big:.1f}'), ('耳朵白边宽', f'{2*A.BAND[:, 1].min()*big:.1f} - {2*A.BAND[:, 1].max()*big:.1f}'), ('白毛长（白边末端到毛尖）', float(np.linalg.norm(np.diff(P('ear_tuft'), axis=0), axis=1).sum())*big), ('两耳内侧距离', 2*e[0]*big), ('毛往下斜：长臂 / 耳腰 / 毛尖', '24–33 / 13–18 / 15–31 度')]
    for i, (n, v) in enumerate(rows):
        y = 1590+i*52
        s.text(300, y, n, 27); s.text(1180, y, v if isinstance(v, str) else f'{v:.1f}', 27, anchor='end', bold=True); s.raw(300, y+15, 1180, y+15, '#ddd5ca', 1, '')
    y = 2590
    s.text(300, y, '图上颜色对应的真实毛色', 27, bold=True)
    for i, (c, n) in enumerate(((WHITE, '白：眉、脸颊、嘴套、下巴正面和两侧、耳边'), (PALE, '红棕：头顶和脸侧'), ('#d6a481', '深锈红：眼睛下面的泪痕'), (FAWN, '白毛混在棕毛里：眼睛外半边上方平直的一片，靠外更白'), (LID, '深棕：眼睛下面的卧蚕'), (BLACK, '近黑：喉咙、下颌底面正中、胸腹、腿、耳后（画浅了，好看清线条）'), ('#8a807a', '耳背：跟耳后黑毛连成一片；浅虚线是耳背的毛斜着落到头上的位置'), ('#ac8a6c', '锈棕：只有下颌底面黑白交界处的一条细边'))):
        s.out.append(f'<rect x="300" y="{y+26+i*46}" width="44" height="28" fill="{c}" stroke="{SOFT}" stroke-width="1.2"/>')
        s.text(362, y+49+i*46, n, 24)
    from rear import picture                        # the head from behind, in the scale of the other views
    s.k = K = own
    by = 3130+(A.band('front', 1).bounds[3]-A.HEAD[2])*K
    for n, z in (('耳尖', A.band('front', 1).bounds[3]), ('头顶', A.HEAD[2]+A.SKULL[:, 1].max()), ('下巴', A.HEAD[2]+A.CHIN)):
        y = by-(z-A.HEAD[2])*K
        s.raw(110, y, 1395, y); s.text(1407, y+(-2 if n == '头顶' else 20 if n == '耳尖' else 8), n, 23, SOFT)
    picture(s, 180, 0, (0, 0), fx, by)
    s.text(fx, 4015, '背面', 28, anchor='middle', bold=True)
    s.save(stem)


if __name__ == '__main__':
    body_sheet('1-body', False)
    body_sheet('2-structure', True)
    head_sheet('3-head')
