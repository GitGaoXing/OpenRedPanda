"""One adult Chinese red panda as a table of sizes. Every view is a projection of this table, so the views cannot contradict each other.

Axes: +x towards the nose, +y to the animal's left, +z up, centimetres, ground at z = 0. The surface is the outer edge of the coat.
Neutral pose: square stand, head level (nose 2 cm below the eyes), ears at rest, mouth shut, tail straight in the middle plane.
"""
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import Akima1DInterpolator, PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from shapely.geometry import Polygon, MultiPoint, Point, LineString, box
from shapely.affinity import scale
from shapely.ops import unary_union

HEAD = np.array([40.0, 0, 24.8])        # base of the skull, origin of the head tables
# The head is drawn, traced and cut in its own measure and is SIZE times as large on the animal, about the middle of its ball (PIVOT):
# "a slightly larger head is sweeter", review of 2026-12-22. grown() turns a point of the head tables into one of the animal, shrunk() turns it back.
SIZE, PIVOT = 1.12, np.array([46.6, 0, 21.7])
LINES = {k: np.array(v)+HEAD for k, v in json.loads(Path(__file__).with_name('lines.json').read_text())['lines'].items()}
LINES['pupil'][0, 0] = HEAD[0]+12.45        # on the front of the eyeball, which stands a little out of the opening
for _k, _s in dict(brow=(1.5, 1.2, 1.2), muzzle=(3, 1.2, 1.2)).items():      # takes out the noise of the tracing
    LINES[_k] = np.column_stack([gaussian_filter1d(LINES[_k][:, i], s, mode='wrap') for i, s in enumerate(_s)])

# x, top, bottom, half width, height of the widest place as a share
TRUNK = np.array([(-8.2, 20.4, 17.3, 2.2, 0.5), (-6.5, 22.9, 15.8, 3.8, 0.5), (-4.5, 23.8, 16.4, 4.02, 0.5), (-2.5, 24.8, 16.9, 4.25, 0.5), (-1, 25.4, 17.4, 4.5, 0.5), (1, 26.1, 17.7, 4.95, 0.5),
                  (3, 26.9, 17, 5.65, 0.49), (4.5, 27.4, 15.9, 6.25, 0.48), (6.2, 27.95, 14.9, 6.95, 0.46), (8, 28.5, 14, 7.55, 0.45), (10.4, 29.15, 13.4, 8.1, 0.44), (13, 29.7, 13, 8.4, 0.43),
                  (17.74, 30.4, 12.8, 8.4, 0.43), (21.89, 30.6, 12.8, 8.3, 0.43), (26.03, 30.3, 12.7, 8.3, 0.43), (30.17, 29.5, 12.2, 8.5, 0.44), (34, 28.5, 11, 8.6, 0.46), (37, 27.75, 10.3, 8.5, 0.47),
                  (39.8, 27.2, 10.7, 7.9, 0.48), (42.5, 27.1, 12.2, 7, 0.5), (44.6, 26.3, 14.2, 5.6, 0.5), (46.4, 24.5, 16.6, 3.2, 0.5), (47.2, 22, 18.8, 0.5, 0.5)])
_x = TRUNK[:, 0]
TRUNK[:, 2] -= np.interp(_x, (1, 3, 6.2, 8, 10.4, 13, 17.74, 26.03, 30.17, 34, 37, 39.8), (0, .3, 1.4, 1.9, 2.3, 2.5, 2.6, 2.5, 2.2, 1.2, .4, 0))        # trial: a deeper belly
TRUNK[:, 1] += np.interp(_x, (0, 8, 15, 22, 28, 33, 37, 40, 42.5, 44.6), (0, -.1, -.3, -.4, -.1, .5, .9, .9, .5, 0))        # trial: a flatter back, by filling the dip behind the head rather than by pressing on the spine
# The same for the head, counted from HEAD; the last two columns say how round the upper and the lower half are (2 = ellipse, more = squarer, less = more pointed).
# Depth of the face from two side frames of one adult; width, crown and nose tip from the designer's review.
SKULL = np.array([
    (-2.6, -1.55, -2.35, 0.4, 0.5, 2.1, 2.1),
    (-2.45, -1.05, -2.85, 0.95, 0.5, 2.2, 2.2),
    (-2.1, -0.4, -3.55, 1.7, 0.49, 2.3, 2.3),
    (-1.5, 0.45, -4.55, 2.75, 0.47, 2.3, 2.5),
    (-0.6, 1.13, -5.7, 4, 0.45, 2.3, 2.5),
    (0.4, 1.68, -6.7, 5.3, 0.43, 2.4, 2.5),
    (1.6, 2.18, -7.6, 6.35, 0.41, 2.6, 2.5),
    (3, 2.64, -8.28, 7, 0.39, 2.8, 2.5),
    (4.8, 3.04, -8.7, 7.37, 0.36, 2.8, 2.5),
    (6.2, 3.08, -8.97, 7.37, 0.35, 2.75, 2.5),
    (7.6, 2.9, -9.16, 6.99, 0.34, 2.5, 2.5),
    (8.7, 2.58, -9.15, 6.5, 0.33, 2.25, 2.5),
    (9.7, 2.18, -9.07, 6.01, 0.28, 2.1, 2.5),
    (10.6, 1.71, -9, 5.32, 0.36, 1.96, 2.5),
    (11.3, 1.26, -8.9, 4.36, 0.43, 1.8, 2.5),
    (11.85, 0.82, -8.7, 3.36, 0.42, 1.81, 2.5),
    (12.25, 0.42, -8.55, 2.87, 0.41, 1.84, 2.5),
    (12.6, -0.04, -8.52, 2.68, 0.4, 1.88, 2.5),
    (12.9, -0.55, -8.5, 2.54, 0.39, 1.92, 2.5),
    (13.15, -1.06, -8.45, 2.4, 0.38, 1.95, 2.5),
    (13.4, -1.68, -8.38, 2.25, 0.36, 1.93, 2.5),
    (13.58, -2.31, -8.47, 2.14, 0.36, 1.95, 2.5),
    (13.7, -3.09, -8.45, 2.05, 0.36, 1.96, 2.5),
    (13.8, -4.75, -8.4, 1.98, 0.38, 2, 2.5),
    (13.9, -5.15, -8.33, 1.9, 0.4, 2.06, 2.5),
    (14.1, -5.47, -8.22, 1.64, 0.3, 1.9, 2.5),
    (14.25, -5.72, -8.13, 1.36, 0.34, 1.9, 2.5),
    (14.37, -5.92, -8.05, 1.08, 0.38, 1.8, 2.4),            # the nose pad stands out from the white fur: wing, hollow of the nostril, round tip
    (14.5, -6.12, -8.0, 0.985, 0.4, 1.7, 2.3),
    (14.62, -6.3, -7.93, 0.96, 0.43, 1.8, 2.3),
    (14.71, -6.44, -7.88, 0.85, 0.45, 1.9, 2.3),
    (14.79, -6.56, -7.82, 0.71, 0.46, 2, 2.3),
    (14.88, -6.7, -7.74, 0.65, 0.46, 2.1, 2.3),
    (15.0, -6.88, -7.62, 0.6, 0.46, 2.2, 2.4),
    (15.1, -7.03, -7.5, 0.46, 0.45, 2.2, 2.5),
    (15.16, -7.12, -7.42, 0.3, 0.45, 2.2, 2.5)])
# Lower jaw, the same columns and how round the lower half is. Its upper edge is the line of the mouth.
JAW = np.array([
    (5.6, -7.6, -8.35, 1.5, .8, 2, 2), (6.6, -7.6, -8.86, 2.2, .8, 2, 2), (7.4, -7.6, -9.22, 2.5, .8, 2, 2), (8.2, -7.6, -9.46, 2.62, .8, 2, 2), (9.2, -7.6, -9.62, 2.6, .8, 2, 1.9), (10.2, -7.6, -9.64, 2.5, .8, 2, 1.9), (11.1, -7.6, -9.55, 2.35, .8, 2, 1.9), (11.8, -7.75, -9.42, 2.13, .8, 2, 1.9),
    (12.4, -7.95, -9.24, 1.87, .8, 2, 1.9), (13.0, -8.1, -9.03, 1.47, .8, 2, 1.9), (13.35, -8.2, -8.86, 1.05, .8, 2, 1.9), (13.62, -8.38, -8.66, .45, .8, 2, 1.9)])
TIP = HEAD[0]+15.16                      # the tip of the nose in the measure of the head
NOSE = PIVOT[0]+SIZE*(TIP-PIVOT[0])      # the foremost point of the animal
CHIN = JAW[:, 2].min()                   # the lowest point of the head, from HEAD
# Nostrils: a comma, open to the side. It begins low beside the middle line, rises, and runs outwards into the hollow of the wing. x, y, z from HEAD, half width.
NOSTRIL = np.array([(15.02, .43, -7.66, .015), (15.06, .35, -7.52, .03), (15.02, .39, -7.36, .045), (14.86, .57, -7.23, .07), (14.7, .8, -7.2, .04), (14.58, .92, -7.21, .02)])
# Legs, cut level: z, middle along x, half depth, middle along y, half width
FORE = np.array([(21.5, 37.4, 5, 4, 4.2), (18, 37.59, 5.8, 4.5, 4.3), (15, 36.9, 5.6, 4.8, 4.2), (12.13, 35.19, 4.9, 4.9, 3.95), (10.05, 34.14, 4.15, 4.9, 3.6), (8.12, 34.46, 3.55, 4.7, 3.2),
                 (6.14, 35.51, 3.1, 4.5, 2.9), (4.43, 36.34, 2.85, 4.4, 2.7), (2.5, 36.79, 2.85, 4.4, 2.65), (0.6, 36.9, 2.6, 4.4, 2.55), (0, 36.9, 2.2, 4.4, 2.35)])
HIND = np.array([(22, 9.2, 6.6, 3.9, 4.4), (18, 9.02, 6.9, 4.4, 4.4), (15, 9.7, 6.6, 4.7, 4.2), (12.13, 10.94, 5.9, 4.8, 3.9), (10.05, 10.62, 4.95, 4.7, 3.5), (8.12, 9.06, 4.05, 4.6, 3.1),
                 (6.14, 7.38, 3.35, 4.5, 2.85), (4.43, 6.43, 3.05, 4.4, 2.7), (2.5, 6.3, 3, 4.4, 2.65), (0.6, 6.6, 2.6, 4.4, 2.55), (0, 6.7, 2.2, 4.4, 2.35)])
# Feet, cut across: x, top, middle along y, half width. The toes point a little inwards.
FOREFOOT = np.array([(34.2, 3.0, 4.4, 1.9), (35.6, 4.6, 4.4, 2.65), (38, 4.5, 4.35, 3.1), (39.8, 3.7, 4.25, 3.2), (41.3, 2.9, 4.15, 2.95), (42.3, 2.1, 4.05, 2.4), (42.9, 1.2, 4.0, 1.6)])
HINDFOOT = np.array([(3.7, 2.6, 4.4, 1.8), (5, 4.6, 4.4, 2.5), (7.8, 4.5, 4.4, 2.7), (10.2, 3.6, 4.3, 2.8), (12, 2.8, 4.2, 2.7), (13.1, 2.1, 4.1, 2.3), (13.8, 1.2, 4.05, 1.6)])
# Five toes on every foot, from the innermost (1) to the outermost (5): how far the middle of the toe lies behind the front edge of the foot, how far
# towards the middle line of the animal, and its size. The first is short and sits far back on the inner side. No bare pads: the sole is wool.
FORETOES = np.array([(4.0, 2.4, .85), (2.15, 1.65, .95), (1.35, .55, 1), (1.35, -.65, 1), (2.75, -1.95, .92)])
HINDTOES = np.array([(4.3, 2.15, .85), (2.05, 1.55, .95), (1.35, .5, 1), (1.35, -.6, 1), (2.4, -1.7, .92)])
# Bones of the hand under the fur, left forepaw. The false thumb is an enlarged bone at the inner side of the wrist, behind the base of the first toe; it is not a toe.
FALSE_THUMB, PISIFORM = np.array([35.9, 2.75, 1.0]), np.array([35.2, 5.6, 1.3])
# Tail: way along its axis, radius. The axis leaves the rump at ROOT and falls by DROP degrees, a little less towards the tip.
TAIL = np.array([(0, 3.78), (3, 4.15), (7, 4.3), (12, 4.3), (18, 4.26), (25, 4.26), (31, 4.14), (34.9, 3.58), (37.2, 2.52), (38.4, 0.78)])
RUMP = 1.4                              # where the tail leaves the body as the fur shows it; the bones turn at ROOT, 2.8 cm further forward
ROOT, DROP = np.array([4.2, 0, 23.3]), (21, 13)

# Joints, from the mounted skeleton of one adult (humerus 10.3, radius 9.7, femur 10.9, tibia 11.0). Shoulder to hip is 33.1 there; here the trunk is 3 cm
# shorter between the legs, because a large head and tail on a short body look sweeter (choice of 2026-12-22).
# In front of knee and shin there is room for the skin as radiographs show it (Makungu et al. 2015): 1.3 to 1.5 cm from the axis of the bones, and short hair on it.
JOINTS = dict(
    fore=[('shoulder blade', (34.3, 2.6, 24.3)), ('shoulder', (38.5, 3.9, 18.3)), ('elbow', (31.89, 4.5, 10.47)), ('wrist', (36.9, 4.4, 2.3)), ('toes', (41.6, 4.1, .9))],
    hind=[('hip', (8.4, 3.3, 20.1)), ('knee', (14.39, 4.7, 11.01)), ('ankle', (5.8, 4.4, 4.2)), ('ball', (10.6, 4.3, 1.1)), ('toes', (12.6, 4.1, 0.8))])
SPINE = np.array([tuple(ROOT), (8, 0, 26), (15, 0, 27.2), (21.89, 0, 26.9), (28.51, 0, 25.4), (34, 0, 23.4), (38.5, 0, 21.6), (42, 0, 20.6), (45.6, 0, 21.4)])
BALLS = dict(head=(tuple(PIVOT), 6.3*SIZE), chest=((36.0, 0, 19), 9.1), hips=((11.0, 0, 20.6), 8.7))

VIEWS = dict(side=(0, 2, -1), front=(1, 2, 1), top=(0, 1, -1), bottom=(0, 1, -1))      # axes across and up the sheet, and the sign of the first; seen from below, left and right change places


def grown(p):
    return PIVOT+(np.asarray(p, float)-PIVOT)*SIZE


def shrunk(p):
    return PIVOT+(np.asarray(p, float)-PIVOT)/SIZE


def resized(shape, view, k=SIZE):
    """An outline of the head in the measure of the animal, or with k = 1/SIZE an outline of the animal in the measure of the head."""
    return scale(shape, k, k, origin=tuple(PIVOT[list(VIEWS[view][:2])]))


def nostril(view, side=1):
    from scipy.interpolate import splev, splprep
    q = np.array(splev(np.linspace(0, 1, 40), splprep(NOSTRIL.T, s=0)[0])).T
    c = [Point(a).buffer(r) for a, r in zip(flat(q[:, :3]+HEAD, view, side), q[:, 3])]
    return unary_union([unary_union(k).convex_hull for k in zip(c, c[1:])])


def dense(table, step=.12, smooth=True):
    """The table filled up along its first column."""
    t = table[np.argsort(table[:, 0])]
    x = np.unique(np.r_[np.arange(t[0, 0], t[-1, 0], step), t[-1, 0]])
    return np.column_stack([x, (Akima1DInterpolator if smooth else PchipInterpolator)(t[:, 0], t[:, 1:])(x)])


def ring(half, top, bottom, share, up=2.3, down=2.4, n=40):
    """Cross section: round above its widest place, fuller below it."""
    a = np.linspace(0, np.pi/2, n)
    wide = bottom+(top-bottom)*share
    y1, z1 = half*np.cos(a)**(2/up), (top-wide)*np.sin(a)**(2/up)
    y2, z2 = half*np.cos(a)**(2/down), (wide-bottom)*np.sin(a)**(2/down)
    right = np.r_[np.c_[y2, wide-z2][::-1], np.c_[y1, wide+z1][1:]]
    return np.r_[right, (right*[-1, 1])[::-1]]


def tube(table, view, origin=(0, 0, 0), smooth=True):
    """Trunk or head: sections across x."""
    d = dense(table, .12 if smooth else .03, smooth)
    x, top, bottom, half = d.T[:4]
    ox, _, oz = origin
    if view == 'side':
        return Polygon(np.r_[np.c_[x+ox, top+oz], np.c_[x+ox, bottom+oz][::-1]]).buffer(0)
    if view in ('top', 'bottom'):
        return Polygon(np.r_[np.c_[x+ox, half], np.c_[x+ox, -half][::-1]]).buffer(0)
    return unary_union([Polygon(ring(h, t+oz, b+oz, *r)) for _, t, b, h, *r in d[::4 if smooth else 12]])


def leg(table, foot, view, sign):
    d, f = dense(table), dense(foot)
    if view == 'side':
        a = Polygon(np.r_[np.c_[d[:, 1]+d[:, 2], d[:, 0]], np.c_[d[:, 1]-d[:, 2], d[:, 0]][::-1]])
        b = Polygon(np.vstack([f[:, :2], [(f[-1, 0]+.1, .5), (f[-1, 0]-.4, 0), (f[0, 0]+.5, 0), (f[0, 0], .8)]]))
        heel = unary_union([a.buffer(0), b.buffer(0)]).intersection(box(-99, -1, f[0, 0]+2, 3.2)).convex_hull        # one curve from the heel cord to the sole
        b = unary_union([b.buffer(0), heel])
    elif view == 'front':
        a = Polygon(np.r_[np.c_[sign*(d[:, 3]+d[:, 4]), d[:, 0]], np.c_[sign*(d[:, 3]-d[:, 4]), d[:, 0]][::-1]])
        b = unary_union([Polygon(ring(w, t, 0, .35, 2.4, 4)+[sign*y, 0]) for _, t, y, w in f[::4]])
    else:
        t = np.linspace(0, 2*np.pi, 60)
        a = unary_union([Polygon(np.c_[x+r*np.cos(t), sign*(y+w*np.sin(t))]) for _, x, r, y, w in d[::4]])
        b = Polygon(np.r_[np.c_[f[:, 0], sign*(f[:, 2]+f[:, 3])], np.c_[f[:, 0], sign*(f[:, 2]-f[:, 3])][::-1]])
    g = unary_union([a.buffer(0), b.buffer(0)])
    return round_off(g.buffer(2.5).buffer(-2.5) if view == 'front' else g, .7)       # from the front the paw widens out of the leg in one curve


TAILBONES = 35.5             # way along the tail to its last bone; what follows is hair


def axis():
    """Points along the middle of the tail."""
    s = np.linspace(0, TAIL[-1, 0], 200)
    a = -np.radians(np.interp(s, [0, TAIL[-1, 0]], DROP))
    step = np.gradient(s)
    return s, ROOT+np.c_[-np.cumsum(np.cos(a)*step), 0*s, np.cumsum(np.sin(a)*step)]


def tail(view):
    s, p = axis()
    r = PchipInterpolator(*TAIL.T)(s)
    i, j, _ = VIEWS[view]
    return unary_union([Point(q[i], q[j]).buffer(k) for q, k in zip(p, r)])


def round_off(shape, r):
    """Fills sharp hollows the way hair does."""
    return shape.buffer(r).buffer(-2*r).buffer(r) if r else shape


def head(view):
    return unary_union([tube(SKULL, view, HEAD, False), tube(JAW, view, HEAD, False)])


def side_of(table, x, z, origin=(0, 0, 0)):
    """How far the coat reaches sideways at one place of the trunk or the head; 0 where there is no coat."""
    d = dense(table, smooth=table is TRUNK)
    d = d[np.argmin(abs(d[:, 0]-(x-origin[0])))]
    q = ring(d[3], d[1]+origin[2], d[2]+origin[2], *d[4:], n=160)
    q = q[q[:, 0] >= 0]
    k = np.argmin(abs(q[:, 1]-z))
    return q[k, 0] if abs(q[k, 1]-z) < .15 else 0.


# The ear is one plush white band bent like the handle of a walking stick: a short arm on the forehead side, over the top, and a long arm
# down the outer side. A small pointed tuft goes on from the end of the long arm. Between the arms the ear is open at the bottom.
BAND = np.array([(0, .40), (.08, .47), (.3, .50), (.55, .54), (.8, .64), (1, .74)])        # share of the way, half width
TUFT = np.array([(0, .68), (.25, .64), (.5, .55), (.8, .3), (1, .05)])


def strip(key, width, view, sign):
    p = flat(LINES[key], view, sign)
    r = PchipInterpolator(*width.T)(np.linspace(0, 1, len(p)))
    c = [Point(q).buffer(k) for q, k in zip(p, r)]
    return unary_union([unary_union(k).convex_hull for k in zip(c, c[1:])])


def band(view, sign):
    b, q = strip('ear_band', BAND, view, sign), flat(LINES['ear_band'], view, sign)
    k = np.argsort(np.linalg.norm(LINES['ear_band']-LINES['ear_tip'][0], axis=1))[0]
    tip = Point(flat(LINES['ear_tip'], view, sign)[0]).buffer(.64)          # the upper outer corner, a soft one
    n = len(q)
    g = unary_union([b, *[unary_union([tip, Point(q[i]).buffer(.5)]).convex_hull for i in range(max(k-n//6, 0), min(k+n//6, n), 2)]]).buffer(-.3).buffer(.3)
    return g if view in ('front', 'side') else g.buffer(2.5).buffer(-2.5)      # from above and below the long arm stands on end: it widens without a step


def tuft(view, sign):
    return strip('ear_tuft', TUFT, view, sign)


def white(view, sign):
    """All that is white: band and tuft in one."""
    return unary_union([band(view, sign), tuft(view, sign)]).buffer(.12).buffer(-.12)


def hollow(view, sign):
    """The space between the two arms."""
    p = LINES['ear_band']
    return Polygon(flat(p, view, sign)).buffer(0) if view == 'front' else Polygon(flat(p, view, sign)).convex_hull


def shell(view, sign):
    """Black back of the ear, from the band to its root on the head."""
    p, root = LINES['ear_band'], LINES['ear_root']
    rows = [flat(p+(root-p)*t+[0, 0, 1.5*t*(1-t)], view, sign) for t in np.linspace(0, 1, 13)]
    g = [MultiPoint(np.vstack([a[i:i+2], b[i:i+2]])).convex_hull.buffer(.02) for a, b in zip(rows, rows[1:]) for i in range(len(p)-1)]
    return unary_union(g).buffer(.6).buffer(-.6).buffer(-.08).buffer(.08)


def ear(view, sign):
    return unary_union([white(view, sign), hollow(view, sign), shell(view, sign)])


def flat(points, view, sign=1):
    i, j, _ = VIEWS[view]
    return (np.atleast_2d(points)*[1, -sign if view == 'bottom' else sign, 1])[:, [i, j]]


def parts(view):
    """Outlines from the back to the front of the picture."""
    out = []
    sides = [('R', -1), ('L', 1)]
    add = lambda name, shape: out.append((name, shape))
    ears = lambda: [add('ear'+n, resized(ear(view, s), view)) for n, s in sides if view != 'side' or s > 0]
    if view == 'bottom':
        add('tail', tail(view)); ears(); add('trunk', tube(TRUNK, view)); add('head', resized(head(view), view))
        for n, s in sides:
            add('hind'+n, leg(HIND, HINDFOOT, view, -s)); add('fore'+n, leg(FORE, FOREFOOT, view, -s))
        return out
    if view == 'top':
        for n, s in sides:
            add('fore'+n, leg(FORE, FOREFOOT, view, s)); add('hind'+n, leg(HIND, HINDFOOT, view, s))
        add('tail', tail(view)); add('trunk', tube(TRUNK, view))
    elif view == 'side':
        add('tail', tail(view)); add('trunk', tube(TRUNK, view)); add('hindL', leg(HIND, HINDFOOT, view, 1)); add('foreL', leg(FORE, FOREFOOT, view, 1))
    else:
        add('tail', tail(view))
        for n, s in sides:
            add('hind'+n, leg(HIND, HINDFOOT, view, s))
        add('trunk', tube(TRUNK, view))
        for n, s in sides:
            add('fore'+n, leg(FORE, FOREFOOT, view, s))
    add('head', resized(head(view), view)); ears()
    return out


def outline(view, names=None):
    return unary_union([s for n, s in parts(view) if names is None or n.rstrip('LR') in names or n in names])
