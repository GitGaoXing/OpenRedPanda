"""Bends the animal of panda.py at its joints: bone lengths and flesh stay those of the size table, only the angles change.

Trunk, head, tail and feet are stacks of rings from the size table, the legs rows of balls. They follow the bones beside them, so a pose is a list of joint
places and the outline is a projection from any direction. Left is +y as in panda.py.
"""
import numpy as np
import shapely
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import unary_union
import panda as A

SPINE, HIND, FORE = A.SPINE, [np.array(p) for _, p in A.JOINTS['hind']], [np.array(p) for _, p in A.JOINTS['fore']]
length = lambda chain: [float(np.linalg.norm(b-a)) for a, b in zip(chain, chain[1:])]
SKULL = np.array(A.BALLS['head'][0])                    # the head turns about the middle of its ball
PIVOT = .05                                             # the shoulder blade turns about a point this far down from its upper edge, as in other small mammals (Fischer et al. 2002, doi 10.1242/jeb.205.9.1315)
SLACK = dict(fore=(.45, 20.), hind=(0., 20.))           # see `slack`: chosen by how few folds the bare skin has in all motions, not measured on an animal
# How far joints bend and stretch, degrees between the bones: median of awake cats (Jaeger et al. 2007, doi 10.2460/ajvr.68.8.822), for want of a red panda.
RANGE = dict(shoulder=(32, 164), elbow=(22, 162), wrist=(22, 198), hip=(32, 166), knee=(24, 166), ankle=(22, 167))
TWIST = .2                                              # what the forearm of a raised arm takes of the turn of the hand: nothing where the hand stands on the ground, .5 where it is turned far to hold something


def turn(a, axis='y'):
    """Turn by `a` degrees. About y: nose up. About x: the left side up. About z: nose to the left."""
    c, s = np.cos(np.radians(a)), np.sin(np.radians(a))
    return np.array(dict(y=[[c, 0, -s], [0, 1, 0], [s, 0, c]], x=[[1, 0, 0], [0, c, -s], [0, s, c]], z=[[c, -s, 0], [s, c, 0], [0, 0, 1]])[axis])


def swing(a, b):
    """The shortest turn that brings direction a onto direction b."""
    a, b = a/np.linalg.norm(a), b/np.linalg.norm(b)
    v, c = np.cross(a, b), a@b
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3)+k+k@k/(1+c)


def reach(a, c, l1, l2, pole):
    """Middle joint between a and c for two bones of given length, on the side of `pole`; says how far the ends are apart as a share of the full length."""
    d = c-a
    L = np.linalg.norm(d)
    u, m = d/L, min(L, .999*(l1+l2))
    x = (l1*l1-l2*l2+m*m)/(2*m)
    p = np.asarray(pole, float)
    p = p-u*(p@u)
    return a+u*x+p/np.linalg.norm(p)*np.sqrt(max(l1*l1-x*x, 0)), L/(l1+l2)


def hinged(rest, now, stiff=None):
    """Turns of the two bones on either side of an elbow or a knee, from three joints in the size table and the same three in the pose. Both joints are hinges: the lower bone bends only in the plane
    that goes with the upper one, so the upper bone turns about its own length, in shoulder or hip, until that plane is the plane of the pose. The elbow of a walking rat leaves its plane by about
    a degree, while its upper arm turns by 54 about itself (Bonnan et al. 2016, doi 10.1371/journal.pone.0149377).
    `stiff`, the turn of the bone above, gives what was drawn before 2026-12-29: no bone turns about itself, and the joint gives way sideways."""
    if stiff is not None:
        first = swing(stiff@(rest[1]-rest[0]), now[1]-now[0])@stiff
        return first, swing(first@(rest[2]-rest[1]), now[2]-now[1])@first

    def axes(p):
        u, v = p[1]-p[0], p[2]-p[1]
        n = np.cross(u, v)/np.linalg.norm(np.cross(u, v))
        return [np.stack([k/np.linalg.norm(k), n, np.cross(k/np.linalg.norm(k), n)], 1) for k in (u, v)]
    return tuple(b@a.T for a, b in zip(axes(rest), axes(now)))


def twisted(lower, hand, along, share):
    """The forearm once it has taken a share of the turn of the hand about its length `along`: its two bones cross each other, the wrist turns less."""
    return about(along, share*spin(hand@lower.T, along))@lower


def spin(R, along):
    """How far R turns about an axis, radians."""
    a = 2*np.arctan2(np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])@along/np.linalg.norm(along), 1+np.trace(R))
    return (a+np.pi) % (2*np.pi)-np.pi


def about(along, a):
    """A turn by `a` radians about an axis."""
    x, y, z = along/np.linalg.norm(along)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K


def angle(a, b, c):
    """Angle at b, degrees."""
    u, v = a-b, c-b
    return float(np.degrees(np.arccos(np.clip(u@v/np.linalg.norm(u)/np.linalg.norm(v), -1, 1))))


class Frame:
    """A bone: the place it had in the size table, the place it has now, and its turn."""
    def __init__(self, old, new, R):
        self.old, self.new, self.R = np.array(old, float), np.array(new, float), np.array(R, float)

    def __call__(self, p):
        return (np.asarray(p, float)-self.old)@self.R.T+self.new


def spine(hips, pelvis, bends, yaws=None, rolls=None):
    """Frames of the bones of the back. `hips` is the middle between the hip joints, `pelvis` the turn of the pelvis, `bends` how much each later bone turns further.
    `yaws` (nose to the left) and `rolls` (left side up) are the sideways turns of the pelvis and of every bone in front of it, against the way the animal goes."""
    if len(bends) != len(SPINE)-3:
        raise ValueError(f'{len(SPINE)-3} bends are needed, one for every bone in front of the pelvis')
    old = np.array([HIND[0][0], 0, HIND[0][2]])
    n = len(bends)+1
    side = [turn(y, 'z')@turn(x, 'x') for y, x in zip(yaws if yaws is not None else [0]*n, rolls if rolls is not None else [0]*n)]
    pitch = np.cumsum([pelvis, *bends])
    out = [Frame(old, hips, side[0]@turn(pitch[0]))]*2
    end = out[0](SPINE[2])
    for i in range(2, len(SPINE)-1):
        out.append(Frame(SPINE[i], end, side[i-1]@turn(pitch[i-1])))
        end = out[-1](SPINE[i+1])
    return out


def soft(at, centres, width):
    """Weights of bones for places along a row of bones: each place takes its two nearest."""
    w = np.zeros((len(at), len(centres)))
    for k, x in enumerate(at):
        i = int(np.clip(np.searchsorted(centres, x)-1, 0, len(centres)-2))
        t = np.clip((x-centres[i])/(centres[i+1]-centres[i]), 0, 1)
        t = np.clip((t-.5)/width+.5, 0, 1)
        t = t*t*(3-2*t)
        w[k, i], w[k, i+1] = 1-t, t
    return w


def move(rings, weights, frames):
    return sum(weights[:, i, None, None]*f(rings) for i, f in enumerate(frames))


def rings(table, origin=(0, 0, 0), smooth=True, step=5):
    """Trunk or head: rings across x. Row by row, the points run from the lower right over the top to the lower left."""
    d = A.dense(table, smooth=smooth)
    d = d[np.unique(np.r_[np.arange(0, len(d), step), len(d)-1])]
    o = np.asarray(origin, float)
    return np.array([np.c_[np.full(len(q), x+o[0]), q+[o[1], o[2]]] for x, t, b, h, *r in d for q in [A.ring(max(h, .01), t, b, *r, n=16)]])


TRUNK, HEAD, JAW = rings(A.TRUNK), A.grown(rings(A.SKULL, A.HEAD, False)), A.grown(rings(A.JAW, A.HEAD, False))
MIDDLE = (SPINE[1:, 0]+SPINE[:-1, 0])/2


class Balls:
    """Flesh of a leg: the level cuts of the size table (half depth and half width `cut`), carried by the bones, and in each the largest ball that stays inside the leg of the table (`a` deep, `b` wide). The cuts give the shape, the balls keep a bent joint full."""
    def __init__(self, c, a, b, axes, cut):
        self.c, self.a, self.b, self.axes, self.cut = c, a, b, axes, cut

    def part(self, k):
        return Balls(self.c[k], self.a[k], self.b[k], [q[k] for q in self.axes], self.cut[k])


def limb_flesh(table, foot):
    d, f = A.dense(table)[::4], A.dense(foot)[::3]
    d = d[d[:, 0] > 1.6]
    room = []
    for m, h in ((1, 2), (3, 4)):                     # distance from the middle of each cut to the edge of the leg, from the side and from the front
        side = Polygon(np.r_[np.c_[d[:, m]-d[:, h], d[:, 0]], np.c_[d[:, m]+d[:, h], d[:, 0]][::-1]])
        room.append([side.exterior.distance(Point(p)) for p in d[:, [m, 0]]])
    leg = np.c_[d[:, [1, 3, 0]], np.transpose(room), d[:, [2, 4]]]
    paw = np.array([np.c_[np.full(30, x), A.ring(w, t, 0, .35, 2.4, 4, n=8)+[y, 0]] for x, t, y, w in f])
    return leg, paw


LEGS = dict(hind=limb_flesh(A.HIND, A.HINDFOOT), fore=limb_flesh(A.FORE, A.FOREFOOT))


def carry(leg, m, w, frames):
    """The balls of one leg on its bones."""
    c = leg[:, :3]*m
    axes = [sum(w[:, i, None]*f.R[:, k] for i, f in enumerate(frames)) for k in (0, 1)]
    return Balls(sum(w[:, i, None]*f(c) for i, f in enumerate(frames)), leg[:, 3], leg[:, 4], [q/np.linalg.norm(q, axis=1, keepdims=True) for q in axes], leg[:, 5:])


def leg_weights(z, joints, blur):
    """Which bone a ring at height z of the standing leg belongs to; `joints` are the heights where one bone hands over to the next."""
    w = np.zeros((len(z), len(joints)+1))
    s = [np.clip((j-z)/b+.5, 0, 1) for j, b in zip(joints, blur)]
    s = [k*k*(3-2*k) for k in s]
    left = np.ones(len(z))
    for i, k in enumerate(s):
        w[:, i] = left*(1-k)
        left = left*k
    w[:, -1] = left
    return w


TIP = dict(hind=np.array([A.HINDFOOT[-1, 0]-1.6, 0, 0]), fore=np.array([41.0, 0, 0]))       # the front of the sole, where the foot stands; a closing hand bends about this line
BALL = dict(hind=np.array([10.65, 0, 1.35]), fore=np.array([39.85, 0, 1.55]))                # the knuckles at the roots of the toes: about them the foot rolls off the ground, while the toes stay on it


class Leg:
    """One posed leg: joint places, frames of its bones and what the joints do."""


def bend(chain):
    """Which way the middle joint of three points out in the size table."""
    a, b, c = chain
    u = (c-a)/np.linalg.norm(c-a)
    return b-a-u*((b-a)@u)


def front(x, kind):
    """How far a point of the standing foot belongs to the toes, which bend at their knuckles."""
    return np.clip((x-BALL[kind][0]+1.1)/2.2, 0, 1)


def tread(paw, foot, kind, toes):
    """The foot as a solid whose toes have a frame of their own."""
    w = front(paw[:, 0, 0], kind)
    return foot(paw) if toes is foot else move(paw, np.c_[1-w, w], [foot, toes])


def hand(q):
    """Points of the standing forefoot on a raised hand: the fur behind the wrist, on which the foot rests, belongs partly to the forearm there.
    From the end of the palm to the tips of the toes that leaves 7.5 cm, .45 of the width of the head; four photos of raised hands give .39 to .54."""
    q = np.array(q, float)
    x = q[..., 0]
    q[..., 0] = np.where(x < FORE[3][0], FORE[3][0]+(x-FORE[3][0])*.55, x)
    return q


def over(x, end, wide):
    """How far x goes beyond `end`, setting in gently `wide` before it."""
    d = max(x-end+wide, 0)
    return d*d/(4*wide) if d < 2*wide else d-wide


def yielding(f, sho, wrist, l1, l2):
    """The shoulder blade of a foreleg that reaches far. Muscles and ligaments stop the elbow before the leg is a straight line (RANGE); from there on the blade slides on the rib cage towards the hand."""
    longest = np.sqrt(l1*l1+l2*l2-2*l1*l2*np.cos(np.radians(RANGE['elbow'][1])))
    for _ in range(6):
        d = wrist-f(sho); far = over(np.linalg.norm(d), longest, .4)
        if far < 1e-4:
            break
        f = Frame(f.old, f.new+d/np.linalg.norm(d)*far, f.R)
    return f


def fore(chest, sign, wrist=None, paw=None, blade=0., pole=None, aim=None, toes=None, glide=0., yaw=0., rolls=True, twist=0.):
    """Foreleg from the chest frame. Either `wrist` is a place and the elbow follows, or `aim` gives directions of upper arm and forearm.
    `blade` turns the shoulder blade (degrees, lower end forward), `glide` shifts it forward on the rib cage. `paw` is the turn of the hand, `yaw` how far it then points outwards.
    `twist` is the share of the forearm in the turn of the hand. Without `rolls` the upper arm does not turn about itself and the elbow gives way sideways, see `hinged`."""
    m = np.array([1, sign, 1.])
    top, sho, elb, wri, toe = [p*m for p in FORE]
    g = Leg(); g.rolls, g.share = rolls, twist if rolls else 0.
    B = chest.R@turn(blade)
    pin = top+(sho-top)*PIVOT
    f0 = Frame(pin, chest(pin)+[glide, 0, 0], B)
    S = f0(sho)
    l1, l2 = length(FORE)[1:3]
    if aim is None:
        way = bend((sho, elb, wri)) if pole is None else pole
        f0 = yielding(f0, sho, np.asarray(wrist, float), l1, l2)
        S = f0(sho)
        E, g.stretch = reach(S, wrist, l1, l2, way)
        W = wrist
    else:
        u, v = [np.asarray(k, float)*m/np.linalg.norm(k) for k in aim]
        E = S+l1*u
        W, g.stretch = E+l2*v, 0
    R1, R2 = hinged((sho, elb, wri), (S, E, W), None if rolls else B)
    R3 = turn(yaw*sign, 'z')@(np.eye(3) if paw is None else np.asarray(paw, float))
    if rolls:
        R2 = twisted(R2, R3, W-E, twist)
    g.frames = [f0, Frame(sho, S, R1), Frame(elb, E, R2), Frame(wri, W, R3)]
    end = g.frames[3](toe)
    a, b = LEGS['fore']
    b = b*m
    w = leg_weights(a[:, 2], (17.6, 9.6, 2.6), (6, 5, 2.6))
    # The bone slides under the skin: the flesh of the shoulder goes along fore and aft, but takes only half of the turn and a third of the rise.
    rise = (S-chest(sho))@chest.R
    skin = Frame(sho, chest(sho)+chest.R@(rise*[1, 1, .3 if rise[2] > 0 else 1]), chest.R@turn(blade/2))
    g.toes = g.frames[3] if toes is None else Frame(BALL['fore'], g.frames[3](BALL['fore']), turn(yaw*sign, 'z')@turn(toes))
    g.solid = [carry(a, m, w, [skin, slack(g, 'fore', sign), *g.frames[2:]]), tread(b if aim is None else hand(b), g.frames[3], 'fore', g.toes)]
    g.joints = np.array([f0(top), S, E, W, g.toes(toe)])
    g.angles = dict(shoulder=angle(g.joints[0], S, E), elbow=angle(S, E, W), wrist=angle(E, W, end))
    return g


def hind(pelvis, sign, ankle, foot=0., pole=None, yaw=0., toes=None, rolls=True):
    """Hind leg from the pelvis frame down to an ankle. `foot` turns the foot (degrees, toes up), `rolls` is as in `fore`."""
    m = np.array([1, sign, 1.])
    hip, kne, ank, bal, toe = [p*m for p in HIND]
    g = Leg(); g.rolls = rolls
    H = pelvis(hip)
    l1, l2 = length(HIND)[:2]
    K, g.stretch = reach(H, ankle, l1, l2, bend((hip, kne, ank)) if pole is None else pole)
    R1, R2 = hinged((hip, kne, ank), (H, K, ankle), None if rolls else pelvis.R)
    R3 = turn(yaw*sign, 'z')@turn(foot)
    g.frames = [pelvis, Frame(hip, H, R1), Frame(kne, K, R2), Frame(ank, ankle, R3)]
    g.joints = np.array([H, K, ankle, g.frames[3](bal), g.frames[3](toe)])
    a, b = LEGS['hind']
    b = b*m
    w = leg_weights(a[:, 2], (19.5, 10.4, 4.0), (7, 6, 3))
    g.toes = g.frames[3] if toes is None else Frame(BALL['hind'], g.frames[3](BALL['hind']), turn(yaw*sign, 'z')@turn(toes))
    g.solid = [carry(a, m, w, [pelvis, slack(g, 'hind', sign), *g.frames[2:]]), tread(b, g.frames[3], 'hind', g.toes)]
    back = pelvis.R@np.array([12, 0, 3.6])              # the line of the pelvis, against which the hip angle is counted
    g.angles = dict(hip=angle(H+back, H, K), knee=angle(H, K, ankle), ankle=angle(K, ankle, g.joints[3]))
    g.joints[4] = g.toes(toe)                            # the toes go with their fur, which rolls over the front of the sole
    return g


def slack(g, kind, sign):
    """The upper bone of a leg as flesh and skin follow it. They are tied to ribs and belly as well, and the skin is loose: a small turn of the bone about its own length
    leaves them behind, of a large one they take a share. SLACK holds that share and the turn, in degrees, at which they take half of it."""
    f = g.frames[1]
    if not g.rolls:
        return f
    p = np.array(FORE[1:3] if kind == 'fore' else HIND[:2])*[1, sign, 1]
    along = p[1]-p[0]
    R = swing(g.frames[0].R@along, f.R@along)@g.frames[0].R     # the same bone if it did not turn about itself
    a, (share, late) = spin(f.R@R.T, f.R@along), SLACK[kind]
    return Frame(f.old, f.new, about(f.R@along, share*a**3/(a*a+np.radians(late)**2))@R)


def tail(pelvis, course, sway=((0, 0), (40, 0))):
    """The tail as rings along its axis. `course` gives (way, slope in degrees) in the world: 180 is straight back, 200 back and down; `sway` (way, degrees) is how far it points to the right."""
    from scipy.interpolate import PchipInterpolator
    s, p = A.axis()
    r = PchipInterpolator(*A.TAIL.T)(s)
    e = np.linspace(0, 1, 260)**.6*(s+r).max()           # the tail is the sweep of a ball, as in panda.py, so its end is round
    s, r = e, np.sqrt(np.maximum(np.nanmax(np.where(abs(e[:, None]-s) < r, r**2-(e[:, None]-s)**2, 0), axis=1), 1e-4))
    slope = np.radians(np.interp(s, *np.array(course, float).T))
    step = np.diff(s, prepend=0.)
    aside = np.radians(PchipInterpolator(*np.array(sway, float).T)(s))
    d = np.c_[np.cos(slope)*np.cos(aside), np.cos(slope)*np.sin(aside), np.sin(slope)]
    line = pelvis(A.ROOT)+np.cumsum(d*step[:, None], axis=0)
    n = np.c_[-np.sin(slope)*np.cos(aside), -np.sin(slope)*np.sin(aside), np.cos(slope)]
    cross = np.c_[-np.sin(aside), np.cos(aside), 0*s]
    t = np.linspace(0, 2*np.pi, 24, endpoint=False)
    out = line[:, None]+r[:, None, None]*(np.cos(t)[None, :, None]*n[:, None]+np.sin(t)[None, :, None]*cross[:, None])
    return s, line, out


SIDE, FRONT, BACK = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]]), np.array([[0, 1., 0], [0, 0, 1], [1, 0, 0]]), np.array([[0, -1., 0], [0, 0, 1], [-1, 0, 0]])


def shadow(solid, V):
    """Outline of a stack of rings seen along the third row of V."""
    if isinstance(solid, Balls):
        q = solid.c@V[:2].T
        d = np.gradient(q, axis=0)
        u = np.c_[-d[:, 1], d[:, 0]]/np.maximum(np.linalg.norm(d, axis=1), 1e-6)[:, None]@V[:2]
        r = np.hypot(solid.a*(u*solid.axes[0]).sum(1), solid.b*(u*solid.axes[1]).sum(1))
        g = shapely.buffer(shapely.points(q), np.maximum(r, .8*np.minimum(solid.a, solid.b)), quad_segs=8)
        t = np.linspace(0, 2*np.pi, 28, endpoint=False)
        flat = q[:, None]+solid.cut[:, 0, None, None]*np.cos(t)[None, :, None]*(solid.axes[0]@V[:2].T)[:, None]+solid.cut[:, 1, None, None]*np.sin(t)[None, :, None]*(solid.axes[1]@V[:2].T)[:, None]
        flat = [MultiPoint(k) for k in flat]
        return unary_union([unary_union([a, b]).convex_hull for g in (g, flat) for a, b in zip(g, g[1:])])
    q = np.asarray(solid)@V[:2].T
    return unary_union([MultiPoint(np.vstack([a, b])).convex_hull for a, b in zip(q, q[1:])]).buffer(.02)


def band(solid, V):
    """The same for open strips, where every row is a piece of a ring."""
    q = np.asarray(solid)@V[:2].T
    return unary_union([MultiPoint(np.vstack([a[i:i+2], b[i:i+2]])).convex_hull.buffer(.03) for a, b in zip(q, q[1:]) for i in range(len(a)-1)])


def stretched(q, upper, lower):
    """Neck fur of an upright animal. On four feet the neck is drawn in and its fur stands off between shoulders and head; with the neck stretched it lies closer.
    Points of the trunk in front of the shoulder blade move towards the bones of the neck: `upper` and `lower` are the shares of the distance that go above and below them."""
    q = np.array(q, float)
    x, z = q[..., 0], q[..., 2]
    t = np.clip((x-33)/9, 0, 1)
    c = np.interp(x, SPINE[:, 0], SPINE[:, 2])
    q[..., 2] = c+(z-c)*(1-t*t*(3-2*t)*np.where(z > c, upper, lower))
    return q


class Body:
    """A whole pose. `look` turns the head to the left, `neck` is the pull of `stretched`."""
    def __init__(self, hips, pelvis=0, bends=(0,)*6, head=0, head_at=None, course=((0, 201), (40, 193)), yaws=None, rolls=None, sway=((0, 0), (40, 0)), look=0, neck=(0, 0)):
        self.back = spine(np.asarray(hips, float), pelvis, bends, yaws, rolls)
        self.pelvis, self.chest = self.back[0], self.back[5]
        top = self.back[-1]
        self.head = Frame(SKULL, top(SKULL) if head_at is None else head_at, turn(look, 'z')@turn(head))
        w = soft(TRUNK[:, 0, 0], MIDDLE, .8)
        n = np.clip((TRUNK[:, 0, 0]-44)/3, 0, 1)*.7                # the throat goes with the head
        self.neck = neck
        self.trunk = move(stretched(TRUNK, *neck), np.c_[w*(1-n)[:, None], n], self.back+[self.head])
        self.skull, self.jaw = self.head(HEAD), self.head(JAW)
        self.way, self.tail_line, self.tail = tail(self.pelvis, course, sway)
        self.tailbones = lambda: self.tail_line[self.way < A.TAILBONES]
        self.line = np.array([f(p) for f, p in zip(self.back, SPINE)]+[self.back[-1](SPINE[-1])])
        self.legs = {}

    def solids(self, legs=True):
        out = dict(tail=[self.tail], trunk=[self.trunk], head=[self.skull, self.jaw])
        if legs:
            out |= {k: g.solid for k, g in self.legs.items()}
        return out

    def outline(self, name, V):
        return unary_union([shadow(s, V) for s in self.solids()[name]])


# Walk on the ground, means of three adults (Plocek & Dunham 2023, doi 10.1002/jez.2725, table 3): a stride is .71 body lengths, a foot is on the ground
# for 66.5 % of it, and the forefoot lands 21.1 % after the hind foot of the same side.
# The outlines of Beiguo in three passages (BV1i4oHBYEip, 9.2 to 10.2, 14.3 to 16 and 50.6 to 52.9 s) fit the same stride, ground time and order of the feet; the time of a stride, 1.1 s,
# is their mean (.92, 1.14 and 1.19 s; the three adults above take .89 s).
STRIDE, TIME, DUTY, PHASE = .71*(A.NOSE-A.RUMP), 1.1, .665, .211
LANDS = dict(hindL=0., foreL=PHASE, hindR=.5, foreR=.5+PHASE)
ease = lambda t: (lambda k: k*k*(3-2*k))(np.clip(t, 0, 1))
# How the foot turns over a stride: share of the ground time or of the swing, degrees (toes down is negative). Read off the side view frames.
# The hind foot of a red panda is planted flat, unlike that of a dog or a cat: the whole sole bears on the ground for the first half of the ground time, then the heel comes up, and at four fifths some 6 cm of
# the sole still touch (BV1RkzTB5EQZ, 38.8 to 39.6 s, seen from the side on bare earth; BV1Ki42197qX, 0.1 to 1.0 s, on rock).
GROUND = dict(hind=[(0, 0), (.45, 0), (.55, -3), (.65, -9), (.75, -19), (.85, -35), (1, -70)], fore=[(0, 0), (.35, 0), (.6, -10), (.82, -30), (1, -70)])
SWING = dict(hind=[(0, -70), (.16, -79), (.4, -55), (.64, -23), (.86, -1), (1, 0)], fore=[(0, -70), (.25, -90), (.6, -42), (.85, 4), (1, 0)])
LIFT = dict(hind=4.3, fore=4.4)
CLAWS = dict(hind=np.array([[11.5, 1.2, .1], [13.7, 2.4, .1], [14.6, 3.6, .1], [14.6, 4.9, .1], [13.5, 6.2, .1]]),       # ends of the claws of the standing left feet
             fore=np.array([[41.0, .8, .1], [42.9, 2.2, .1], [43.8, 3.5, .1], [43.8, 4.9, .1], [42.4, 6.5, .1]]))
SHIFT = dict(hind=-3.4, fore=-3.0)           # middle of the ground time against the standing pose; both fit the outlines of Beiguo


# The shoulder blade carries the shoulder joint along: turn (degrees, lower end forward) and glide on the rib cage (cm) at landing and at lift-off.
BLADE, GLIDE = (31, -16), (1.5, -1.5)
# From the front (degrees, cm): the forefeet turn in and land beside the midline, the hind feet turn out a little. Read off head-on frames and photos of walking animals.
YAW = dict(hind=8, fore=-20)
TRACK = dict(hind=3.8, fore=1.6)             # how far beside the midline the toes come down
ASIDE = dict(hind=.6, fore=3.3)              # how far a swinging foot goes out around the standing one


def footstep(kind, p):
    """Place of the ankle or wrist, turn of the foot, turn of its toes and whether it bears weight, at share p of the stride counted from landing; seen from the body."""
    tip, ball, j = TIP[kind], BALL[kind], HIND[2] if kind == 'hind' else FORE[3]
    side = np.array([0, TRACK[kind], 0])
    a = SHIFT[kind]+DUTY*STRIDE/2

    def on(share, table):
        k = np.interp(share, *np.array(table, float).T)
        return tip+turn(YAW[kind], 'z')@(ball-tip+turn(k)@(j*[1, 0, 1]-ball)), k
    if p < DUTY:
        q, k = on(p/DUTY, GROUND[kind])
        return q+side+[a-STRIDE*p, 0, 0], k, 0., True
    s = (p-DUTY)/(1-DUTY)
    q0, q1 = on(1, GROUND[kind])[0]+[a-STRIDE*DUTY, 0, 0], on(0, GROUND[kind])[0]+[a, 0, 0]
    k = np.interp(s, *np.array(SWING[kind], float).T)
    q = q0+(q1-q0)*(.28*s+.72*ease(s))
    return q+side+[0, ASIDE[kind]*np.sin(np.pi*s), LIFT[kind]*np.sin(np.pi*s)**1.2], k, k*min(s/.15, 1), False


# Sideways turns of a walk: degrees to either side, and the share of the stride (0: the left hind foot lands) at which they are farthest.
# Tail: how far its first, middle and last third point off the line of travel, from 36 frames of a red panda seen from behind (BV1JV411n76R, 48.8 to 50.6 s, three strides).
# Pelvis: a walking dog (motion capture of Zhang et al. 2018) turns it 11 degrees; with 13 the root of the tail moves aside as far as in those frames. The chest follows the dog.
PELVIS_YAW, PELVIS_ROLL, CHEST_YAW, CHEST_ROLL = (13, 0.), (3, .33), (6, PHASE), (3, PHASE+.33)
TAIL_YAW = ((8, 0.), (10.7, .045), (12.3, .073))
# Beiguo carries the tail straight back while walking (BV1i4oHBYEip 2, 26, 29.5 and 53 s; BV1h9bz66ERo 47.4 s): it goes on where the back ends, 2 to 17 degrees below level as a whole, and only its last third droops.
WALKTAIL = ((0, 200), (10, 194), (24, 192), (40, 203))


def sideways(t, much=1.):
    """Yaws and rolls of the bones of the back and the sway of the tail at share t of the stride."""
    c = lambda a, when: much*a*np.cos(2*np.pi*(t-when))
    p, q = np.array([-c(*PELVIS_YAW), c(*PELVIS_ROLL)]), np.array([-c(*CHEST_YAW), c(*CHEST_ROLL)])
    turns = np.array([p*(1-k)+q*k for k in (0, .6, .95, 1, 1)]+[q*0, -q])     # the loin takes most of the bend, the neck keeps the head on the line
    a = [c(*k) for k in TAIL_YAW]
    return turns[:, 0], turns[:, 1], ((0, p[0]), (5, a[0]), (12, a[0]), (22, a[1]), (34, a[2]), (40, a[2]))


def walk(t, much=1.):
    """Pose at share t of the stride; 0 is where the left hind foot lands. Back and tail as in the frames of a walking animal; the head is carried as Beiguo does on average, lower than at rest.
    `much` scales the sideways turns; the middle of the trunk stays on the line of travel."""
    yaws, rolls, sway = sideways(t, much)
    make = lambda y: Body((HIND[0][0], y, HIND[0][2]+1.2+.35*np.cos(4*np.pi*(t-.33))), pelvis=-2, bends=(-2.4, -2.4, -2.4, 0, 4.5, 4.5), head=-10, course=WALKTAIL, yaws=yaws, rolls=rolls, sway=sway)
    b = make(-make(0).line[3:6, 1].mean())
    b.down = {}
    for name, start in LANDS.items():
        k = 1 if name[-1] == 'L' else -1
        q, foot, toes, b.down[name] = footstep(name[:4], (t-start) % 1)
        q = q*[1, k, 1]
        if name[:4] == 'hind':
            make = lambda q: hind(b.pelvis, k, q, foot, yaw=YAW['hind'], toes=toes)
        else:
            p = (t-start) % 1
            u = .5+.5*np.cos(np.pi*(p/DUTY if p < DUTY else (1-p)/(1-DUTY)))        # 1 at landing, 0 at lift-off
            make = lambda q: fore(b.chest, k, q, turn(foot), blade=BLADE[1]+(BLADE[0]-BLADE[1])*u, toes=toes, glide=GLIDE[1]+(GLIDE[0]-GLIDE[1])*u, yaw=YAW['fore'])
        g = make(q)
        low = g.solid[1][..., 2].min()
        if not b.down[name]:
            low = min(low, g.toes(CLAWS[name[:4]]*[1, k, 1])[:, 2].min())
        if low < 0:                                 # a foot that tips over its toes as it leaves the ground does not dip into it, nor do its claws
            g = make(q-[0, 0, low])
        b.legs[name] = g
    return b


# Directions of upper arm and forearm of a raised hand, left side: the upper arm hangs down and outwards beside the ribs, 36 degrees from them, or it would be squeezed against the chest and the forearm would seem to grow out of the body; the elbow is closed, the forearm stands upright from the side and leans 30 degrees outwards from the front
# (Bilibili BV1aw411R7Y7 9 s: 27 and 34 degrees; BV1VvWC6rENZ 64 s; an animal that holds its head instead, BV1oq4y1f7tJ 5.2 s, has them upright).
RAISED = (.260, .588, -.766), (-.030, .495, .868)
LEAN = 24                                               # degrees by which a raised hand tips outwards with its forearm


def threat(heel=0, toe_x=6.84, hip=23.2, apart=20, wide=6.6, out=12, blade=20):
    """Upright with raised hands. Trunk and legs after a photo from the side (supplied by the user, not Beiguo) into which these bones were fitted, 5 mm from its outline on average:
    the pelvis stays tipped forwards at 43 degrees, the loin bends back until the chest is upright, the hind legs are nearly straight. The elbows hang low beside the ribs,
    the forearms go up and outwards, hands beside the ears. The head is held forwards and a little down (BV1fXm2BJEZm 40.7-41.2 s, seen from the side). The whole sole is on the ground; the tail slants down behind and its end lies on the ground."""
    b = Body((0, 0, hip), pelvis=43, bends=(32, 16, 2, -12, -34, -34), head=-14, neck=(.35, .35))
    for k, n in ((1, 'L'), (-1, 'R')):
        toe = np.array([toe_x, wide*k, 0])
        ankle = toe+turn(out*k, 'z')@turn(heel)@((HIND[2]-TIP['hind'])*[1, 0, 1])
        b.legs['hind'+n] = hind(b.pelvis, k, ankle, heel, pole=b.pelvis.R@turn(apart*k, 'x')@np.array([.3, 0, -1.]), yaw=out, toes=0.)
        b.legs['fore'+n] = fore(b.chest, k, paw=turn(-LEAN*k, 'x')@turn(88), blade=blade, aim=RAISED, twist=TWIST)
    lo, hi = -30., 30.                              # the shape of the tail in the photo, turned until it touches the ground
    for _ in range(30):
        a = (lo+hi)/2
        b.course = tuple((w, q+a) for w, q in ((0, 222), (9, 241), (22, 208), (40, 193)))
        b.way, b.tail_line, b.tail = tail(b.pelvis, b.course)
        lo, hi = (a, hi) if b.tail[..., 2].min() > 0 else (lo, a)
    return b


def idle(back=2., yaw=(-5, 5)):
    """Standing still: the body as in the size table, the forefeet `back` cm further under the shoulders and turned in a little, the hind feet turned out a little."""
    b = Body((HIND[0][0], 0, HIND[0][2]))
    for k, n in ((1, 'L'), (-1, 'R')):
        for kind, chain, x, a in (('fore', FORE, back, yaw[0]), ('hind', HIND, 0, yaw[1])):
            j, toe = (chain[3], chain[4]) if kind == 'fore' else (chain[2], chain[4])
            mid = (j+toe)/2*[1, 1, 0]                     # the foot turns on the spot
            q = (mid+turn(a, 'z')@(j-mid)-[x, 0, 0])*[1, k, 1]
            b.legs[kind+n] = fore(b.chest, k, q, yaw=a) if kind == 'fore' else hind(b.pelvis, k, q, yaw=a)
    return b


def standing():
    """The pose of the size table, rebuilt from the bones. No bone is turned here: without `rolls` that holds to the last digit."""
    b = Body((HIND[0][0], 0, HIND[0][2]))
    for k, n in ((1, 'L'), (-1, 'R')):
        b.legs['fore'+n] = fore(b.chest, k, FORE[3]*[1, k, 1], rolls=False)
        b.legs['hind'+n] = hind(b.pelvis, k, HIND[2]*[1, k, 1], rolls=False)
    return b


if __name__ == '__main__':                              # the standing pose must give back the drawing
    b = standing()
    for name, V in (('side', SIDE), ('front', FRONT)):
        for part in ('trunk', 'head', 'tail', 'foreL', 'hindL'):
            p, q = b.outline(part, V), A.outline(name, (part,)) if part in ('trunk', 'head', 'tail') else A.leg(getattr(A, part[:4].upper()), getattr(A, part[:4].upper()+'FOOT'), name, 1)
            print(f'{name:5} {part:6} area {p.area:6.1f} / {q.area:6.1f}   farthest {p.boundary.hausdorff_distance(q.boundary)*10:4.1f} mm')
    for k in ('foreL', 'hindL'):
        g = b.legs[k]
        print(k, {a: round(v) for a, v in g.angles.items()}, 'bones moved', np.abs(g.joints-(FORE if k == 'foreL' else HIND)).max().round(3))
