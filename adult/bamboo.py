"""Eating bamboo leaves off a twig: the twig, and the motion on the seat of sitting.py.

Read off Beiguo (Bilibili BV1v2Vg6ZERc, 24 to 43 s): one hand holds the twig beside the cheek, the palm turned forwards, so that it crosses in front of the mouth and its leaves hang down. The hand hardly
moves; the head comes to a leaf, takes it at its foot with the side of the mouth and tears it off with a turn. Then it chews with the head low and to one side, and the leaf, hanging out
of the mouth, goes in bit by bit, one closing of the jaws every 0.35 s.
"""
import numpy as np
from functools import lru_cache
from scipy.spatial.transform import Rotation
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
from sitting import CHEW, TEETH, basis, seated, slerp, soft, unit

LOW = .22                                               # middle of a stem that lies on the ground, cm
SIDES, ROWS = 8, 18                                     # points round the stem and along it
COLUMNS = -1, -.13, 0, .13, 1                           # places of the points across a leaf: the rib is narrow
ALONG, ACROSS = 16, len(COLUMNS)                                   # points of a leaf along and across
# The grip, as in those frames: the stem lies in the hollow of the closed hand, against the balls of the four fingers and in front of the furry heel of the hand; the claws hang down before it, and the first
# digit lies behind it. Place and slant were searched for in sections through the closed skin: nowhere does the stem enter it, and to the claws it keeps .4 cm.
HOLD = np.array([37.56, 4.3, .10])                      # where the stem crosses the palm, in the places of the standing left forefoot
BUTT, TOP, THICK = -4.2, 15.6, .17                      # the stem runs from behind the hand past the mouth: ends, counted from the hand, and radius
WAY = unit([-.06, -1., -.24])                           # towards the thumb
FINGERS = np.array([[30., 0], [35., 0], [35., 0], [35., 0], [5., 0], [0, 0]])       # what each digit bends beyond the front of the hand, digits.py
# Leaves: place on the stem, length, width, the side they start to, how far they droop.
LEAVES = ((6.6, 8.2, .95, 1, .72), (8.8, 11.8, 1.25, -1, .86), (11.0, 10.4, 1.35, 1, .66), (13.4, 12.2, 1.15, -1, .80), (15.2, 9.0, 1.05, 1, .42))
RISE = .05, .45, -.25, .40, .10                         # how steeply each leaf starts upwards
NODES = 1.2, *(x[0]-.10 for x in LEAVES[:-1])            # the joints of the stem: a ring at the foot of every leaf
PLACES = np.sort(np.r_[[BUTT, -1.6, .4, 3.2, 5.0, 7.7, 9.9, 12.2, 14.4, TOP], [a+d for a in NODES[1:] for d in (-.09, .09)]])
GREEN, RIB, STEM = (.062, .135, .022), (.17, .25, .065), (.20, .23, .060)      # linear
TWIGS = 4                                               # one in the hand and three on the ground, where it puts the empty one down between the full ones

# The hand, for the left one: place of the point that holds the twig, turn, how far closed, pole of the elbow.
ACROSS_HAND = Rotation.align_vectors([[.10, -1., 0]], [WAY])[0].as_matrix()        # the hand is turned so that the stem leaves it at right angles to the fingers, whichever way it lies in the palm
REST = (29.6, 11.2, 21.2), basis((.16, -.10, 1.), (-1., -.10, .12))@ACROSS_HAND, 145., (-.2, .55, -1.)
BITE = basis((.10, -.16, 1.), (-1., -.06, .10))@ACROSS_HAND
GRAB = (19.4, 10.2, 3.6), P.turn(38, 'z'), 10., (-1., .4, -.1)
CURL = 2.2                                              # the hand on the ground rises by so much while it closes, because claws and fingers turn under it
LONG = 16.
BITES = (1.35, (1,)), (5.05, (2,)), (8.75, (3, 4))        # when the teeth meet, and the leaves they take
ACROSS_MOUTH = .12, 1., .10                             # the way of the stem behind the teeth, seen from the head
TEAR = .26                                              # seconds until the leaf comes off
PART = .04                                              # the teeth let go of the stem so much later, or it springs back through the cheek
CHEWS = (1.95, 4.35), (5.65, 8.05), (9.35, 12.75)
NEW = 14.35                                             # the hand has the next twig


def _joint(s):
    """1 at the joints of the stem, 0 between them."""
    return (np.abs(np.asarray(s)[:, None]-np.array(NODES[1:])).min(1) < .12)*1.


def _leaf(start, first, down, long, wide, droop, face, gone=0., twist=0.):
    """Points of a leaf that starts at `start` in the direction `first` and bends towards `down`. `face` is where its upper side looks. Of `gone`, the share that is eaten, nothing is left but a fold at the start."""
    v = np.linspace(0, 1, ALONG)
    u = np.maximum(v, gone)
    a = (u-gone)*long                                   # way from the start
    g = np.clip(droop*(1-np.exp(-(a/long*4.2)**1.3))+.10*a/long, 0, .97)[:, None]       # it bends near its foot and hangs nearly straight from there
    way = first*(1-g)+down*g
    way /= np.linalg.norm(way, axis=1)[:, None]
    step = np.diff(a, prepend=0)[:, None]
    mid = start+np.cumsum((way+np.vstack([way[:1], way[:-1]]))/2*step, 0)
    n = np.asarray(face, float)-way*(way@face)[:, None]
    n /= np.linalg.norm(n, axis=1)[:, None]+1e-9
    side = np.cross(way, n)
    t = (twist*a/long)[:, None]
    side, n = side*np.cos(t)+n*np.sin(t), n*np.cos(t)-side*np.sin(t)
    w = wide/2*np.minimum(1.9*u**.55*(1-u)**.8, 1)+.05*(1-u)
    c = np.array(COLUMNS)
    return (mid[:, None]+side[:, None]*(c[None, :, None]*w[:, None, None])+n[:, None]*(.22*np.abs(c)[None, :, None]*w[:, None, None])).reshape(-1, 3)


def twig(to, pull=None, taken=(), mouth=None, down=(0, 0, -1.), flat=None, bend=None):
    """Points of a twig. `to` puts places of the standing left forefoot into the world. `pull` = (place on the stem, shift, place from which on the shift grows no more) bends it. `taken` holds for each leaf that has left it (share eaten, how far it is already the mouth's);
    `mouth` = (place, direction out of it, its upper side). `bend` = (place on the stem, slope): beyond that place it turns by the slope, because the teeth hold it there. `flat`: it lies on the ground, and that number makes it differ from the others there."""
    taken = dict(taken)
    s = PLACES
    def stem(s):
        s = np.atleast_1d(np.asarray(s, float))
        p = to(HOLD+s[:, None]*WAY)
        if flat is None:
            p = p-np.array([0, 0, 1.])*(.0055*np.maximum(s, 0)**2)[:, None]
        if pull is not None:
            p = p+np.asarray(pull[1])*(np.clip(s, 0, pull[2])/pull[0])[:, None]**1.5
        if bend is not None:
            x = np.maximum(s-bend[0], 0)
            p = p+np.asarray(bend[1])*(x*x/(x+.8))[:, None]
        if flat is None:                                # it bends where it comes to lie on the ground
            soft_ = .02+.5*np.clip((s-3)/3, 0, 1)
            p = np.c_[p[:, :2], LOW+soft_*np.logaddexp(0, (p[:, 2]-LOW)/soft_)]
        return p
    mid = stem(s)
    d = np.gradient(mid, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]
    e = np.cross(d, [.3, .1, 1.]); e /= np.linalg.norm(e, axis=1)[:, None]
    f = np.cross(d, e)
    a = np.linspace(0, 2*np.pi, SIDES, endpoint=False)
    r = THICK*np.interp(s, [BUTT, TOP-1, TOP], [1.15, .62, .3])*(1+.40*_joint(s))
    out = [(mid[:, None]+(e[:, None]*np.cos(a)[None, :, None]+f[:, None]*np.sin(a)[None, :, None])*r[:, None, None]).reshape(-1, 3)]
    ahead = to(HOLD+WAY)[0]-to(HOLD)[0] if to(HOLD).ndim > 1 else to(HOLD+WAY)-to(HOLD)
    chance = np.random.default_rng(int(flat or 0)).random((len(LEAVES), 3))
    front = np.array([0, 0, 1.]) if flat is not None else np.array([1., 0, .25])
    beside = unit(np.cross(front, ahead))               # up or down in the plane that is seen from the front
    down = np.asarray(down, float)
    for k, (at, long, wide, side, droop) in enumerate(LEAVES):
        base = stem(at)[0]
        if flat is not None:
            r1, r2, r3 = chance[k]
            long, first_ = long*(.8+.35*r1), ahead*(.55+.6*r2)+beside*side*(.35+.6*r3)+np.array([0, 0, .22*r1])
        first = unit(first_ if flat is not None else ahead*.75+front*(.30*side+.12)+np.array([0, 0, RISE[k]]))
        face = front+(0 if flat is not None else .25*side)*ahead
        if k in taken:
            gone, much = taken[k]
            m, way, over = mouth
            m = m+way*0+np.cross(way, over)*.35*side*(len(taken) > 1 and k in BITES[-1][1])
            first = unit(first*(1-much)+unit(way+.35*side*(k > 2)*np.cross(way, over))*much)
            out.append(_leaf(base*(1-much)+m*much, first, unit(down), long, wide, droop*(1-much)+.86*much, unit(unit(face)*(1-much)+over*much), gone, .9*much*side))
        else:
            out.append(_leaf(base, first, unit(down), long, wide, (.10+.16*chance[k][0] if flat is not None else droop), unit(face), 0., .35*side*(1 if flat is None else 2.5*chance[k][1])))
    p = np.concatenate(out)
    p[:, 2] = np.maximum(p[:, 2], .06)
    return p


def faces():
    out = []
    i, j = np.meshgrid(np.arange(ROWS-1), np.arange(SIDES), indexing='ij')
    k = lambda i, j: i*SIDES+j % SIDES
    out.append(np.stack([k(i, j), k(i, j+1), k(i+1, j+1), k(i+1, j)], -1).reshape(-1, 4))
    i, j = np.meshgrid(np.arange(ALONG-1), np.arange(ACROSS-1), indexing='ij')
    for n in range(len(LEAVES)):
        a = ROWS*SIDES+n*ALONG*ACROSS
        k = lambda i, j: a+i*ACROSS+j
        out.append(np.stack([k(i, j), k(i, j+1), k(i+1, j+1), k(i+1, j)], -1).reshape(-1, 4))
    return np.concatenate(out)


def tints():
    """Colour and roughness of every point."""
    g = np.random.default_rng(8)
    stem = np.repeat(np.array(STEM)*(1-_joint(PLACES)[:, None])+np.array([.17, .11, .045])*_joint(PLACES)[:, None], SIDES, 0)*np.repeat(1+g.normal(0, .08, (ROWS, 1)), SIDES, 0)
    out = [stem]
    v = np.linspace(0, 1, ALONG)[:, None, None]
    rib = np.array([0, 0, 1, 0, 0])[None, :, None]; edge = np.array([1.12, .9, 1, .82, 1.0])[None, :, None]
    for n in range(len(LEAVES)):
        c = np.array(GREEN)*(1-rib)+np.array(RIB)*rib
        c = c*edge*(1+.35*(1-v)**2)*g.uniform(.8, 1.25)*(1+g.normal(0, .07, (ALONG, ACROSS, 1)))
        dry = np.clip((v-.88)/.12, 0, 1)*.75
        out.append((c*(1-dry)+np.array([.30, .26, .09])*dry).reshape(-1, 3))
    t = np.concatenate(out)
    return t, np.r_[np.full(ROWS*SIDES, .45), np.full(len(t)-ROWS*SIDES, .42)]


@lru_cache
def count():
    return len(tints()[0])


@lru_cache
def ground():
    """Twigs that lie beside the animal."""
    out = []
    # The first is a finished one and lies where the hand lets go of the twig; the others are full.
    for n, (x, y, a, high, taken) in enumerate(((22.0, -12.4, 130, .22, {j: (1., 0.) for _, n in BITES for j in n}), (25.2, -14.2, 108, .30, {}), (21.2, -8.6, 158, .45, {}))):
        R = P.turn(a, 'z')@ACROSS_HAND                      # level
        out.append(twig(lambda p: (np.atleast_2d(p)-HOLD)@R.T+[x, y, high], flat=n+3, taken=taken, mouth=(np.zeros(3), np.array([1., 0, 0]), np.array([0, 0, 1.]))))
    return out


_at = {}


def _curves(keys):
    """Keys of the slower movements."""
    (a, _), (b, _), (c, _) = BITES
    T = TEAR
    near = lambda c: ((c-.75, 0), (c-.10, 1), (c+T, 1), (c+T+.55, 0))
    _at['near'] = keys((0, 0), *near(a), *near(b), *near(c), (LONG, 0))
    _at['down'] = keys((0, 0), (13.2, 0), (NEW-.12, 1), (NEW+.16, 1), (NEW+1.05, 0), (LONG, 0))
    # The head goes to the leaf, holds on, turns away with it, and stays low while it chews.
    _at['look'] = keys((0, -3), (.55, -8), (a-.10, -17), (a+.08, -17), (a+T+.10, 9), (2.6, 13), (4.0, 10), (b-.10, -20), (b+.08, -20), (b+T+.10, 4), (6.3, 7), (7.7, 13), (c-.10, -23), (c+.08, -23), (c+T+.10, 6),
                       (10.4, 11), (12.4, 5), (13.2, -6), (NEW-.1, -20), (NEW+.2, -20), (15.4, -5), (LONG, -3))
    _at['head'] = keys((0, -6), (.55, -9), (a-.10, -13), (a+.08, -14), (a+T+.08, -3), (2.5, -12), (4.0, -9), (b-.10, -13), (b+.08, -14), (b+T+.08, -2), (6.4, -10), (7.7, -7), (c-.10, -13), (c+.08, -14), (c+T+.08, 0),
                       (10.2, -9), (11.6, -4), (12.8, -2), (NEW-.1, -33), (NEW+.2, -32), (15.4, -8), (LONG, -6))
    _at['tilt'] = keys((0, 1), (a-.10, 11), (a+.08, 12), (a+T+.12, -9), (2.7, -11), (4.1, -4), (b-.10, 12), (b+.08, 13), (b+T+.12, -8), (6.5, -3), (7.7, -10), (c-.10, 11), (c+.08, 12), (c+T+.12, -10), (10.6, -12), (12.6, -3), (NEW, 2), (LONG, 1))
    _at['fist'] = keys((0, REST[2]), (NEW-.34, REST[2]), (NEW-.10, GRAB[2]), (NEW-.02, GRAB[2]), (NEW+.20, REST[2]), (LONG, REST[2]))        # it lets go on the ground and has closed before it lifts
    _at['lean'] = keys((0, 0), (a, 2), (a+T+.2, -1.5), (4, -1), (b, 2.2), (b+T+.2, -1.5), (7.7, -1), (c, 2.5), (c+T+.2, -1.5), (12.6, 0), (NEW, 4), (LONG, 0))
    _at['chest'] = keys((0, 0), (a, -2), (a+T+.2, 1), (4, 0), (b, -2), (b+T+.2, 1), (7.7, 0), (c, -2), (c+T+.2, 1), (12.6, 0), (NEW-.1, -5), (NEW+.2, -5), (15.5, 0), (LONG, 0))
    _at['mouth'] = keys((0, 0), *[k for c_ in (a, b, c) for k in ((c_-.34, 0), (c_-.10, 14 if c_ != c else 17), (c_+.02, 2.2), (c_+T, 2.2), (c_+T+.3, 1.5))], (12.9, 0), (LONG, 0))
    _at['keen'] = keys((0, .6), (a-.2, .8), (2.2, .1), (3.2, .4), (4.4, .3), (b-.2, .8), (6., .1), (7.2, .5), (c-.2, .9), (9.6, 0), (11.8, 0), (13.4, .5), (NEW, .9), (LONG, .6))
    _at['lids'] = keys((0, 0), (a-.05, 0), (a+.10, .55), (a+T+.05, .5), (a+T+.4, 0), (b-.05, 0), (b+.10, .55), (b+T+.05, .5), (b+T+.4, 0), (c-.05, 0), (c+.10, .6), (c+T+.05, .5), (c+T+.4, .1), (10.3, .1), (10.6, .8), (11.7, .8), (12.1, .05), (12.6, 0), (LONG, 0))
    _at['up'] = keys((0, -3), (a, -5), (2.2, 0), (4.2, 2), (b, -5), (6., 2), (c, -5), (9.6, 2), (12.8, 0), (NEW, -9), (LONG, -3))
    return _at


def _spot(t):
    """The place on the stem to which the mouth comes next, or was last."""
    where = [np.mean([LEAVES[k][0] for k in n]) for _, n in BITES]
    when = [x for (c, _), w in zip(BITES, where) for x in ((c+TEAR+.6, w),)]
    p = [(0, where[0])]
    for i, (c, w) in enumerate(when[:-1]):
        p += [(c, w), (c+1.2, where[i+1])]
    p += [(when[-1][0], where[-1]), (when[-1][0]+1.5, where[0])]
    return np.interp(t, *zip(*p))


def browsing(t):
    """Eats the leaves of a twig in its right hand, in 16 seconds, and takes the next twig from the ground."""
    from motion import blink, flick, held, keys, sniff, wave
    from rig import Face
    t = t % LONG
    at = _at or _curves(keys)
    chew = max(float(soft((t-a)/.25)*soft((b-t)/.35)) for a, b in CHEWS)
    grind = .5-.5*np.cos(2*np.pi*t/CHEW)                # 0 closed, 1 open

    closed = lambda t: float(np.clip((at['fist'](t)-GRAB[2])/(REST[2]-GRAB[2]), 0, 1))

    def body(t, hold=None, down=0.):
        s = .4*wave(t, LONG/5)
        b = seated(head=at['head'](t)+chew*.9*(grind-.5)+s, look=at['look'](t), tilt=at['tilt'](t)+chew*1.*np.sin(np.pi*t/CHEW), lean=at['lean'](t),
                   chest=at['chest'](t)+.35*wave(t, LONG/5, .4), sway=5*wave(t, LONG/2), hold=hold, down=down, limbs=False)          # the owner has approved this motion as it is
        if hold is not None:
            b.holds.digits = FINGERS*closed(t)
        return b

    def hand(t, b):
        """Place of the wrist and turn of the hand: it lets the twig cross the mouth when the head comes."""
        near, down = at['near'](t), at['down'](t)
        m = _mouth(b)*[1, -1, 1]
        R = slerp(slerp(REST[1], BITE, near), GRAB[1], down)
        held_ = np.asarray(REST[0])+[.25*wave(t, LONG/5), 0, .3*wave(t, LONG/4)]
        s = _spot(t)
        there = m+[0, 0, .0055*s**2]-R@(s*WAY)
        p = held_*(1-near)+there*near
        wrist = p-R@(HOLD-P.FORE[3])
        return wrist*(1-down)+(np.asarray(GRAB[0])+[0, 0, CURL*closed(t)**.6])*down+np.array([2.5, 1.5, 0])*np.sin(np.pi*down), R, near, down

    b0 = body(t)
    now, last = None, None
    for c, n in BITES:
        if c <= t:
            now, last = n, c
    held_on = last is not None and t < last+TEAR+PART
    # While the teeth hold the leaf the hand stays where it was, and the stem gives way to the head.
    wrist, R, near, down = hand(t, b0)
    pull = None
    mix = lambda i: np.asarray(REST[i], float)*(1-down)+np.asarray(GRAB[i], float)*down
    if last is not None and t < last+TEAR+.9:
        w0, R0, *_ = hand(last, body(last))
        u = float(soft((t-last)/(TEAR+.35)))
        back_ = float(soft((t-last-TEAR)/.6))
        wrist = (w0+np.array([.8, 1.0, -.5])*u)*(1-back_)+wrist*back_
        R = slerp(R0, R, back_)
    b = body(t, (wrist, R, at['fist'](t), mix(3)), down)
    f = b.holds.frames[3]
    to = lambda p: f(np.atleast_2d(p)*[1, -1, 1])
    m = _mouth(b)
    if last is not None:
        s = np.mean([LEAVES[k][0] for k in now])
        node = lambda to: (to(HOLD+s*WAY)[0]-[0, 0, .0055*s**2])
        if held_on:
            pull = s, m-node(to), s                     # beyond the teeth the stem goes with the head; bent further, its leaves come out through the cheek
        elif t < last+TEAR+1.2:
            x = t-last-TEAR                             # it springs back and trembles
            pull = s, _torn(last, s, body, hand, f, node)*np.exp(-x/.16)*np.cos(2*np.pi*x/.30), np.inf
    # Leaves that have left the twig: they hang out of the mouth and go in with every closing of the jaws.
    taken = {}
    if t < NEW:
        for (c, n), (a, z) in zip(BITES, CHEWS):
            if t >= c:
                k = (t-a)/CHEW
                k = np.floor(k)+float(soft((k-np.floor(k)-.45)/.5))
                full = np.floor((z-a)/CHEW)-1.
                for i, j in enumerate(n):
                    gone = .04+.96*np.clip(k/full-.10*i, 0, 1)
                    taken[j] = min(gone, 1.), max(float(soft((t-c)/(TEAR+.10))), near if t < c+TEAR+.10 else 0)
            elif near > 0 and c-t < .8:
                taken.update({j: (.04*near, near) for j in n})        # it already hangs out over the lip when the teeth close
    fresh = float(soft((t-NEW+.10)/.20))                # the empty twig gives way to a full one while the hand lies on both
    if NEW-.10 <= t < NEW+.10:
        taken = {j: (1-fresh, 0.) for j in range(1, len(LEAVES))}
    elif t >= NEW:
        taken = {}
    turn = b.head.R
    roll = chew*np.sin(np.pi*t/CHEW)                     # the tongue pushes it from side to side with every second bite
    out_ = turn@unit([.46, -.42+.20*roll, -.34-.16*chew*grind])   # out of the side of the mouth, towards the hand, and down
    over = turn@unit([.35, .1, 1.])
    lag = wrist-hand(max(t-.10, 0), body(max(t-.10, 0)))[0] if down > 0 or near > 0 else np.zeros(3)
    falls = np.array([0, 0, -1.])-np.array([1, -1, 1])*np.clip(lag, -1.5, 1.5)*.16*[1, 1, 0]+[.05*wave(t, LONG/6), .05*wave(t, LONG/7, .3), 0]
    # The teeth hold the stem like a bit: beyond them it leaves by the other corner of the mouth instead of running through the lower jaw.
    s = _spot(t)
    runs = (to(HOLD+(s+1)*WAY)-to(HOLD+s*WAY))[0]-[0, 0, .011*s]
    bend = s, (turn@unit(ACROSS_MOUTH)-runs)*near
    b.twigs = [twig(to, pull, taken, (m, out_, over), falls, bend=bend)]+ground()
    # The face.
    s = max(blink(t, .35, 3.1, 4.55, 7.0, 13.0, 15.3), at['lids'](t))
    mouth = max(at['mouth'](t), chew*(1.6+5.2*(.75+.25*np.sin(2*np.pi*t/2.3))*grind))
    gaze = np.clip(held(t, (.2, -8), (1.9, 8), (2.9, 2), (4.0, -10), (5.7, 10), (6.8, 0), (7.7, -10), (9.4, 8), (12.3, 2), (13.1, -12), (15.2, -6), (LONG-.1, -8)), -16, 16)
    left, right = flick(t, 3.0, 22)+flick(t, 11.2, 18), flick(t, 6.6, 26)+flick(t, 12.3, 20)
    keen = at['keen'](t)
    nose = max(sniff(t, .02, .95), .8*sniff(t, 4.2, 4.9), .7*sniff(t, 14.6, 15.7))
    ears = tuple((4+k+1.5*chew*grind, .25+.45*keen, 2*keen) for k in (left, right))
    return b, Face(mouth=mouth, shut=(s, s), gaze=(gaze, at['up'](t)), nose=nose, brow=.45+.55*keen, puff=.35*nose+.45*chew*(1-grind), fan=6*keen+4*chew*grind,
                   ears=ears, breath=.12*(1-np.cos(2*np.pi*t*5/LONG))/2), (0, 0, 0)


def _mouth(b):
    """Where the leaf enters the mouth: between the teeth, on the side of the hand."""
    return b.head(shape.back(np.array([TEETH])+[-1.5, -1.55, .10])[0])


def _torn(last, s, body, hand, f, node):
    """How far the stem was bent when the leaf came off."""
    if last not in _bent:
        t = last+TEAR
        w0, R0, *_ = hand(last, body(last))
        w = w0+np.array([.8, 1.0, -.5])*float(soft(TEAR/(TEAR+.35)))
        b = body(t, (w, R0, REST[2], REST[3]), 0.)
        g = b.holds.frames[3]
        _bent[last] = _mouth(b)-node(lambda p: g(np.atleast_2d(p)*[1, -1, 1]))
    return _bent[last]


_bent = {}


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True)
    for t in np.arange(0, LONG, .25):
        b, look, _ = browsing(t)
        g = b.holds
        print(f'{t:5.2f}', 'wrist', g.joints[3], 'elbow', g.joints[2], g.angles, 'stretch', round(g.stretch, 2), 'twist', round(g.twist), 'mouth', round(look.mouth, 1))
