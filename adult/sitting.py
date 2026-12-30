"""Sitting and eating: the pose on the haunches, one forefoot on the ground, the other hand with food at the mouth.

Read off films of two adults. Beiguo eats slices of apple out of one hand (Bilibili BV1UgAhzoE3o, 12 to 29 s and 45 to 65 s); another one sits on the ground and eats a stalk of bamboo
in the same way, seen whole and obliquely from the front (BV1dCsmejENY, 42 to 60 s).
The rump and the whole soles are on the ground, the pelvis is tipped back, the back is round and widest at the haunches, which rest on the ground as one cushion (seen from behind and from the side in BV1uqgizcEdE, 1 to 9 s), one foreleg stands upright in front of the breastbone, the tail lies on the ground,
bent to the side of the forefoot that stands: its end shows there from the front (BV1dCsmejENY, 10 to 60 s).
"""
import numpy as np
from functools import lru_cache
from scipy.spatial.transform import Rotation
import shape                                           # noqa: F401  (finds the drawings)
import poses as P

unit = lambda a: np.asarray(a, float)/np.linalg.norm(a)
PELVIS = 64.                                            # degrees the pelvis is tipped up
CHEST = 25.                                             # degrees of the chest
HIPS = 6.4                                              # height of the hip joints


def basis(fingers, back):
    """Turn of a hand of which the fingers point along `fingers` and the back faces `back`."""
    x = unit(fingers); z = unit(np.asarray(back, float)-x*(np.asarray(back, float)@x))
    return np.stack([x, np.cross(z, x), z], 1)


def slerp(R, Q, u):
    """A turn between two."""
    return R@Rotation.from_rotvec(Rotation.from_matrix(R.T@Q).as_rotvec()*float(np.clip(u, 0, 1))).as_matrix()


def twist(R, axis):
    """How far R turns about `axis`, radians."""
    q = Rotation.from_matrix(R).as_quat()
    return 2*np.arctan2(q[:3]@axis, q[3])


def grip(g, much):
    """Closes a hand, the ends of the toes turn towards the palm, and lets the forearm take half of the turn of the hand about its length, as the two bones of a forearm do."""
    lower, hand = g.frames[2:4]
    axis = unit(g.joints[3]-g.joints[2])
    a = (twist(hand.R@lower.R.T, axis)+np.pi) % (2*np.pi)-np.pi
    g.twist = np.degrees(a)
    if not g.rolls:                                     # else poses.fore has done it
        g.share = .5
        lower.R = Rotation.from_rotvec(axis*a*.5).as_matrix()@lower.R
    tip = P.TIP['fore']
    g.toes = P.Frame(tip, hand(tip), hand.R@P.turn(-much))
    return g


def seated(head=0., look=0., tilt=0., lean=0., chest=0., hold=None, prop=-1, sway=0., down=0., rolls=None, yaws=None, limbs=True):
    """`head`, `look`, `tilt` turn the head up, to its left, and its left side up. `chest` tips the chest further up. `hold` is the hand that holds: place of the wrist, turn of the hand, how far it is
    closed and the pole of the elbow, all for the animal's left; `prop` is 1 if the left hand holds, -1 if the right one does. `down` is how far that hand stands on the ground.
    `rolls` and `yaws` turn every bone of the back sideways, as in poses.spine; without them `lean` tips chest and neck.
    `limbs`: upper arms and thighs turn about themselves (`rolls` in poses.fore)."""
    c = CHEST+chest
    b1 = np.array([.12, .28, .36, .24])*(c-PELVIS)
    neck = np.array([8., 14.])
    b = P.Body((0, 0, HIPS), pelvis=PELVIS, bends=(*b1, *neck), head=head, look=look, neck=(.2, .2), rolls=[0, 0, lean*.3, lean*.6, lean, lean, lean] if rolls is None else rolls, yaws=yaws,
               course=((0, 184), (6, 181), (40, 180)), sway=((0, 0), *((s, prop*(a+sway)) for s, a in BEND)))
    b.head.R = b.head.R@P.turn(tilt, 'x')
    b.seat = np.array(SEAT[0]), np.array(SEAT[1]), *SEAT[2:]
    b.thighs = np.array(THIGH[0]), np.array(THIGH[1]), THIGH[2]
    b.hands = [0., 0.]
    for k, n in ((1, 'L'), (-1, 'R')):
        toe = np.array([13.6, 7.4*k, 0])
        ankle = toe+P.turn(20*k, 'z')@((P.HIND[2]-P.TIP['hind'])*[1, 0, 1])
        b.legs['hind'+n] = P.hind(b.pelvis, k, ankle, 0., pole=np.array([.5, .5*k, 1.]), yaw=20, rolls=limbs)
        if k == prop and hold is not None:
            wrist, R, closed, pole = hold
            m = np.diag([1., k, 1.])
            g = P.fore(b.chest, k, np.asarray(wrist, float)*[1, k, 1], paw=m@R@m, blade=5-27*down, pole=np.asarray(pole, float)*[1, k, 1], rolls=limbs, twist=.5)
            b.legs['fore'+n] = grip(g, closed)
            b.hands[(1-k)//2] = 1.-down
            b.holds = g
        else:
            wrist = np.array([STAND, (1.6 if hold is not None else 3.6)*k, P.FORE[3][2]])
            b.legs['fore'+n] = P.fore(b.chest, k, wrist, yaw=-8, blade=-22, pole=np.array([-1., .25*k, 0]), rolls=limbs)
    return b


SEAT = (1.2, 0., 7.4), (7.9, 8.1, 7.0), 16.2, 5.8         # the cushion of the haunches: middle and half axes of the skin, how high it runs out above, how far it leans forwards there
BEND = (8, 14), (22, 48), (40, 80)                       # the tail lies in a bow on the side of the forefoot that stands: way along it, degrees it points aside
THIGH = (2.6, 5.4, 8.1), (5.9, 3.9, 7.2), 10.             # the egg of the left thigh: middle and half axes of the skin, degrees it is tipped up in front. Its front lies a finger before the shin, its top at the knee
STAND = 17.5                                            # how far in front of the hips the wrist of the standing foreleg is
# Hands, for the left one: place of the wrist, turn, how far closed, pole of the elbow.
REST = (25.6, 7.4, 15.2), basis((.10, -.78, .58), (.93, .42, .2)), 24., (.1, .30, -1.)
BITE = None, basis((-.10, -.88, .42), (.86, .22, .52)), 24., (.1, .45, -1.)
GRAB = (20.5, 7.4, 3.6), P.turn(6, 'z'), 8., (-1., .3, -.1)
TEETH = (13.0, -.55, -8.45)                             # where they meet the slice, in the measure of the head, on the side of the hand
LONG = 14.
soft = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))
CHEW = .35                                              # seconds from one closing of the jaws to the next, in both films
CLOSED = 1.02, 4.12, 7.27, 7.62, 7.97, 8.42                   # when the teeth meet: two bites, then small ones in a row, and what is left goes in whole
GONE, NEW = 8.42, 12.10                                 # the slice is eaten; the hand has the next one
CHEWS = (1.45, 3.35), (4.55, 6.75), (8.75, 11.05)
LICK = 11.2


def eating(t):
    """Eats a slice of apple out of its right hand, in 14 seconds, and takes the next one from the ground."""
    from motion import blink, flick, held, keys, sniff, wave
    from rig import Face
    import food
    t = t % LONG
    at = _at or _curves(keys)
    raised = at['raised'](t); down = at['down'](t)
    chew = max(float(soft((t-a)/.25)*soft((b-t)/.3)) for a, b in CHEWS)
    grind = .5-.5*np.cos(2*np.pi*t/CHEW)                # 0 closed, 1 open
    big = .75+.25*np.sin(2*np.pi*t/2.3)                 # some are wider than others
    nod = at['head'](t)+chew*.9*(grind-.5)+.35*wave(t, LONG/5)
    b = seated(head=nod, look=at['look'](t), tilt=at['tilt'](t)+chew*.8*np.sin(np.pi*t/CHEW), lean=at['lean'](t), chest=at['chest'](t)+.35*wave(t, LONG/5, .4), sway=5*wave(t, LONG/2))
    # The hand: from its rest in front of the chest to where the teeth can meet the slice, or to the ground.
    mouth = b.head(shape.back(np.array([TEETH])*[1, 1, 1])[0])*[1, -1, 1]
    turn_ = slerp(slerp(REST[1], BITE[1], raised), GRAB[1], down)
    spot = _met(t)
    up_to = mouth-BITE[1]@(spot-P.FORE[3])
    wrist = np.asarray(REST[0])*(1-raised)+up_to*raised
    arc = np.array([2.2, 1.2, 0])*np.sin(np.pi*down)
    wrist = wrist*(1-down)+np.asarray(GRAB[0])*down+arc
    mix = lambda i: (np.asarray(REST[i], float)*(1-raised)+np.asarray(BITE[i], float)*raised)*(1-down)+np.asarray(GRAB[i], float)*down
    b = seated(head=nod, look=at['look'](t), tilt=at['tilt'](t)+chew*.8*np.sin(np.pi*t/CHEW), lean=at['lean'](t), chest=at['chest'](t)+.35*wave(t, LONG/5, .4), sway=5*wave(t, LONG/2),
               hold=(wrist, turn_, mix(2)+at['fist'](t), mix(3)), down=down)
    eaten = sum(t >= c for c in CLOSED[:-1])
    size = 1.
    if GONE <= t < NEW:
        size = 1e-3
    elif t >= NEW:
        eaten = 0
    slice_ = food.points(eaten if size == 1. else 0, size)
    f = b.holds.frames[3]
    b.food = [f(slice_*[1, -1, 1])]+[p for p in _pile()]
    # The face.
    s = max(blink(t, .30, 2.25, 6.3, 9.3, 11.75, 13.3), at['lids'](t))
    mouth_ = max(at['mouth'](t), chew*(1.2+6.3*big*grind))
    gaze = np.clip(held(t, (.25, -6), (1.5, 14), (2.9, 0), (3.5, -6), (4.6, -16), (5.9, 4), (6.9, -6), (8.9, 10), (10.2, 0), (11.45, -12), (12.9, -6), (LONG-.1, -6)), -16, 16)
    left, right = flick(t, 2.6, 24)+flick(t, 5.3, 18), flick(t, 5.55, 26)+flick(t, 10.0, 22)
    keen = at['keen'](t)
    nose = max(sniff(t, .02, .75), .8*sniff(t, 12.7, 13.95), .5*max(float(soft((t-LICK)/.1)*soft((LICK+.6-t)/.15)), 0))
    ears = tuple((4+k+1.5*chew*grind, .25+.45*keen, 2*keen) for k in (left, right))
    return b, Face(mouth=mouth_, lick=at['lick'](t), shut=(s, s), gaze=(gaze, at['up'](t)), nose=nose, brow=.45+.55*keen, puff=.35*nose+.45*chew*(1-grind), fan=6*keen+4*chew*grind,
                   ears=ears, breath=.12*(1-np.cos(2*np.pi*t*5/LONG))/2), (0, 0, 0)


_at = {}


def _curves(keys):
    """Keys of the slower movements."""
    c = CLOSED
    up, off = .46, .42
    _at['raised'] = keys((0, 0), (c[0]-up, 0), (c[0]-.06, 1), (c[0]+.10, 1), (c[0]+off, .12), (c[0]+.9, 0), (c[1]-up, 0), (c[1]-.06, 1), (c[1]+.10, 1), (c[1]+off, .12), (c[1]+.9, 0),
                         (c[2]-up, 0), (c[2]-.06, 1), (c[5]+.12, 1), (c[5]+.75, 0), (LONG, 0))
    _at['down'] = keys((0, 0), (11.35, 0), (NEW-.05, 1), (NEW+.12, 1), (NEW+.95, 0), (LONG, 0))
    _at['head'] = keys((0, -15), (.35, -17), (c[0]-.1, -25), (c[0]+.06, -26), (c[0]+.34, -6), (2.2, -2), (3.3, -8), (c[1]-.1, -26), (c[1]+.06, -27), (c[1]+.34, -5), (5.6, 1), (6.7, -8), (c[2]-.1, -25),
                       (c[2]+.17, -22), (c[3], -25), (c[3]+.17, -22), (c[4], -25), (c[4]+.2, -21), (c[5], -23), (c[5]+.6, -3), (10., 3), (11.1, 1), (NEW-.1, -34), (NEW+.2, -33), (13.1, -15), (LONG, -15))
    _at['look'] = keys((0, -13), (c[0]-.1, -13), (c[0]+.06, -13), (c[0]+.7, 6), (2.7, 9), (3.5, -12), (c[1]-.1, -13), (c[1]+.06, -13), (c[1]+.7, -20), (5.8, -20), (6.5, -4), (c[2]-.1, -13), (c[5], -13),
                       (9.1, 5), (10.7, 2), (NEW-.1, -17), (NEW+.2, -17), (13.1, -13), (LONG, -13))
    _at['tilt'] = keys((0, 4), (c[0]-.1, 9), (c[0]+.06, 9), (c[0]+.45, -5), (2.6, -2), (c[1]-.1, 9), (c[1]+.06, 9), (c[1]+.45, -4), (5.7, 6), (c[2]-.1, 9), (c[5], 9), (9.2, -4), (10.6, -7), (NEW, 2), (LONG, 4))
    _at['lean'] = keys((0, 0), (c[0], 1), (2.5, -1), (c[1], 1), (5.7, -1.5), (c[3], 1), (10, -1), (NEW, 4), (13.2, 0), (LONG, 0))
    _at['chest'] = keys((0, 0), (c[0], -1.5), (2.4, 1), (c[1], -1.5), (5.6, 1), (c[3], -1.5), (10, 1), (NEW-.1, -5), (NEW+.2, -5), (13.1, 0), (LONG, 0))
    _at['fist'] = keys((0, 0), (c[5], 0), (c[5]+.6, 14), (11.4, 10), (NEW-.3, -10), (NEW, 4), (NEW+.4, 0), (LONG, 0))
    _at['mouth'] = keys((0, 0), *[k for a, wide, thick in zip(c, (17, 16, 11, 10, 10, 15), (6, 5, 3.5, 3.5, 3.5, 6)) for k in ((a-(.30 if a in (*c[:3], c[5]) else .20), 0 if a in c[:3] else 1.5), (a-.10, wide), (a, thick), (a+.09, 1.5))], (c[5]+.3, 0),
                        (LICK-.02, 0), (LICK+.16, 8), (LICK+.5, 8), (LICK+.74, 0), (LONG, 0))
    _at['lick'] = keys((0, 0), (LICK+.04, 0), (LICK+.28, 1), (LICK+.38, .97), (LICK+.60, 0), (LONG, 0))
    _at['lids'] = keys((0, 0), (c[0]-.1, 0), (c[0], .30), (c[0]+.35, 0), (c[1]-.1, 0), (c[1], .30), (c[1]+.35, 0), (c[5]-.1, 0), (c[5], .35), (c[5]+.4, .05), (10.25, .05), (10.45, .9), (10.75, .9), (11.05, 0), (LONG, 0))
    _at['keen'] = keys((0, .7), (.9, .8), (1.6, .1), (2.6, .5), (3.4, .1), (4.0, .7), (4.8, .1), (5.5, .8), (6.4, .2), (7.3, .7), (8.8, 0), (10.8, 0), (NEW, .9), (LONG, .7))
    _at['up'] = keys((0, -8), (c[0], -6), (1.6, 3), (3.3, 0), (c[1], -6), (4.8, 4), (6.6, 0), (c[2], -6), (c[5], -4), (9., 3), (11.2, 2), (NEW, -9), (LONG, -8))
    return _at


def _met(t):
    """Where the teeth meet the slice; between two bites it wanders on while the hand is down."""
    import food
    c = CLOSED
    p = [food.touched(k) for k in range(len(food.MET))]
    when, k = [c[0]+.6, c[0]+1.2], [p[0], p[1]]
    for i in range(1, len(c)-1):
        when += [c[i]+(.6 if i == 1 else .08), c[i]+(1.2 if i == 1 else .22)]; k += [p[i], p[i+1]]
    k = np.array(k)
    return np.array([np.interp(t, when, k[:, i]) for i in range(3)]) if t < 12 else p[0]


@lru_cache
def _pile():
    """Slices on the ground beside the animal, from which it takes the next one."""
    import food
    out = []
    # Two lie flat beside each other, the third leans on them.
    for x, y, a, tip, high in ((26.8, -17.4, 30, 0, .45), (32.6, -13.2, 205, 0, .45), (29.4, -13.8, 112, -13, 1.25)):
        p = food.points(0)-food.HOLD
        out.append(p@(P.turn(a, 'z')@P.turn(tip)).T+[x, y, high])
    return out


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True)
    for t in np.arange(0, LONG, .25):
        b, look, _ = eating(t)
        g = b.holds
        print(f'{t:5.2f}', 'wrist', g.joints[3], 'elbow', g.joints[2], g.angles, 'stretch', round(g.stretch, 2), 'twist', round(g.twist), 'mouth', round(look.mouth, 1))
