"""Falls asleep on its own tail: nods off while it sits, yawns, lays a hand on the tail that is drawn round it, curls up with the chin on the end of the tail, sleeps, and sits up again.

Read off films of adults. The way down: BV1cfeHekEwL (Bilibili), 1 to 8 s from the side, 21 to 26 s from the front: the hand goes onto the tail in half a second, head and chest follow in two and a half.
How it lies: BV1EJ4m1V75K, 1 to 20 s and 78 to 166 s, and BV1LSUsY4EsC: it lies on the hip of the outer side, so that the belly faces the tail and the thigh of the inner side stands up as a black dome;
the tail leaves from under the rump, turns by almost a half circle and lies along the body and on under the whole face; the head rests on the tail, not on the hands, with the face outwards and the ear next to the body higher than the other; an arm hangs over the tail behind the head.
For that the trunk has to close the ring: the chest is turned back by about a right angle against the hips.
"""
import numpy as np
from functools import lru_cache
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
import sitting as S

soft = S.soft
LONG = 24.
# Sitting, 0, and curled up to its left, 1. `feet`, for the inner and the outer hind leg: tip of the sole and degrees by which the foot points outwards; the feet stay where they are. `knees`: which way they point.
# `eggs`: height of the middle, half axes, degrees tipped up in front and turned up on the outer side of the flesh of each thigh.
UP = dict(hips=(0, 0, S.HIPS), pelvis=S.PELVIS, bends=(-4.7, -10.9, -14., -9.4, 8, 14), yaws=(0,)*7, rolls=(0,)*7, turned=0., lying=0.,
          course=((0, 184), (6, 181), (14, 180), (40, 180)), sway=((0, 0), (4, -8), (8, -18), (13, -30), (24, -43), (40, -54)),
          seat=(1.2, 0., 7.4, 8.3, 8.8, 7.0, 16.5, 5.8), eggs=((S.THIGH[0][2], *S.THIGH[1], S.THIGH[2], 0.),)*2, knees=((.5, .5, 1.), (.5, -.5, 1.)))
DOWN = dict(hips=(0, 0, 7.2), pelvis=40., bends=(-14, -17, -16, -9, 4, 16), yaws=(-14, -6, 8, 32, 62, 88, 104), rolls=(40, 38, 32, 24, 16, 8, 4), turned=-14., lying=1.,
            course=((0, 210), (6, 190), (14, 181), (40, 180)), sway=((0, -34), (4, -76), (8, -124), (13, -160), (24, -178), (40, -190)),
            seat=(.5, 0, 6.6, 7.6, 8.6, 6.2, 12., 3.), eggs=((9.6, 7.4, 4.2, 6.4, 8., 30.), (6.0, 7.4, 4.2, 6.4, 8., -20.)), knees=((.5, .55, 1.), (.4, .24, .97)))
RING = ((0, -8), (4, -40), (8, -84), (13, -128), (24, -170), (40, -190))        # the tail laid round to the front while the rump still sits upright: its root bends less sharply
FEET = ((13.6, 7.4, 20.), (13.6, -7.4, 20.))
# The hands: place of the wrist, turn, degrees of the shoulder blade and pole of the elbow. The inner one goes from the ground onto the tail, the outer one takes a step inwards under the chin.
STAND = {k: (np.array([S.STAND, 3.6*k, P.FORE[3][2]]), P.turn(-8*k, 'z'), -22., np.array([-1., .25*k, 0])) for k in (1, -1)}
ONTO = np.array([5.5, 13.1, 11.75]), P.turn(95, 'z')@P.turn(-40), 0., np.array([-.8, .2, .15])
ALONG = np.array([20., 13.2, 9.2]), P.turn(48, 'z')@P.turn(-14), 0., ONTO[3]      # how far it slides forward on the tail while the chest goes down or comes up over it: lying behind, it would draw the arm through thigh and belly, or force the elbow under the chest and the hand to hang from a bent wrist
FALL = .3, 1.3
ELBOW = -45.                                             # degrees by which the elbow hangs below the line from shoulder to wrist while the chest goes down or comes up over the hands: beside the ribs, not under them, and in front of the shin of the folded leg
DROPPED = np.array([.2, .4, -1.])                         # the pole of that elbow once the chest is down: it lies on the ground between belly and tail, in front of the shin; further back it would run into shin and flank
UNDER = np.array([16.5, 6., P.FORE[3][2]]), P.turn(50, 'z'), 0., np.array([-1., -.6, .3])
PROP = np.array([24., -2., P.FORE[3][2]]), P.turn(4, 'z'), 0., STAND[-1][3]      # as it sits up, the outer hand first steps forward and carries the chest, while the inner one still lies on the tail
REACH = 32.                                             # degrees by which the lower end of the inner shoulder blade then swings forward: the arm lies over the tail in front of the head, and with the blade left behind the shoulder would bend backwards
CHIN = np.array([-1.5, .6, 2.2])                         # how far the head is drawn onto the tail, away from where the bones of the neck end


def between(a, b, u):
    return np.asarray(a, float)*(1-u)+np.asarray(b, float)*u


def step(a, b, u, way):
    """A hand on its way from one place to another, half way `way` off the straight line."""
    q = between(a[0], b[0], u)+np.array(way)*np.sin(np.pi*np.clip(u, 0, 1))
    return q, S.slerp(a[1], b[1], u), float(between(a[2], b[2], u)), between(a[3], b[3], u)


def swung(shoulder, wrist, pole, angle, u):
    """The pole of an elbow turned about the line from shoulder to wrist: `u` of the way to `angle`, counted from straight back, minus is down."""
    d = (wrist-shoulder)/np.linalg.norm(wrist-shoulder)
    back = np.array([-1., 0, 0])-d*-d[0]; back /= np.linalg.norm(back)
    side = np.cross(d, back)
    a = np.arctan2(pole@side, pole@back); a += (np.radians(angle)-a)*u
    return np.cos(a)*back+np.sin(a)*side


def curled(rump=1., chest=1., tail=1., hand=1., under=1., head=-4., look=45., tilt=25., chin=1., rise=0., swing=0., above=0., along=0., low=0., wide=0., prop=0., tuck=None, reach=0.):
    """Between sitting, all 0, and curled up, all 1: `rump` tips onto the outer hip, `chest` goes down and round, `tail` closes the ring, `hand` lies on the tail, `under` is the step of the other hand.
    `head`, `look` and `tilt` are the turn of the head in the world, `chin` how far it is drawn onto the tail, `rise` tips the chest up by some degrees, `swing` moves the end of the tail, `above` holds the hand higher by so many cm, `along` is how far it has slid forward on the tail, `low` and `wide` how far the elbow of the inner and of the outer arm is held as in ELBOW, `prop` how far the outer hand stands forward."""
    tuck = rump if tuck is None else tuck
    back = lambda k, n: [float(between(UP[k][i], DOWN[k][i], rump if i < n else chest)) for i in range(len(UP[k]))]
    bends, yaws, rolls = back('bends', 1), back('yaws', 2), back('rolls', 2)
    bends[2] += rise/2; bends[3] += rise/2; bends[4] -= rise
    sway = [(s, float(between(between(a, c, tail), b, rump*tail))-swing*max(s-10, 0)/30) for (s, a), (_, c), (_, b) in zip(UP['sway'], RING, DOWN['sway'])]
    course = [(s, float(between(a, b, rump))) for (s, a), (_, b) in zip(UP['course'], DOWN['course'])]
    make = lambda at: P.Body(between(UP['hips'], DOWN['hips'], rump), pelvis=float(between(UP['pelvis'], DOWN['pelvis'], rump)), bends=bends, yaws=yaws, rolls=rolls, head=head, head_at=at, look=look,
                             neck=(.2, .2), course=course, sway=sway)
    b = make(None)
    if chin:
        b = make(b.head.new+CHIN*chin)
    b.head.R = b.head.R@P.turn(tilt, 'x')
    b.hands = [0., 0.]
    b.turned, b.lying = float(between(UP['turned'], DOWN['turned'], rump)), float(between(0, 1, chest))
    s = between(UP['seat'], DOWN['seat'], rump)
    b.seat = s[:3], s[3:6], s[6], s[7]
    b.thighs = []
    Z = P.turn(b.turned, 'z')
    for j, (k, n) in enumerate(((1, 'L'), (-1, 'R'))):
        x, y, out = FEET[j]
        ankle = np.array([x, y, 0])+P.turn(out*k, 'z')@((P.HIND[2]-P.TIP['hind'])*[1, 0, 1])
        g = b.legs['hind'+n] = P.hind(b.pelvis, k, ankle, 0., pole=between(UP['knees'][j], DOWN['knees'][j], rump if k > 0 else tuck), yaw=out)
        # The flesh of the thigh lies along its bone, seen from above.
        h, q = ((g.joints[i]-b.pelvis.new*[1, 1, 0])@Z*[1, k, 1] for i in (0, 1))
        c = h+float(between(.46, .57, rump))*(q-h)
        high, *half, tip, over = between(UP['eggs'][j], DOWN['eggs'][j], rump)
        b.thighs.append((np.array([c[0], c[1], high]), np.array(half), tip, np.degrees(np.arctan2(q[1]-h[1], q[0]-h[0]))-39, over))
        wrist, R, blade, pole = step(STAND[k], step(ONTO, ALONG, along, (0, 0, 0)), hand, between((3.6, 2.6, 3.2), (1., 2.5, 1.5), along)) if k > 0 else step(step(STAND[k], PROP, prop, (0, 0, 1.5)), UNDER, under, (0, 0, 2.4))
        if k > 0:
            pole = between(pole, DROPPED, hand*soft((chest-FALL[0])/(FALL[1]-FALL[0])))
        wrist = wrist+np.array([0, 0, above*(k > 0)])
        blade += REACH*reach*(k > 0)
        much = .5 if k > 0 else P.TWIST                 # the hand on the tail is turned far
        g = P.fore(b.chest, k, wrist, paw=R, blade=blade, pole=pole, twist=much)
        held = low if k > 0 else wide
        if held:
            g = P.fore(b.chest, k, wrist, paw=R, blade=blade, pole=swung(g.joints[1], wrist, pole, ELBOW, held), twist=much)
        b.legs['fore'+n] = g
    return b


_at = {}


def _curves(keys):
    """Keys of the slower movements. It nods off, starts up, yawns; looks at its tail, lays a hand on it and goes down; sleeps; wakes and sits up."""
    k = lambda *p: keys(*p, (LONG, p[0][1]))
    _at['rump'] = k((0, 0), (8.0, 0), (10.0, 1), (20.2, 1), (21.9, 0))
    _at['tuck'] = k((0, 0), (6.9, 0), (8.2, 1), (21.6, 1), (22.8, 0))
    _at['chest'] = k((0, 0), (7.7, 0), (8.5, .30), (9.9, 1), (19.7, 1), (21.5, 0))
    _at['tail'] = k((0, 0), (5.7, 0), (7.7, .95), (8.6, 1), (20.6, 1), (23.4, 0))
    _at['hand'] = k((0, 0), (7.15, 0), (7.8, 1), (20.65, 1), (21.2, 0))
    _at['along'] = k((0, 0), (6.9, 0), (7.1, .5), (8.6, .5), (9.05, .85), (9.25, .85), (9.55, .45), (10.0, 0), (19.7, 0), (20.15, .45), (20.55, .85), (21.5, .85), (22.5, 0))
    _at['above'] = k((0, 0), (7.4, 0), (7.75, 1.6), (8.25, .5), (8.95, .2), (9.4, -1.2), (9.65, -1.4), (10.0, 0), (20.65, 0), (20.93, 1.2), (21.2, 0))      # the hand lies on the fur of the tail, not in it, while the thick part of the tail is still on its way
    _at['under'] = k((0, 0), (8.2, 0), (8.85, 1), (20.15, 1), (20.75, 0))
    _at['prop'] = k((0, 0), (12., 0), (13., 1), (21.2, 1), (21.65, 0))
    _at['low'] = k((0, 0), (8.3, 0), (8.9, 1), (9.1, 1), (9.6, 0), (19.95, 0), (20.45, 1), (20.75, 1), (21.3, 0))
    _at['wide'] = k((0, 0), (19.7, 0), (20.2, 1), (20.6, 1), (21.0, 0))
    _at['reach'] = k((0, 0), (8.9, 0), (9.7, 1), (19.95, 1), (20.65, 0))
    _at['chin'] = k((0, 0), (8.2, 0), (10.0, 1), (19.5, 1), (20.9, 0))
    _at['head'] = k((0, -8), (.6, -9), (2.35, -31), (2.62, -5), (3.3, -7), (3.7, -11), (4.9, 9), (5.6, 8), (6.3, -9), (7.0, -24), (7.6, -27), (8.8, -27), (9.7, -8), (10.3, 0), (11.0, -10), (19.0, -10), (19.9, 5), (20.9, 2), (22.2, -8))
    _at['look'] = k((0, 6), (2.35, 10), (2.62, 4), (5.9, 4), (6.9, 38), (7.6, 40), (8.8, 48), (9.7, 58), (10.4, 40), (11.0, 45), (19.0, 45), (20.1, 40), (21.6, 12), (22.8, 6))
    _at['tilt'] = k((0, 0), (2.35, 9), (2.62, -2), (3.4, 0), (6.9, -6), (8.0, 0), (9.6, 32), (10.4, 24), (11.0, 25), (19.0, 25), (20.3, 14), (21.4, -5), (22.6, 0))
    _at['lids'] = k((0, .42), (.5, .45), (1.3, .75), (2.0, 1), (2.42, 1), (2.60, .05), (3.2, .15), (3.7, .45), (4.1, 1), (5.8, 1), (6.2, .35), (7.6, .42), (8.6, .7), (9.4, 1), (18.6, 1), (19.2, .55), (19.45, .6), (19.7, 1), (19.9, 1), (20.3, .3), (22.0, .3))
    _at['mouth'] = k((0, 0), (3.6, 0), (4.0, 5), (4.65, 23), (5.2, 25), (5.55, 22), (5.95, 4), (6.15, 0), (11.55, 0), (11.75, 3.2), (11.95, .8), (12.15, 3), (12.4, 0))
    _at['tongue'] = k((0, 0), (4.4, 0), (5.15, .5), (5.55, .3), (5.9, 0))
    return _at


def napping(t):
    """24 seconds, end to end."""
    from motion import blink, flick, held, keys, sniff, wave
    from rig import Face
    t = t % LONG
    at = {k: f(t) for k, f in (_at or _curves(keys)).items()}
    asleep = float(soft((t-9.6)/1.2)*soft((19.4-t)/.8))
    air = .5-.5*np.cos(2*np.pi*t/(LONG/8))              # a breath takes three seconds
    wide = float(soft((t-3.6)/.7)*soft((5.95-t)/.5))
    twitch = flick(t, 15.3, 1., .5)+.6*flick(t, 15.75, 1., .4)
    b = curled(*(at[k] for k in ('rump', 'chest', 'tail', 'hand', 'under')), head=at['head']+.5*air*(1-asleep), look=at['look'], tilt=at['tilt'], chin=at['chin'],
               rise=.8*air, swing=6*wave(t, LONG/6)*(1-asleep)+5*twitch, above=at['above'], along=at['along'], low=at['low'], wide=at['wide'], prop=at['prop'], tuck=at['tuck'], reach=at['reach'])
    s = max(at['lids'], blink(t, 3.05, 6.55, 20.75, 22.3))
    gaze = np.clip(held(t, (.2, 0), (2.62, -10), (3.3, 0), (6.45, 14), (8.4, 8), (19.2, -6), (20.6, 4), (22.0, 0)), -14, 14)
    left, right = flick(t, 13.2, 26)+flick(t, 13.55, 16)+flick(t, 2.66, 14), flick(t, 16.9, 18)+flick(t, 21.6, 20)
    start = float(soft((t-2.42)/.12)*soft((3.3-t)/.6))     # it wakes with a start
    low = .5*asleep+.25*float(soft((t-.6)/1.)*soft((2.5-t)/.15))
    ears = tuple((6*asleep+k, .35*start+.35*wide-low, 0) for k in (left, right))
    nose = max(.5*wide, .7*sniff(t, 6.5, 7.3), .6*sniff(t, 19.2, 20.2))
    return b, Face(mouth=at['mouth'], tongue=at['tongue'], shut=(s, s), gaze=(gaze, -6*float(soft((t-6.3)/.4)*soft((8.6-t)/.6))), nose=nose, brow=.4+.5*start+.4*wide-.15*asleep, puff=.45*wide, fan=12*wide+6*start,
                   ears=ears, breath=(.10+.12*asleep)*air), (0, 0, 0)


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True)
    for t in np.arange(0, LONG, .5):
        b, look, _ = napping(t)
        g = b.legs
        print(f'{t:5.2f}', 'head', b.head.new, 'chest', b.chest(P.SPINE[5]), 'tip', b.tail_line[-1], 'tail low', round(b.tail_line[:, 2].min(), 1), 'stretch', *(round(g[k].stretch, 2) for k in ('foreL', 'foreR', 'hindL', 'hindR')))
