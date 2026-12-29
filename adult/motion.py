"""Poses and clips. All lengths and angles of the poses come from poses.py, where they were checked against photographs and films; here they are put in time.

A clip gives for every moment a body, a face and a shift, and the camera that films it.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable
import numpy as np
from scipy.interpolate import PchipInterpolator
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
import bamboo
import sitting
import sleeping
import glancing
import device
import made
import animal
from rig import Face

device.full_speed()                                      # here, because every long program and its helper processes import this file
HIP, TIP = P.HIND[0], P.TIP['hind']


def smooth(table):
    """The same key values with a smooth curve through them."""
    x, y = np.array(table, float).T
    s = np.linspace(x[0], x[-1], 60)
    return np.c_[s, PchipInterpolator(x, y)(s)]


P.SWING, P.GROUND = ({k: smooth(t) for k, t in d.items()} for d in (P.SWING, P.GROUND))
soft = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))


def rolling(kind, p, step=P.footstep):
    """poses.footstep, but the toes take their time to fold as the foot leaves the ground: they begin a frame before it does. The moments drawn on the walking sheet stay as they are."""
    q, foot, toes, down = step(kind, p)
    s = (p-P.DUTY)/(1-P.DUTY)
    return q, foot, foot*float(soft((s+.10)/.38)), down


P.footstep = rolling
wave = lambda t, period, when=0.: np.sin(2*np.pi*(t-when)/period)
unit = lambda a: a/np.linalg.norm(a)


def keys(*pairs):
    """A curve through (moment, value) that rests at its turning points."""
    t, v = np.array(pairs, float).T
    f = PchipInterpolator(t, v)
    return lambda x: float(f(np.clip(x, t[0], t[-1])))


def blink(t, *moments, down=.07, rest=.04, up=.16):
    """Share of the lids at time t: they fall fast and rise slower."""
    return max([0.]+[float(min(soft((t-m)/down), soft((m+down+rest+up-t)/up))) for m in moments])


def flick(t, moment, much, long=.32):
    """A quick turn of an ear and its way back."""
    s = (t-moment)/long
    return much*float(np.sin(np.pi*np.clip(s, 0, 1)**.6)**2) if 0 < s < 1 else 0.


def sniff(t, start, end, rate=5.):
    """Tip of the nose while the animal sniffs: up and down some five times a second."""
    return .5*(1-np.cos(2*np.pi*rate*(t-start)))*float(soft((t-start)/.15)*soft((end-t)/.2))


def held(t, *steps, fast=.07):
    """What the eyes look at: they jump there in two frames and stay, with tiny jumps in between."""
    v = 0.
    for when, to in steps:
        v += (to-v)*float(soft((t-when)/fast))
    tiny = np.interp((t*1.7) % 5, *zip(*[(0, 0), (.9, 0), (.95, 1.3), (2.1, 1.3), (2.15, -.9), (3.6, -.9), (3.65, .6), (4.6, .6), (4.65, 0), (5, 0)]))
    return v+float(tiny)


def camera(turn, height, centre, wide, high, far=300.):
    """A camera `far` centimetres away; `turn` 0 looks at the left side, 90 at the face."""
    right, up, to, c, *_ = animal.look(f'{turn},{height},0,0,0,1,1', None)
    c = np.asarray(centre, float)
    return right, up, to, c, wide, high, c+far*to


@dataclass
class Clip:
    long: float                                         # seconds
    at: Callable                                        # time -> (body, face, shift)
    camera: Callable                                    # time -> camera
    rate: int = 30
    near: bool = False                                  # a close-up of the head
    loops: bool = False


# ---------------------------------------------------------------- walk
def walking(t):
    """One stride over and over, on the spot: the camera goes along."""
    s = (t/P.TIME) % 1
    b = P.walk(s)
    nod = 1.6*np.cos(4*np.pi*(s-.30))
    b.head.R = b.head.R@P.turn(nod+13)                   # it looks ahead with open eyes, not up from under its brow
    ear = 2.5*np.cos(4*np.pi*(s-.42))
    return b, Face(ears=((5+ear, .1, 0), (5+ear, .1, 0)), breath=.05*np.cos(4*np.pi*s), gaze=(0, 3-nod), brow=1.), (0, 0, 0)


def coming(t):
    """Four strides towards the camera, with a blink, a turned ear and a sniff."""
    b, look, shift = walking(t)
    s = blink(t, 1.30, 2.95)
    left, right = flick(t, 1.95, 24), flick(t, 2.2, 15)
    look.shut = (s, s)
    look.ears = tuple((out+much, up, fore) for (out, up, fore), much in zip(look.ears, (left, right)))
    look.nose = sniff(t, 2.35, 3.0)
    look.fan = 5*look.nose
    return b, look, shift


# ---------------------------------------------------------------- standing still
def quiet(head=0., look=0., tilt=0., tail=(0., 0.), lift=0., lean=0.):
    """poses.idle with a head that turns, a tail that sways and a weight that shifts."""
    b = P.Body((HIP[0], lean, HIP[2]-.12*abs(lean)), head=head, look=look, sway=((0, 0), (12, tail[0]), (26, (tail[0]+tail[1])/2), (40, tail[1])), course=((0, 201), (20, 197+lift/2), (40, 193+lift)))
    b.head.R = b.head.R@P.turn(tilt, 'x')
    for k, n in ((1, 'L'), (-1, 'R')):
        for kind, chain, x, a in (('fore', P.FORE, 2., -5), ('hind', P.HIND, 0, 5)):
            j, toe = (chain[3], chain[4]) if kind == 'fore' else (chain[2], chain[4])
            mid = (j+toe)/2*[1, 1, 0]
            q = (mid+P.turn(a, 'z')@(j-mid)-[x, 0, 0])*[1, k, 1]
            b.legs[kind+n] = P.fore(b.chest, k, q, yaw=a) if kind == 'fore' else P.hind(b.pelvis, k, q, yaw=a)
    return b


IDLE = 10.
_look = keys((0, 0), (1.2, 0), (2.1, 24), (4.0, 22), (5.0, -20), (6.9, -18), (8.0, 0), (IDLE, 0))
_head = keys((0, 0), (1.2, 0), (2.1, 3), (4.0, 2), (4.5, -5), (5.1, 1), (6.9, 3), (8.0, 0), (IDLE, 0))
_tilt = keys((0, 0), (2.4, 0), (3.0, 9), (3.7, 9), (4.4, 0), (IDLE, 0))


def standing(t):
    t = t % IDLE
    b = quiet(_head(t)+.5*wave(t, 2.5), _look(t), _tilt(t), (3.5*wave(t, 5), 9*wave(t, 5, .5)), 3*wave(t, 10, 1), .35*wave(t, 10))
    s = blink(t, 1.25, 3.99, 4.75, 8.2)
    # The eyes jump first, the head follows, and the eyes stay on what they have found.
    gaze = np.clip(held(t, (1.28, 24), (4.06, -20), (7.0, 0))-_look(t), -13, 13)
    nose = max(sniff(t, 2.55, 3.75), .8*sniff(t, 5.9, 6.7), .7*sniff(t, 8.7, 9.3))
    keen = soft((t-2.4)/.5)*soft((4.2-t)/.5)            # curious, with a tilted head
    left = flick(t, 3.05, 20)+flick(t, 7.3, 26)+flick(t, 7.62, 18)
    right = flick(t, 5.7, 24)
    turn = _look(t)*.25
    return b, Face(shut=(s, s), gaze=(gaze, 2+2*keen), nose=nose, brow=.45+.75*keen+.35*sniff(t, 5.9, 6.7, 1.2), puff=.3*nose, fan=9*keen+3*nose, ears=((max(turn, 0)+1.7*left, .7*keen, 0), (max(-turn, 0)+1.7*right, .7*keen, 0)), breath=.13*(1-np.cos(2*np.pi*t/2.5))/2), (0, 0, 0)


# ---------------------------------------------------------------- yawn
_open = keys((0, 0), (1.05, 0), (1.45, 5), (2.15, 24), (2.75, 26), (3.15, 24), (3.65, 5), (3.9, 0), (4.05, 0), (4.22, 8), (4.60, 8), (4.88, 0), (5.4, 0))
_lick = keys((0, 0), (4.12, 0), (4.38, 1), (4.48, .97), (4.72, 0), (5.4, 0))          # and at the end the tip of the tongue over the nose
_up = keys((0, 0), (.1, 0), (.7, -3), (2.2, 13), (3.0, 12), (3.9, -3), (4.6, 0), (5.4, 0))
_close = keys((0, 0), (1.0, 0), (1.35, .85), (1.55, 1), (3.70, 1), (4.0, .15), (4.12, 0), (4.5, 0), (4.72, 1), (4.95, 1), (5.2, 0), (5.4, 0))
_tongue = keys((0, 0), (1.9, 0), (2.7, .5), (3.2, .35), (3.6, 0), (5.4, 0))


def yawning(t):
    b = quiet(_up(t)+.4*wave(t, 2.7), 0, 2.*soft((t-1.2)/1)*soft((3.9-t)/.8), (2*wave(t, 5.4), 5*wave(t, 5.4, .5)))
    s = max(_close(t), blink(t, .35))
    wide = soft((t-1.0)/.7)*soft((3.8-t)/.5)
    soften = .45+.45*soft((t-.6)/.5)*soft((5.35-t)/.3)
    return b, Face(nose=max(.5*wide, .5*soft((t-4.2)/.1)*soft((4.75-t)/.15)), brow=soften, puff=.45*wide, fan=14*wide, lick=_lick(t), mouth=_open(t), tongue=_tongue(t), shut=(s, s), ears=((0, .4*wide, 0), (0, .4*wide, 0)), breath=.10+.20*soft((t-1.2)/1.2)*soft((3.8-t)/.7)), (0, 0, 0)


# ---------------------------------------------------------------- up on the hind legs
UP = P.threat()
BEFORE = 1.5, .45, .1                                   # which way the forearm points half way up, left side
SHRUG = 9.                                              # degrees of the blade for a centimetre
BLADE = 20                                              # as in poses.threat
_REACH = {k: UP.legs['fore'+k] for k in 'LR'}


def slerp(R, Q, u):
    """Turn between two rotations."""
    from scipy.spatial.transform import Rotation, Slerp
    return Slerp([0, 1], Rotation.from_matrix([R, Q]))(np.clip(u, 0, 1)).as_matrix()


def rearing(u, arms, feet=(None, None), sway=0., bob=(0., 0.), head=None, look=0., tail=0.):
    """Between standing on four feet, 0, and upright with raised hands, 1. `arms` is the way of the hands, `feet` that of the hind feet."""
    mix = lambda a, b, k=u: np.asarray(a, float)*(1-k)+np.asarray(b, float)*k
    hips = mix(HIP, (TIP[0]-6.84, 0, 23.2))
    hips = np.array([hips[0], sway, hips[2]-3.4*np.sin(np.pi*np.clip(u*1.15, 0, 1))**2])
    bends = mix([0]*6, (32, 16, 2, -12, -34, -34), soft(u*1.05))
    b = P.Body(hips, pelvis=43*soft(u), bends=bends, head=mix(0, -14) if head is None else head, look=look, neck=(.35*u, .12*u), rolls=[-sway*1.2]*2+[sway*.6]*5,
               course=((0, mix(201, 222+_LOW)), (9, mix(199, 241+_LOW)), (22, mix(197, 208+_LOW)), (40, mix(193, 193+_LOW))), sway=((0, 0), (15, tail/2), (40, tail)))
    b.hands, b.bob, b.reared = (float(soft(arms)),)*2, bob, float(np.clip(u, 0, 1))
    for k, n, own in ((1, 'L', feet[0]), (-1, 'R', feet[1])):
        own = u if own is None else own
        yaw = float(mix(5, 12, soft(own)))
        j, toe = P.HIND[2], P.HIND[4]
        mid = (j+toe)/2*[1, 1, 0]
        a0 = (mid+P.turn(5, 'z')@(j-mid))*[1, k, 1]
        a1 = np.array([TIP[0], 6.6*k, 0])+P.turn(12*k, 'z')@((j-TIP)*[1, 0, 1])
        q = mix(a0, a1, soft(own))+[0, 0, 1.3*np.sin(np.pi*np.clip(own, 0, 1))]
        pole = unit(mix(unit(P.bend([p*np.array([1, k, 1.]) for p in P.HIND[:3]])), unit(b.pelvis.R@P.turn(20*k, 'x')@np.array([.3, 0, -1.]))))
        b.legs['hind'+n] = P.hind(b.pelvis, k, q, pole=pole, yaw=yaw)
        # Forelegs: from the print on the ground up in front of the chest to beside the head.
        m = np.array([1, k, 1.])
        j, toe = P.FORE[3], P.FORE[4]
        mid = (j+toe)/2*[1, 1, 0]
        print_ = (mid+P.turn(-5, 'z')@(j-mid)-[2, 0, 0])*m
        blade = float(mix(0, BLADE, soft(arms)))+SHRUG*(bob[0] if k > 0 else bob[1])       # small ups and downs of a raised hand come from the shoulder blade; closing the elbow would push the skin of its bend to and fro
        pin = P.FORE[0]*m+(P.FORE[1]-P.FORE[0])*m*P.PIVOT
        S = P.Frame(pin, b.chest(pin), b.chest.R@P.turn(blade))(P.FORE[1]*m)
        l1, l2 = P.length(P.FORE)[1:3]
        reach = l1+l2
        # As long as the hand stands on the ground the wrist leads and the elbow follows; a hand that cannot stay there goes up with the shoulder.
        q = print_ if np.linalg.norm(print_-S) < .97*reach else S+(print_-S)*.97*reach/np.linalg.norm(print_-S)
        rest = b.chest.R@unit(P.bend([p*m for p in P.FORE[1:4]]))
        E, _ = P.reach(S, q, l1, l2, rest)
        # Off the ground the two bones lead: upper arm and forearm turn from there to the raised pose, the forearm by way of a hand held out in front of the chest.
        # Leading the wrist alone would push the elbows together in front of the breastbone half way.
        a = float(np.clip(arms, 0, 1))
        way = soft(a)
        up = unit(unit(E-S)*(1-way)+unit(np.array(P.RAISED[0]))*m*way)
        low, high = unit(q-E), unit(np.array(P.RAISED[1]))*m
        fore_ = unit(low*(1-way)**2+2*way*(1-way)*np.array(BEFORE)*m+high*way**2)
        E = S+l1*up
        q = E+l2*fore_
        pole = unit(E-(S+q)/2)
        paw = slerp(np.eye(3), P.turn(-P.LEAN*k, 'x')@P.turn(88), soft(a*1.1-.1))
        droop = -42*np.sin(np.pi*np.clip(a, 0, 1))**2   # the hand hangs from the wrist on its way
        b.legs['fore'+n] = P.fore(b.chest, k, q, paw@P.turn(droop), blade=blade, pole=pole, yaw=-5*(1-way), twist=P.TWIST*way)
    return b


_LOW = UP.course[0][1]-222                              # poses.threat turns the tail until it touches the ground


RISE, HOLD, DROP = 1.1, 6.3, 7.5
LONG = 8.8
_u = keys((0, 0), (RISE-.45, -.02), (RISE+.1, .10), (RISE+.95, .96), (RISE+1.25, 1.0), (HOLD, 1), (HOLD+.25, .97), (HOLD+.95, .06), (HOLD+1.2, -.02), (HOLD+1.6, 0), (LONG, 0))
_arms = keys((0, 0), (RISE+.2, 0), (RISE+.75, .40), (RISE+1.4, 1.), (HOLD-.1, 1), (HOLD+.35, .60), (HOLD+.95, .0), (LONG, 0))
_left = keys((0, 0), (RISE+.30, 0), (RISE+.64, 1), (HOLD+.30, 1), (HOLD+.62, 0), (LONG, 0))
_right = keys((0, 0), (RISE+.68, 0), (RISE+1.02, 1), (HOLD+.66, 1), (HOLD+.98, 0), (LONG, 0))
_sway = keys((0, 0), (RISE+.9, 0), (RISE+1.5, .9), (RISE+2.4, -.9), (RISE+3.3, .8), (RISE+4.2, -.7), (HOLD, 0), (LONG, 0))
_nod = keys((0, 0), (.1, 0), (.5, -4), (RISE+.2, 7), (RISE+1.0, -3), (RISE+1.5, -2), (HOLD, -2), (HOLD+.5, -2), (HOLD+1.0, -6), (HOLD+1.7, 0), (LONG, 0))
_huff = keys((0, 0), (RISE+1.6, 0), (RISE+1.76, 8), (RISE+1.88, 7), (RISE+2.12, 0), (RISE+3.5, 0), (RISE+3.66, 8), (RISE+3.78, 7), (RISE+4.02, 0), (LONG, 0))


BOB = .7


def threatening(t):
    held = soft((t-RISE-1.2)/.4)*soft((HOLD-t)/.3)
    alert = lambda s: soft((s-.5)/.35)*soft((HOLD+.9-s)/.5)       # the face wakes before the body rises and calms as it comes down
    bob = BOB*held*np.array([wave(t, 1.3), wave(t, 1.3, .22)])
    b = rearing(_u(t), _arms(t), (_left(t), _right(t)), _sway(t), bob, _nod(t)+.4*_huff(t), look=4*held*wave(t, 2.6), tail=8*held*wave(t, 2.1))
    s = blink(t, .4, RISE+2.9, HOLD+1.5)
    keen = alert(t+.1)
    return b, Face(mouth=_huff(t), shut=(s, s), brow=.45+.75*alert(t), puff=.5*min(_huff(t)/6, 1), nose=min(_huff(t)/6, 1), fan=10*alert(t), gaze=(-2*held*wave(t, 2.6), 0), ears=((0, .9*keen, 6*keen), (0, .9*keen, 6*keen)), breath=.13*(1-np.cos(2*np.pi*t*6/LONG))/2), (0, 0, 0)


STILLS = dict(stand=lambda: (P.standing(), Face(), (0, 0, 0)), idle=lambda: (P.idle(), Face(), (0, 0, 0)), threat=lambda: (P.threat(), Face(brow=1.2, fan=10., ears=((0, .9, 6), (0, .9, 6))), (0, 0, 0)),
              yawn=lambda: (P.idle(), Face(mouth=26., ears=((0, .4, 0), (0, .4, 0)), shut=(1., 1.), brow=.9, puff=.45, nose=.5, fan=14.), (0, 0, 0)), half=lambda: (P.idle(), Face(mouth=13.), (0, 0, 0)),
              shut=lambda: (P.idle(), Face(shut=(1., 1.), brow=.35), (0, 0, 0)), ears=lambda: (P.idle(), Face(ears=((55, 0, 0), (0, 0, 0))), (0, 0, 0)),
              raised=lambda: (P.idle(), Face(ears=((0, 1, 0), (0, 1, 0))), (0, 0, 0)), plane=lambda: (P.idle(), Face(ears=((0, -1, 0), (0, -.6, 0))), (0, 0, 0)),
              walk=lambda: (P.walk(.1), Face(), (0, 0, 0)))

side = lambda t: camera(0, 5, (11, 0, 14.5), 104, 43.9)
CLIPS = dict(
    walk_side=Clip(P.TIME, walking, side, loops=True),
    walk_three=Clip(P.TIME, walking, lambda t: camera(48, 14, (14, 0, 13.5), 86, 48.4), loops=True),
    walk_front=Clip(4*P.TIME, coming, lambda t: camera(90, 6, (20, 0, 14.3), 46, 46), loops=True),
    walk_rear=Clip(P.TIME, walking, lambda t: camera(-52, 24, (10.5, 0, 12.6), 94, 52.9), loops=True),
    idle=Clip(IDLE, standing, lambda t: camera(50, 10, (17, 0, 14.5), 82, 46.1), loops=True),
    yawn=Clip(5.4, yawning, lambda t: camera(58, 3, (47, 2, 21.), 32, 27), near=True),
    eat=Clip(sitting.LONG, sitting.eating, lambda t: camera(60, 8, (10, 0, 17), 50, 44), loops=True),
    leaves=Clip(bamboo.LONG, bamboo.browsing, lambda t: camera(60, 8, (10, 0, 17), 50, 44), loops=True),
    sleep=Clip(sleeping.LONG, sleeping.napping, lambda t: camera(48, 8, (8, 4, 17), 54, 44), loops=True),
    tilt=Clip(glancing.TILT, glancing.tilting, lambda t: camera(80, 5, (12, 0, 20), 48, 43), loops=True),
    glance=Clip(glancing.BACK, glancing.glancing, lambda t: camera(-34, 9, (22, 2, 14.5), 82, 46.1), loops=True),
    threat=Clip(LONG, threatening, lambda t: camera(62, 6, (13, 0, 33.5), 84, 84), loops=True),
)
OWN = tuple(CLIPS)                                      # those that this program works out itself
CLIPS.update(made.clips())
