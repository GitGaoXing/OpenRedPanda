"""The muscles of the whole body on the bones of `bones.py`: where each one begins and ends, how it swells when it shortens, and how they fill the room between bones and skin.

    python anatomy.py OUT POSE [POSE ...]          bones and muscles without skin; POSE as in audit_bones.py
    python anatomy.py measure POSE [POSE ...]      how far the muscles stand out of the skin of a pose, before and after they give way to it, and what that does to their volume

Attachments: foreleg and shoulder Fisher et al. 2009 (doi 10.1111/j.1469-7580.2009.01156.x), hind leg as in `muscles.py`, after Fisher et al. 2008 (doi 10.1111/j.1469-7580.2008.00987.x), dissections of
four red pandas; back, neck and belly as in the cat, for want of a dissection, and so the tail: the muscles and what each of them does after the experiments of Wada et al. 1994 (PubMed 7696400), six on each side and the
small ones between neighbouring vertebrae; the places are those of carnivores in general. Weights: foreleg Burkholder & Prilutsky 2024 (see muscles.py); all others are estimates that only set the largest thickness.

A muscle is one strand or several. A strand is a line through places that are fixed to bones, with rings round it. In the standing animal every ring grows until it meets the skin (less the fat), a bone or a
neighbour, and never beyond what its weight allows: so the muscles lie against each other as they do in a body. In a pose the line runs through the places where the bones have taken them, and the
rings keep the volume: a strand of half the length is thicker by the root of two. The outer side of a strand is the one it has in the standing animal, carried along by its bones: worked out anew in every
pose it would jump over where a strand comes near the middle of the body. The skin is laid over these muscles (`laid.py`); where it is drawn so tight that one would still stand out, the muscle gives way
(`Muscles.under`). Nothing else enters, no motion and no time, so that the same pose always gives the same muscles.
"""
import hashlib
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import bones as B
import mesh
import muscles
import poses as P

SIDES = B.SIDES
F, H = np.array(P.FORE, float), np.array(P.HIND, float)
S_, E_, W_, K_, N_ = F[1], F[2], F[3], H[1], H[2]
near = muscles.along
FAT = .22                                               # skin and what lies between it and the muscles, cm
STATIONS, AROUND = 30, 14
UNDER, SLIDE, PRESSED, SHEET = .12, .6, 4, 3.                      # under the skin of a pose (`Muscles.under`): the least that lies between it and a muscle, cm; share of the way that a whole strand slides in one turn; turns in which it is pressed flat; cm over which the wall of the belly moves as one
bl = lambda t, f=0., s=0.: ('blade', near(F[0], S_, t, f, s))
hu = lambda t, f=0., s=0.: ('arm', near(S_, E_, t, f, s))
ul = lambda t, f=0., s=0.: ('ulna', near(E_, W_, t, f, s))
ra = lambda t, f=0., s=0.: ('radius', near(E_, W_, t, f, s))
ha = lambda x, s, z: ('hand', W_+[x, s, z])
pe = lambda x, y, z: ('pelvis', H[0]+[x, y, z])
fe = lambda t, f=0., s=0.: ('thigh', near(H[0], K_, t, f, s))
sh = lambda t, f=0., s=0.: ('shin', near(K_, N_, t, f, s))
ft = lambda x, s, z: ('foot', N_+[x, s, z])
tr = lambda x, y, z: ('trunk', np.array([x, y, z], float))
he = lambda e, up, y: ('head', B.A.grown(B.sk(e, up, y)+B.A.HEAD))
ja = lambda e, up, y: ('jaw', B.A.grown(B.sk(e, up, y)+B.A.HEAD))
OLE, SIT, HEEL = ul(-.155, -.75), pe(-1.9, .1, -2.3), ft(-1.75, .2, -1.1)
CAP, POINT = (('patella', B.along(K_, N_).T@np.array([t, .02, 0])) for t in (-.38, .38))                                         # upper and lower end of the kneecap, measured from its own middle
# name: grams, depth against width, share of the way that is belly and not tendon, strands
TABLE = {
    # --- back and neck
    'multifidus': (30, .9, (0, 1), [[tr(9., .5, 24.9), tr(16, .5, 26.4), tr(24, .5, 26.8), tr(31, .45, 25.4), tr(37.5, .45, 23.1)]]),
    'longissimus': (62, .8, (0, 1), [[pe(1.0, -2.2, 4.5), tr(14, 1.35, 25.9), tr(20, 1.4, 26.7), tr(26, 1.35, 26.2), tr(32, 1.15, 24.8), tr(38, 1.1, 22.3)]]),
    'iliocostalis': (24, .7, (0, 1), [[pe(3.3, -1.0, 4.9), tr(18, 2.6, 25.5), tr(25, 2.75, 25.9), tr(31, 2.75, 24.5), tr(36.5, 1.9, 22.6)]]),
    'splenius': (8, .35, (0, 1), [[tr(37.2, .35, 24.0), tr(41, .75, 23.3), he(-2.95, 1.75, 1.35)]]),
    'semispinalis': (14, .7, (0, 1), [[tr(36, .75, 23.2), tr(40.5, .6, 22.4), he(-3.2, 1.75, .6)]]),
    'longissimus of the neck': (9, .8, (0, 1), [[tr(35.5, 1.5, 22.8), tr(41, 1.35, 21.4), tr(44.7, 1.4, 21.5)]]),
    'scalenus': (6, .6, (0, 1), [[tr(42, 1.1, 20.4), tr(38, 1.7, 19.9), tr(33.8, 3.2, 18.4)]]),
    'longus colli': (5, .7, (0, 1), [[tr(36, .4, 21.6), tr(41, .45, 19.9), he(-1.6, -.25, .4)]]),
    'sternomastoid': (8, .6, (0, 1), [[tr(38.7, .45, 17.3), tr(42, 1.5, 17.7), he(-2.2, .15, 2.35)]]),
    'sternohyoid': (4, .5, (0, 1), [[tr(38.4, .3, 17.4), tr(42.5, .5, 17.4), he(1.2, -2.3, .5)]]),
    'brachiocephalicus': (16, .4, (0, 1), [[he(-2.6, 1.0, 1.7), tr(41.5, 2.6, 20.6), bl(1.02, 1.5, .5), hu(.5, .6, .0)], [he(-2.3, .1, 2.0), tr(41.8, 2.4, 19.0), bl(1.1, 1.3, .0), hu(.45, .6, -.2)]]),
    'omotransversarius': (4, .5, (0, 1), [[tr(44.5, 1.5, 21.5), tr(41.2, 2.5, 21.8), bl(.88, .75, 1.4)]]),
    # --- shoulder girdle
    'trapezius, neck': (5, .22, (0, 1), [[tr(43.4, .25, 23.0), tr(41, 1.7, 22.7), bl(.85, .55, 1.4)], [tr(41.3, .25, 22.9), tr(39.6, 1.6, 23.0), bl(.6, .5, 1.3)], [tr(39, .25, 23.4), bl(.36, .4, 1.15)]]),
    'trapezius, chest': (5, .2, (0, 1), [[tr(37, .25, 24.3), bl(.27, .3, 1.0)], [tr(34, .25, 25.3), tr(34.5, 2.0, 25.0), bl(.2, .2, .9)], [tr(30.5, .25, 26.3), tr(33, 2.0, 25.3), bl(.12, -.6, .7)]]),
    'rhomboideus': (9, .4, (0, 1), [[tr(42.5, .3, 22.5), bl(.1, 1.3, .05)], [tr(38.5, .3, 23.4), bl(0., .3, .0)], [tr(36, .3, 24.4), bl(.03, -1.5, .0)]]),
    'serratus ventralis': (26, .3, (0, 1), [[tr(41.5, 1.1, 20.8), bl(.1, 1.3, -.3)], [tr(37.3, 1.9, 19.7), bl(.05, .4, -.3)], [tr(34.6, 3.1, 19.0), bl(.04, -.6, -.3)], [tr(32.4, 3.8, 18.9), bl(.06, -1.6, -.3)], [tr(30.6, 4.25, 19.6), bl(.12, -2.7, -.2)]]),
    'latissimus': (28, .16, (0, 1), [[tr(31.5, .5, 26.2), tr(32.6, 3.4, 24.0), bl(.75, -2.8, .4), hu(.32, -.1, -.4)], [tr(26.5, .6, 27.0), tr(29.5, 4.2, 23.2), bl(.9, -3.4, .5), hu(.32, -.1, -.4)], [tr(21., 1.6, 26.8), tr(27, 4.7, 21.8), tr(32, 4.7, 18.9), hu(.32, -.1, -.4)], [tr(23.5, 4.2, 20.6), tr(29, 4.7, 19.2), hu(.32, -.2, -.5)]]),
    'pectoralis superficialis': (9, .35, (0, 1), [[tr(38.0, .25, 16.7), hu(.35, .75, -.3)], [tr(35.8, .25, 15.6), tr(36.6, 1.8, 15.5), hu(.58, .6, -.1)]]),
    'pectoralis profundus': (27, .3, (0, 1), [[tr(34.8, .3, 15.2), tr(37, 2.4, 16.6), hu(.02, .65, -.5)], [tr(32., .35, 14.9), tr(34.6, 2.4, 15.7), hu(.08, .6, -.4)], [tr(28.5, .4, 14.8), tr(32, 2.6, 15.4), hu(.18, .55, -.3)], [tr(24, 1.4, 15.0), tr(30, 3.3, 15.7), hu(.25, .4, -.4)]]),
    'deltoid, blade': (3.5, .4, (0, 1), [[bl(.4, -.2, 1.1), bl(.85, -.7, 1.0), hu(.36, .4, .5)]]),
    'deltoid, acromion': (3, .5, (0, 1), [[bl(.93, .6, 1.5), hu(.42, .55, .35)]]),
    'supraspinatus': (17, .8, (0, .95), [[bl(.06, .75, .3), bl(.55, 1.2, .35), hu(-.02, .6, .3)]]),
    'infraspinatus': (15, .5, (0, .95), [[bl(.1, -.55, .55), bl(.55, -.45, .7), hu(.03, .25, .8)], [bl(.16, -2.2, .75), bl(.62, -1.2, .7), hu(.07, .0, .8)]]),
    'subscapularis': (13, .4, (0, .95), [[bl(.08, .5, -.3), bl(.55, .3, -.45), hu(.03, .1, -.7)], [bl(.1, -1.5, -.25), bl(.6, -.7, -.45), hu(.06, 0, -.7)]]),
    'teres major': (8.5, .7, (0, 1), [[bl(.17, -2.8, .0), bl(.65, -2.1, -.1), hu(.33, -.1, -.4)]]),
    'teres minor': (1.2, .7, (0, 1), [[bl(.6, -1.3, .25), hu(.1, -.15, .7)]]),
    # --- arm
    'triceps, long head': (23, .75, (0, .93), [[bl(.68, -1.2, .1), hu(.45, -2.0, .1), OLE]]),
    'triceps, outer head': (9, .6, (0, .95), [[hu(.1, -.35, .7), hu(.55, -.85, .8), ul(-.15, -.7, .2)]]),
    'triceps, inner heads': (8, .7, (0, .95), [[hu(.14, -.45, -.4), hu(.6, -.75, -.45), ul(-.14, -.7, -.25)]]),
    'anconeus': (1, .5, (0, 1), [[hu(.8, -.35, .4), ul(.03, -.45, .35)]]),
    'biceps': (6, .9, (.1, .88), [[bl(.97, .8, .0), hu(.05, .75, -.1), hu(.6, .85, -.1), ra(.14, .3, -.1)]]),
    'brachialis': (3.5, .8, (0, .95), [[hu(.2, -.3, .5), hu(.7, .45, .5), ul(.12, .2, .0)]]),
    'brachioradialis': (2.2, .5, (0, .75), [[hu(.68, .0, .7), ra(.25, .8, .5), ra(.92, .45, -.1)]]),
    'extensor carpi radialis': (4, .8, (0, .62), [[hu(.8, .1, .85), ra(.25, .55, .75), ra(.85, .5, .1), ha(1.4, -.45, .05)]]),
    'extensor of the digits': (3, .8, (0, .62), [[hu(.95, .0, .9), ra(.3, .15, .9), ra(.88, .45, .4), ha(1.5, .1, .1)]]),
    'extensor carpi ulnaris': (3.5, .8, (0, .66), [[hu(.98, -.2, .85), ul(.35, -.3, .85), ul(.9, -.05, .65), ha(.9, .85, -.25)]]),
    'abductor of the thumb': (1.5, .6, (0, .7), [[ul(.25, .0, .55), ra(.8, .55, .0), ha(.5, -1.0, -.3)]]),
    'pronator teres': (2, .7, (0, .95), [[hu(.97, .0, -.9), ra(.5, .35, -.25)]]),
    'flexor carpi radialis': (2.5, .8, (0, .6), [[hu(1.0, -.1, -1.0), ra(.3, -.05, -.7), ra(.88, -.2, -.45), ha(.9, -.4, -.5)]]),
    'flexors of the digits': (14, .8, (0, .68), [[hu(1.0, -.3, -.85), ul(.3, -.55, -.45), ul(.85, -.45, -.05), ha(.6, -.1, -.75)]]),
    'flexor carpi ulnaris': (4, .7, (0, .7), [[ul(-.06, -.7, -.15), ul(.35, -.75, .2), ul(.85, -.45, .4), ha(-.6, .95, -.6)]]),
    # --- belly
    'rectus abdominis': (17, .28, (0, 1), [[tr(31, .9, 14.7), tr(25, 1.0, 14.6), tr(18.5, .95, 15.2), pe(1.2, -2.6, -1.9)]]),
    'oblique of the belly': (30, .12, (0, 1), [[tr(29.5, 4.0, 17.3), tr(23, 3.2, 15.4), tr(17, 2.4, 15.8), pe(1.6, -2.0, -1.5)], [tr(27.5, 4.6, 19.6), tr(21.5, 4.0, 17.5), tr(16, 3.6, 17.2), pe(2.4, -1.0, -.4)], [tr(25, 4.4, 21.8), tr(20, 4.1, 20.2), tr(15.5, 3.7, 19.8), pe(3.3, -.6, 1.4)], [tr(22.5, 3.6, 24.0), tr(18, 3.7, 22.9), pe(3.6, -.7, 3.0)]]),
    'iliopsoas': (26, .8, (0, .95), [[tr(23, .9, 24.4), tr(15.5, 1.2, 23.3), pe(1.5, -1.3, .7), fe(.17, -.05, -.3)]]),
    # --- thigh
    'gluteus medius': (18, .6, (0, .95), [[pe(3.4, -.6, 4.4), pe(1.6, .2, 2.4), fe(.0, -.15, 1.5)]]),
    'gluteus superficialis': (5, .3, (0, 1), [[pe(1.5, -2.2, 4.4), pe(-.5, .2, 2.4), fe(.2, -.2, 1.5)]]),
    'tensor fasciae latae': (5, .4, (0, 1), [[pe(3.9, -.7, 3.3), pe(2.7, .7, .6), fe(.5, .9, 1.4)]]),
    'gluteofemoralis': (6, .4, (0, 1), [[pe(-2.6, -2.5, 3.0), pe(-2.3, .5, .8), fe(.55, -1.2, 1.4), fe(.93, .3, 1.2)]]),
    'rectus femoris': (13, .9, (0, .92), [[pe(.75, -.1, .9), fe(.45, 1.3, .5), CAP]]),
    'vastus lateralis': (22, .7, (0, .94), [[fe(.08, .35, 1.3), fe(.5, .75, 1.25), CAP]]),
    'vastus medialis': (13, .7, (0, .94), [[fe(.14, .3, .4), fe(.55, .75, -.1), CAP]]),
    'biceps femoris': (38, .35, (0, .86), [[pe(-1.7, .3, -1.9), fe(.4, -1.5, 1.5), fe(.93, .55, 1.3)], [SIT, fe(.72, -2.3, 1.3), sh(.14, .35, 1.1)], [SIT, fe(.85, -2.9, .9), sh(.4, -.3, .9)]]),
    'semitendinosus': (14, .8, (0, .95), [[SIT, fe(.8, -3.0, .1), sh(.27, .3, -.65)]]),
    'semimembranosus': (26, .7, (0, .95), [[pe(-1.8, -.4, -2.5), fe(.6, -1.9, -.6), fe(.97, -.3, -.95)], [pe(-1.6, -.7, -2.7), fe(.75, -1.9, -1.0), sh(.06, -.1, -1.0)]]),
    'obturators': (9, .6, (0, .95), [[pe(.2, -1.7, -1.8), pe(-1.4, -.2, -.6), fe(.03, -.5, 1.0)], [SIT, fe(.16, -.45, .8)]]),
    'adductors': (26, .6, (0, 1), [[pe(1.2, -2.7, -1.9), fe(.3, -.3, .3)], [pe(.7, -2.6, -2.5), fe(.55, -.3, .1)], [pe(.2, -2.5, -3.0), fe(.82, -.35, -.2)]]),
    'gracilis': (9, .25, (0, .95), [[pe(.7, -2.9, -2.5), fe(.75, -1.0, -1.7), sh(.16, .5, -.8)], [pe(-.4, -2.5, -3.2), fe(.85, -2.1, -1.5), sh(.24, .3, -.8)]]),
    'sartorius': (11, .35, (0, .97), [[pe(4.0, -.8, 3.2), fe(.4, 2.0, -.2), CAP], [pe(3.9, -1.0, 2.9), fe(.5, 1.2, -1.2), sh(.1, .6, -.85)]]),
    'ligament of the kneecap': (1, .5, (0, .01), [[POINT, sh(.08, .75, .0)]]),
    # --- shank
    'gastrocnemius': (18, .8, (0, .68), [[fe(.95, -.55, .6), sh(.28, -1.15, .6), sh(.75, -1.0, .1), HEEL], [fe(.95, -.55, -.6), sh(.28, -1.1, -.5), sh(.75, -1.0, -.05), HEEL]]),
    'soleus': (4, .5, (0, .75), [[sh(.05, -.4, .95), sh(.4, -.65, .65), HEEL]]),
    'flexors of the toes': (11, .8, (0, .7), [[sh(.1, -.55, .1), sh(.45, -.6, -.15), sh(.93, -.5, -.3), ft(1.0, -.3, -1.25)]]),
    'tibialis cranialis': (6, .8, (0, .66), [[sh(.06, .4, .5), sh(.35, .55, .4), sh(.9, .45, -.1), ft(1.7, -.75, -.6)]]),
    'extensor of the toes': (3, .8, (0, .66), [[fe(.99, .1, .85), sh(.35, .3, .8), sh(.92, .4, .25), ft(2.2, .1, -.75)]]),
    'peroneus': (4, .7, (0, .7), [[sh(.09, -.05, 1.05), sh(.45, -.1, .85), sh(.96, -.25, .7), ft(1.3, .9, -1.2)]]),
    # --- jaw
    'temporalis': (16, .45, (0, 1), [[he(-2.6, 2.8, 1.15), he(-1.0, 2.1, 2.62), ja(1.2, 1.1, 2.7)], [he(-1.3, 4.35, .55), he(-.2, 2.9, 2.45), ja(1.35, 1.3, 2.7)], [he(.6, 4.6, .55), he(.9, 3.1, 2.2), ja(1.5, 1.4, 2.7)], [he(2.1, 4.2, .6), he(2.0, 2.85, 1.85), ja(1.9, 1.3, 2.65)], [he(3.4, 3.75, .75), he(3.0, 2.7, 1.6), ja(2.25, 1.1, 2.6)]]),
    'masseter': (12, .5, (0, 1), [[he(3.6, .3, 3.4), ja(2.1, -.9, 2.95), ja(1.3, -2.3, 2.45)], [he(1.0, 1.15, 4.0), ja(.7, -.3, 3.2), ja(.3, -1.6, 2.5)]]),
}


# Between the ribs: one strand in every gap.
_ribs = [B.rib_at(k) for k in range(B.CHEST)]
TABLE['between the ribs'] = (.9*(B.CHEST-1), .3, (0, 1), [[tr(*(a[i]+b[i])/2) for i in (2, 12, 24, 38)] for a, b in zip(_ribs, _ribs[1:])])
# The tail. On each side lie five long cords round the vertebrae. The two outer ones come from the sacrum with a belly each and send long thin tendons far back, one behind the other; the three others are short bundles from vertebra to
# vertebra, one over the other like tiles, so that where the tail bends the inner ones grow short and thick and the outer ones long and thin. Two more come from the pelvis and turn and lower the root.
ROUND = np.array([(0, 1.2), (3, 1.2), (5, 1.), (6, .8), (7, .68), (9, .62), (13, .47), (17, .3)])            # how far from the middle of the tail bones its muscles reach, by the number of the vertebra, cm
def ca(k, turn, far=.62, x=0.):
    """A place beside vertebra k of the tail: `turn` degrees from straight above, `far` of the way from its middle to the outside of the muscles."""
    r = np.interp(k, *ROUND.T)*far; i = int(np.clip(round(k), 0, len(B.TAIL)-1)); return 'tail', i, np.array([x, r*np.sin(np.radians(turn)), r*np.cos(np.radians(turn))])


def cords():
    out = {}; size = lambda k: np.interp(k, *ROUND.T)**2
    for name, turn, grams, start in (('outer lifter of the tail', 52, 7.5, [tr(14.5, 1.0, 25.6), tr(11, .9, 24.9)]), ('outer lowerer of the tail', 128, 6.5, [tr(11.5, .8, 22.9)])):
        ends = 6, 9, 12, 15, 17; much = np.array([size(k-3) for k in ends])*[6+k for k in ends]
        for i, (k, m) in enumerate(zip(ends, much/much.sum())):         # the one that reaches farthest lies outermost, its belly ends some vertebrae before its tendon does
            out[f'{name}, to vertebra {k+1}'] = grams*m, .8, (0, [.9, .8, .72, .66, .62][i]), [[*start, *(ca(j, turn+(i-2)*7*(1 if turn < 90 else -1), .5+.09*i) for j in range(1, k+1, 2)), ca(k, turn, .6)]]
    for name, turn, grams, first in (('inner lifter of the tail', 17, 4, [tr(12.5, .35, 25.3), tr(9.8, .35, 24.4)]), ('inner lowerer of the tail', 163, 2.5, [tr(10.5, .3, 22.7)]), ('between the vertebrae of the tail', 91, 3, [])):
        runs = [(a, min(a+4, 17)) for a in range(0, 15, 2)]; much = np.array([size((a+c)/2)*(c-a) for a, c in runs])
        for i, ((a, c), m) in enumerate(zip(runs, much/much.sum())):
            out[f'{name} {i+1}'] = grams*m, .9, (0, 1), [[*(first if a == 0 else []), *(ca(j, turn, .6) for j in range(a, c+1))]]
    out['coccygeus'] = 3, .35, (0, 1), [[pe(-.9, -1.5, .5), ca(2, 100, .6)], [pe(-1.0, -1.45, .2), ca(4, 105, .6)]]
    out['iliocaudalis'] = 3, .3, (0, .9), [[pe(1.2, -1.9, 1.2), pe(-1., -2.3, .9), ca(5, 140, .6)], [pe(.6, -1.9, .2), pe(-1.6, -2.4, .3), ca(6, 150, .6)]]
    return out


CORDS = cords(); TABLE |= CORDS
BELLY = 'rectus abdominis', 'oblique of the belly'     # the wall of the belly: it goes with what it holds
WALL = 'between the ribs', 'oblique of the belly'      # these reach from one strand to the next, however far that is

# Broad muscles are sheets: between two of their strands lie this many more, on the straight way from one to the other.
SHEETS = {'coccygeus': 2, 'iliocaudalis': 2, 'trapezius, neck': 4, 'trapezius, chest': 4, 'rhomboideus': 4, 'serratus ventralis': 4, 'latissimus': 6, 'pectoralis superficialis': 3, 'pectoralis profundus': 4, 'subscapularis': 2, 'infraspinatus': 1, 'brachiocephalicus': 2,
          'oblique of the belly': 7, 'biceps femoris': 3, 'semimembranosus': 1, 'adductors': 2, 'gracilis': 3, 'sartorius': 3, 'masseter': 3, 'temporalis': 2}


def key(part, n):
    return {'hand': ('hand', 0, 0, n), 'foot': ('foot', 0, 0, n), 'pelvis': ('pelvis',), 'head': ('head',), 'jaw': ('jaw',)}.get(part, (part, n))


class Muscles:
    """Lines, rings and nets of all muscles of a pose. `skin` is the bare skin at rest, (points, faces)."""
    def __init__(self, skeleton, skin):
        self.s = skeleton; self.skin = skin[0]; self.names, self.at, self.cap = [], [], []
        for name, (grams, flat, belly, strands) in TABLE.items():
            for i, places in enumerate(strands):
                for side, n in SIDES:
                    self.names.append((name, i, n)); self.at.append([(x[0], x[-1]*[1, side, 1.], *x[1:-1]) for x in places]); self.cap.append((grams/len(strands), flat, belly))
        self.pairs = []                                  # (one strand, the next, how far between them)
        for name, more in SHEETS.items():
            for _, n in SIDES:
                own = [j for j, x in enumerate(self.names) if x[0] == name and x[2] == n]
                for a, b in zip(own, own[1:]):
                    self.pairs += [(a, b, (i+1)/(more+1)) for i in range(more)]
        self.names += [(self.names[a][0], self.names[a][1]+t, self.names[a][2]) for a, _, t in self.pairs]
        for a, b, t in self.pairs:
            self.cap.append(self.cap[a])
        many = {name: sum(x[0] == name for x in self.names)/2 for name in TABLE}
        self.cap = [(TABLE[x[0]][0]/many[x[0]], *c[1:]) for x, c in zip(self.names, self.cap)]
        self.trunk = np.array([x[1] for places in self.at for x in places if x[0] == 'trunk']); self.back = [np.vstack([np.c_[f[:, :3].T, -f[:, :3].T@f[:, 3]], [0, 0, 0, 1]]) for f in skeleton.tail(P.standing())]
        rest = P.standing(); self.first, self.share = None, []; line, out, T = self.lines(rest); self.sole = [np.array([[f/max(w, 1e-9) if w else f for f, w in zip(row, ws)] for row, ws in zip(x, y)]) for x, y in zip(T, self.share)]; u, _ = self.axes(line, out); self.first = u, np.gradient(line, axis=1)
        self.long = np.linalg.norm(np.diff(line, axis=1), axis=2).sum(1)
        key_ = hashlib.sha256(Path(__file__).read_bytes()+Path(B.__file__).read_bytes()+skin[0].astype('f4').tobytes()).hexdigest()[:8]; kept = Path(__file__).resolve().parent/'out'/f'anatomy_{key_}.npz'
        self.colour = np.array([[self.tendon(j, u) for u in np.linspace(0, 1, STATIONS)] for j in range(len(self.names))])
        if kept.exists():
            z = np.load(kept); self.r, self.off = z['r'], z['off']; return
        laid = skeleton.lay(rest); self.off = np.zeros((*line.shape[:2], 2)); a = np.linspace(0, 2*np.pi, AROUND, endpoint=False)
        self.off[..., 0] = self.settled(line, out, skin, laid)
        self.off[[x[0] == 'ligament of the kneecap' for x in self.names]] = 0                                        # held taut
        for turn in range(3):                           # the line moves into the middle of the room that the muscle has found, and it grows again from there
            u, w = self.axes(line, out); self.r = self.sculpted(line+self.off[..., :1]*u+self.off[..., 1:]*w, out, skin, laid)
            if turn < 2:
                c = np.stack([(self.r**3*f(a)).sum(2)/(self.r**2).sum(2)*2/3 for f in (np.cos, np.sin)], 2); c[[x[0] in SHEETS or x[0] in WALL for x in self.names]] *= [1, 0]
                self.off = np.clip(self.off+c*np.clip(np.minimum(np.arange(STATIONS), np.arange(STATIONS)[::-1])/5, 0, 1)[None, :, None], -1., 1.)
                for _ in range(4):
                    self.off[:, 1:-1] = (self.off[:, 2:]+2*self.off[:, 1:-1]+self.off[:, :-2])/4
        for old in kept.parent.glob('anatomy_*.npz'):
            old.unlink()
        np.savez(kept, r=self.r, off=self.off)

    def tendon(self, j, u):
        a, b = self.cap[j][2]; return float(np.clip(min((u-a)/.06+(a == 0)*1., (b-u)/.06+(b == 1)*1.), 0, 1))

    def lines(self, b, jaw=0.):
        """Middle lines (strands, stations, 3), the way outwards at every station and, in the standing animal, the turns of the bones there."""
        m = self.s.frames(b, jaw); tail = [f@g for f, g in zip(self.s.tail(b), self.back)]; col = B.column_frames(b, self.trunk); i = 0; L, O, T = [], [], []
        middle = B.column_frames(b, np.stack([np.linspace(4, 46, 40), np.zeros(40), np.interp(np.linspace(4, 46, 40), (4, 12, 24, 34, 40, 46), (21.5, 21, 21, 20.5, 20.3, 20.5))], 1)); mid = np.array([f[:, 3]+f[:, :3]@np.array([x, 0, z]) for f, x, z in zip(middle, np.linspace(4, 46, 40), np.interp(np.linspace(4, 46, 40), (4, 12, 24, 34, 40, 46), (21.5, 21, 21, 20.5, 20.3, 20.5)))])
        for (name, _, n), places in zip(self.names, self.at):
            p, w, g = [], [], []
            for part, x, *k in places:
                if part == 'trunk':
                    f = col[i]; i += 1
                elif part == 'tail':                        # how the vertebra has turned since the animal stood
                    f = tail[k[0]]; x = np.linalg.solve(self.back[k[0]], [*x, 1])[:3]
                else:
                    f = m[key(part, n)]
                p.append(B.put(f, x[None])[0]); w.append(part); g.append(f[:, :3])
            line = muscles.path(p, STATIONS); L.append(line)
            if self.first is None:                      # which place turns which station: by the way along the strand
                k = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; self.share.append(np.stack([np.interp(np.linspace(0, 1, STATIONS), k/k[-1], e) for e in np.eye(len(p))], 1))
            T.append(np.einsum('si,ijk->sijk', self.share[len(T)], g))
            if self.first is not None:
                continue
            # Away from the bone the muscle lies on: for the legs their own axes, for all else the middle of the trunk or of the head.
            legs = {'arm': (0, 1, 'foreL'), 'ulna': (1, 2, 'foreL'), 'radius': (1, 2, 'foreL'), 'hand': (1, 2, 'foreL'), 'thigh': (0, 1, 'hindL'), 'patella': (0, 1, 'hindL'), 'shin': (1, 2, 'hindL'), 'foot': (1, 2, 'hindL')}
            limb = [q for q in w if q in legs]
            if len(limb) >= len(w)/2:
                a, c, k = legs[max(limb, key=limb.count)]; j = b.legs[k[:4]+n].joints; j = j[1:] if k == 'foreL' else j; o = seen_from(line, j[a], j[c])
            elif w[0] == 'head' and w[-1] == 'jaw':
                o = B.unit(line-B.put(m['head',], he(.5, .8, 0)[1][None]))
            else:
                d, near_ = cKDTree(mid).query(line); o = B.unit(line-mid[near_])
            if w.count('tail') >= len(w)/2:
                c = np.array([f[:, 3] for f in self.s.tail(b)]); c = np.vstack([c[:1]+(c[:1]-c[1:2])*6, c]); c = muscles.path(c, 200); o = B.unit(line-c[cKDTree(c).query(line)[1]])
            O.append(o)
        L = np.array(L)
        if self.first is not None:
            return self.carried(L, T)
        O = np.array(O)
        if self.pairs:
            a, c = (np.array([p[i] for p in self.pairs]) for i in (0, 1)); t = np.array([p[2] for p in self.pairs])[:, None, None]
            o = O[a]*(1-t)+O[c]*t; L, O = np.concatenate([L, L[a]*(1-t)+L[c]*t]), np.concatenate([O, o/np.linalg.norm(o, axis=2, keepdims=True)])
        return L, O, T

    def carried(self, L, T):
        """The same lines in a pose, and the way outwards as the bones have turned it."""
        u, d = self.first; M = np.array([np.einsum('sijk,silk->sjl', x, y) for x, y in zip(T, self.sole)])
        if self.pairs:
            a, c = (np.array([p[i] for p in self.pairs]) for i in (0, 1)); t = np.array([p[2] for p in self.pairs])[:, None, None]
            L = np.concatenate([L, L[a]*(1-t)+L[c]*t]); M = np.concatenate([M, M[a]*(1-t[..., None])+M[c]*t[..., None]])
        unit = lambda x: x/np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
        d, u, e = unit(np.einsum('nsij,nsj->nsi', M, d)), np.einsum('nsij,nsj->nsi', M, u), unit(np.gradient(L, axis=1))
        # The smallest turn that brings the direction the bones give onto the one the strand has.
        x = np.cross(d, e); k = 1/np.maximum(1+(d*e).sum(-1, keepdims=True), .05); return L, unit(u*(d*e).sum(-1, keepdims=True)+np.cross(x, u)+x*(x*u).sum(-1, keepdims=True)*k), None

    def settled(self, line, out, skin, laid):
        """Way in or out by which a line that runs too near to the skin, or through a bone, is moved in the standing animal."""
        u, _ = self.axes(line, out); v, q = skin; n = mesh.normals(v, q)[0]; ts = cKDTree(v); bv, bq = B.joined(laid); bn = mesh.normals(bv, bq)[0]; tb = cKDTree(bv); off = np.zeros(line.shape[:2])
        fade = np.clip(np.minimum(np.arange(STATIONS), np.arange(STATIONS)[::-1])/3, 0, 1)
        for _ in range(8):
            p = (line+off[..., None]*u).reshape(-1, 3); d, k = tb.query(p, distance_upper_bound=1.); hit = np.isfinite(d); up = np.zeros(len(p)); up[hit] = np.clip(.15-np.einsum('ij,ij->i', p[hit]-bv[k[hit]], bn[k[hit]]), 0, .6)
            d, k = ts.query(p); down = np.clip(np.einsum('ij,ij->i', p-v[k], n[k])+FAT+.16, 0, .6)
            off += .7*((up-down).reshape(off.shape))*fade
            for _ in range(2):
                off[:, 1:-1] = (off[:, 2:]+2*off[:, 1:-1]+off[:, :-2])/4
        return np.clip(off, -1., 1.)

    @staticmethod
    def axes(line, out):
        d = np.gradient(line, axis=1); d = B.unit(d.reshape(-1, 3)).reshape(d.shape); u = out-d*np.einsum('ijk,ijk->ij', out, d)[..., None]
        for _ in range(6):
            u[:, 1:-1] = (u[:, 2:]+2*u[:, 1:-1]+u[:, :-2])/4
        u = u-d*np.einsum('ijk,ijk->ij', u, d)[..., None]; u = B.unit(u.reshape(-1, 3)).reshape(u.shape); return u, np.cross(d, u)

    def sculpted(self, line, out, skin, laid):
        """Radii (strands, stations, around) in the standing animal."""
        u, w = self.axes(line, out); a = np.linspace(0, 2*np.pi, AROUND, endpoint=False); go = u[:, :, None]*np.cos(a)[None, None, :, None]+w[:, :, None]*np.sin(a)[None, None, :, None]
        s = np.linspace(0, 1, STATIONS); cap = np.zeros((len(line), STATIONS, AROUND)); size = np.zeros((len(line), STATIONS))
        for j, (grams, flat, (b0, b1)) in enumerate(self.cap):
            x = np.clip((s-b0)/(b1-b0), 0, 1); r = np.sin(np.pi*np.clip(.06+.88*x, 0, 1))**.6; r = np.where((s < b0) | (s > b1), 0, r)
            flat = flat if self.names[j][0] not in SHEETS else min(flat*2.2, .8)          # one strand of a sheet is less broad than the sheet
            wide = np.sqrt(grams*muscles.SCALE/1.06/((r**2).mean()*self.long[j])/np.pi/flat)
            x, y = np.maximum(wide*flat*r, .11), np.maximum(wide*r, .13)
            if self.names[j][0] in SHEETS or self.names[j][0] in WALL:       # no gaps between the strands of a sheet
                own = [i for i, k in enumerate(self.names) if k[0] == self.names[j][0] and k[2] == self.names[j][2] and i != j]
                y = np.maximum(y, .62*np.minimum(np.linalg.norm(line[own]-line[j], axis=2).min(0), 1.6))
            cap[j] = 1.5/np.sqrt((np.cos(a)[None]/x[:, None])**2+(np.sin(a)[None]/y[:, None])**2); size[j] = np.sqrt(x*y)
        v, q = skin; n = mesh.normals(v, q)[0]; ts = cKDTree(v)
        bv, bq = B.joined(laid); bn = mesh.normals(bv, bq)[0]; tb = cKDTree(bv)
        pts = line.reshape(-1, 3); own = np.repeat(np.arange(len(line)), STATIONS); tl = cKDTree(pts); weigh = size.reshape(-1)
        best = np.zeros_like(cap); going = np.ones(cap.shape, bool)
        for t in np.linspace(.08, 1, 16):
            i = np.argwhere(going); p = line[i[:, 0], i[:, 1]]+go[going]*(cap[going]*t)[:, None]
            d, k = ts.query(p); ok = np.einsum('ij,ij->i', p-v[k], n[k]) < -FAT
            d, k = tb.query(p, distance_upper_bound=1.); hit = np.isfinite(d); ok[hit] &= np.einsum('ij,ij->i', p[hit]-bv[k[hit]], bn[k[hit]]) > .02
            d, k = tl.query(p, k=24); mine = own[k] == i[:, 0][:, None]; e = d/weigh[k]
            ok &= np.where(mine, e, 9e9).min(1) <= np.where(mine, 9e9, e).min(1)*1.02
            best[tuple(i[ok].T)] = (cap[going]*t)[ok]; going[tuple(i[~ok].T)] = False
        best = np.maximum(best, np.minimum(cap, .07)); knee = [any(p[0] == 'patella' for p in x) for x in self.at]+[False]*len(self.pairs); best[knee] = np.maximum(best[knee], .15)      # the strong tendon that carries the kneecap; the skin is too tight there still
        for _ in range(3):                              # without steps from one ring to the next
            best = (best+(np.roll(best, 1, 2)+np.roll(best, -1, 2))/2)/2; best[:, 1:-1] = (best[:, 2:]+2*best[:, 1:-1]+best[:, :-2])/4
        return best

    def lay(self, b, jaw=0.):
        """Rings (strands, stations, around, 3) of a pose."""
        line, out, _ = self.lines(b, jaw); u, w = self.axes(line, out); a = np.linspace(0, 2*np.pi, AROUND, endpoint=False)
        k = np.sqrt(self.long/np.linalg.norm(np.diff(line, axis=1), axis=2).sum(1))[:, None, None]; r = self.r*k; o = self.off*k
        return (line+o[..., :1]*u+o[..., 1:]*w)[:, :, None]+r[..., None]*(u[:, :, None]*np.cos(a)[None, None, :, None]+w[:, :, None]*np.sin(a)[None, None, :, None])

    def under(self, rings, skin):
        """The rings of a pose as they lie under its skin, (points, faces). Skin is drawn tight over a bent limb and presses on what lies below: a muscle slides inwards there, all along its strand but for the ends, which are fixed to the bone,
        and where that is not enough it is pressed flat and grows as much on its free sides, so that every cross-section keeps its area. The wall of the belly comes out with the belly where that sinks (`Flesh.sagged` in rig.py):
        it lies no deeper below the skin than in the standing animal. The skin itself is not changed. Only what lies outside the whole body moves: flesh in a fold, as of a thigh against the belly, stays."""
        from laid import Hull
        v, q = skin; n = mesh.normals(v, q)[0]; tree = cKDTree(v); R = rings.copy(); inside = np.zeros(rings.shape[:3], bool); fade = np.clip(np.minimum(np.arange(STATIONS), np.arange(STATIONS)[::-1])/4, 0, 1)[None, :, None]
        self.hull = getattr(self, 'hull', None) or Hull(self.skin.astype(float), q); self.hull.set(v); even = lambda x: (x[:, 2:]+2*x[:, 1:-1]+x[:, :-2])/4

        def bare(least=0.):
            """Which points stand out, or lie less than `least` below the skin, and the way from every one to the place on the skin next to it."""
            p = R.reshape(-1, 3); k = tree.query(p)[1]; h = np.einsum('ij,ij->i', p-v[k], n[k]).reshape(inside.shape); far = (h > 0) & ~inside; far[far] = self.hull.outside(R[far])
            inside[(h > 0) & ~far] = True; return far | ((h > -least) & (h <= 0)), (v[k]-least*n[k]-p).reshape(R.shape)          # what was found inside of a fold is not asked for again
        i = np.flatnonzero([x[0] in BELLY for x in self.names]); c = rings[i].mean(2)
        if not hasattr(self, 'depth'):
            self.depth = cKDTree(self.skin).query(self.lay(P.standing())[i].mean(2))[0]
        for _ in range(3):                              # as one sheet: what one strand needs its neighbours do too
            d, k = tree.query(c); go = ((v[k]-c)*np.clip(1-(self.depth+.2)/np.maximum(d, 1e-6), 0, 1)[..., None]).reshape(-1, 3); x = c.reshape(-1, 3); w = np.exp(-((x[:, None]-x[None])**2).sum(2)/SHEET**2)
            go = (w@go/w.sum(1)[:, None]).reshape(c.shape)*fade; c = c+go; R[i] += go[:, :, None]
        for _ in range(3):
            out, way = bare(); way = np.where(out[..., None], way, 0); most = np.linalg.norm(way, axis=3).argmax(2); slide = np.take_along_axis(way, most[..., None, None], 2)[:, :, 0]*SLIDE
            for _ in range(4):
                slide[:, 1:-1] = even(slide)
            R += (slide*fade)[:, :, None]
        want = areas(rings); inside[:] = False
        for turn in range(PRESSED):
            inside &= turn < PRESSED-1; out, way = bare(UNDER); R += np.where(out[..., None], way, 0)
            if turn < PRESSED-1:
                free = out.any(2, keepdims=True) & ~(out | np.roll(out, 1, 2) | np.roll(out, -1, 2)); grow = np.clip(want/np.maximum(areas(R), 1e-6), 1, 1.8)**.75; c = R.mean(2, keepdims=True); R = np.where(free[..., None], c+(R-c)*grow[..., None, None], R)
                near = out.any(2); near = near | np.roll(near, 1, 1) | np.roll(near, -1, 1); R[:, 1:-1] = np.where(near[:, 1:-1, None, None], even(R), R[:, 1:-1])
        return R

    def net(self, rings):
        """One net of all strands, and for every point its colour."""
        n, s, a = rings.shape[:3]; i = np.arange(n*s*a).reshape(n, s, a); q = np.stack([i[:, :-1], np.roll(i, -1, 2)[:, :-1], np.roll(i, -1, 2)[:, 1:], i[:, 1:]], -1).reshape(-1, 4)
        grain = 1+.07*np.where(np.arange(a) % 2, 1, -1)
        c = np.array([.80, .77, .70])+(np.array([.60, .20, .17])-np.array([.80, .77, .70]))*self.colour[:, :, None, None]
        return rings.reshape(-1, 3), q, np.broadcast_to(c*grain[None, None, :, None], (*rings.shape[:3], 3)).reshape(-1, 3)

    def volume(self, r=None):
        r = self.r if r is None else r; area = .5*np.sin(2*np.pi/AROUND)*(r*np.roll(r, 1, 2)).sum(2); return area.mean(1)*self.long


def areas(rings):
    """Area of every ring, cm2."""
    x = rings-rings.mean(2, keepdims=True); return .5*np.linalg.norm(np.cross(x, np.roll(x, -1, 2)).sum(2), axis=2)


def seen_from(line, a, b):
    d = B.unit(b-a); t = np.clip((line-a)@d, 0, np.linalg.norm(b-a)); return B.unit(line-a-t[:, None]*d)


@lru_cache(None)
def body():
    """Skeleton, muscles and bare skin."""
    import audit
    skin = audit.Bare(); s = B.Skeleton(); return s, Muscles(s, (skin.v.astype(float), skin.q)), skin


def posed(pose, s, m, skin):
    """The net of the bones, the rings of the muscles as the bones carry them and as they lie under the skin, and the skin."""
    import audit_bones as Q
    import motion
    k, _, at = pose.partition('@'); b, l = (Q.large(k) if k in Q.LARGE else motion.CLIPS[k].at(float(at)) if at else motion.STILLS[k]())[:2]
    v, r = np.asarray(skin.lay(b, l, (0, 0, 0)), float), m.lay(b, l.mouth); return B.joined(s.lay(b, l.mouth)), r, m.under(r, (v, skin.q)), v


def measure(names):
    s, m, skin = body()
    for pose in names:
        _, was, now, v = posed(pose, s, m, skin); n = mesh.normals(v, skin.q)[0]; tree = cKDTree(v); m.hull.set(v); print(pose)
        for word, r in (('as the bones carry them', was), ('under the skin', now)):
            p = r.reshape(-1, 3); d, k = tree.query(p); j = np.flatnonzero(np.einsum('ij,ij->i', p-v[k], n[k]) > .02); j = j[m.hull.outside(p[j])]; out = np.zeros(len(p)); out[j] = d[j]; out = out.reshape(r.shape[:3]); far = out.max((1, 2)); i = np.argsort(-far)[:4]
            print(f'  {word:24} {far.max():5.2f} cm, {100*(out > .1).mean():.2f} % of all points  ', ', '.join(f'{m.names[k][0]}.{m.names[k][2]} {far[k]:.2f}' for k in i if far[k] > .02))
        size = areas(now).mean(1)/areas(was).mean(1); print(f'  volume of a strand {size.min():.2f} to {size.max():.2f} of what it was, all together {areas(now).sum()/areas(was).sum():.3f}', flush=True)


def look(out, names, views=('left', 'front', 'top'), px=16, fine=2):
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    import audit_bones as Q
    s, m, skin = body(); rows = []
    for pose in names:
        (v, q), _, rings, _ = posed(pose, s, m, skin); mv, mq, mc = m.net(rings); c = np.vstack([np.tile([.93, .90, .80], (len(v), 1)), mc]); q = np.vstack([q, mq+len(v)]); v = np.vstack([v, mv])
        with ThreadPoolExecutor(3) as pool:
            rows.append(list(pool.map(lambda w: painted(v, q, c, Q.VIEWS[w], px, fine), views)))
    sheet = Image.new('RGB', (max(sum(i.width for i in r) for r in rows), sum(max(i.height for i in r) for r in rows)), (230, 232, 237)); y = 0
    for r in rows:
        h = max(i.height for i in r); x = 0
        for i in r:
            sheet.paste(i, (x, y+h-i.height)); x += i.width
        y += h
    Path(out).parent.mkdir(parents=True, exist_ok=True); sheet.save(out); print(out)


def painted(v, q, c, view, px, fine):
    from PIL import Image
    import audit_bones as Q
    ax = np.array(view, float); px = px*fine; a = v@ax.T[:, :2]; low = a.min(0)-1; size = tuple(int(x) for x in np.ceil((a.max(0)+1-low)*px/fine)*fine)
    on, n = Q.laid_from(v, q, ax, low, px, size, c); light = np.clip(.32+.68*np.clip(n[..., :3]@np.array([.35, .55, .76]), 0, 1), 0, 1)[..., None]
    im = np.where(on[..., None], np.clip(n[..., 3:]*light*1.1, 0, 1), np.array([.90, .91, .93])); return Image.fromarray((255*im).astype('u1')).resize((size[0]//fine, size[1]//fine), Image.LANCZOS)


if __name__ == '__main__':
    measure(sys.argv[2:] or ['stand']) if sys.argv[1] == 'measure' else look(sys.argv[1], sys.argv[2:] or ['stand'])
