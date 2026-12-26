"""Two glances: the animal sits up and tilts its head at what it sees, and, on four feet, looks back over its shoulder.

Read off films of adults. The tilted head: BV1PU4y1b7zE (Bilibili), 10 to 22 s, straight from the front: the line through the eyes leans by 15 to 20 degrees, it goes over in a third to half a second,
stays for one to two seconds, and the head moves over to the side that is lower while neck and chest lean after it.
The look back: BV1qZyZzREGy, 53 to 58 s and 80 to 82 s, and BV1K3AQzmEd1, 0 to 5 s: the face comes round past a right angle against the hips within a second, the neck does most of it, the back bends little,
the head stays level or tips a little to one side, and the ears come forwards as soon as it has found what it looks for.
"""
import numpy as np
import shape                                           # noqa: F401  (finds the drawings)
import poses as P
import sitting as S

soft = S.soft
TILT, BACK = 12., 12.                                   # seconds of the two clips
LEANS = 0., 0., .12, .24, .34, .80, 1.10                # share of the tilt of the head that every bone of the back takes along, from the pelvis to the upper neck
TURNS = -.06, .02, .12, .22, .32, .55, .78              # the same for its turn
NAPE = .4                                               # see `full` of turned()
LOW = -4.                                               # degrees by which the chest is tipped down against the pose of eating, so that no elbow is pulled straight when the chest leans


def watching(tilt=0., head=-8., look=0., lean=0., sway=0.):
    """Sitting on the haunches with both forefeet on the ground, the head tilted, its left side up by `tilt` degrees."""
    return S.seated(head=head, look=look, tilt=tilt, rolls=[tilt*k+lean*(i > 1) for i, k in enumerate(LEANS)], yaws=[look*k for k in TURNS], sway=sway, chest=LOW)


def turned(look=0., head=0., tilt=0., tail=(0., 0.), lift=0., lean=0., up=0., full=0.):
    """On four feet, the head turned `look` degrees to its left, the neck raised by `up` degrees, the fur of the nape standing off by the share `full`: between shoulders and a raised head it would dip. The feet stay where they are."""
    hips = (P.HIND[0][0], lean, P.HIND[0][2]-.12*abs(lean))
    b = P.Body(hips, bends=(0, 0, 0, 0, up*.45, up*.55), head=head, look=look, neck=(-full, 0.), yaws=[look*k for k in TURNS], rolls=[0, 0, 0, 0, 0, .2*tilt, .5*tilt],
               sway=((0, 0), (12, tail[0]), (26, (tail[0]+tail[1])/2), (40, tail[1])), course=((0, 201), (20, 197+lift/2), (40, 193+lift)))
    b.head.R = b.head.R@P.turn(tilt, 'x')
    for k, n in ((1, 'L'), (-1, 'R')):
        for kind, chain, x, a in (('fore', P.FORE, 2., -5), ('hind', P.HIND, 0, 5)):
            j, toe = (chain[3], chain[4]) if kind == 'fore' else (chain[2], chain[4])
            mid = (j+toe)/2*[1, 1, 0]
            q = (mid+P.turn(a, 'z')@(j-mid)-[x, 0, 0])*[1, k, 1]
            b.legs[kind+n] = P.fore(b.chest, k, q, yaw=a) if kind == 'fore' else P.hind(b.pelvis, k, q, yaw=a)
    return b


_at = {}


def _curves(keys):
    """Keys of the slower movements: `t_` of the tilted head, `b_` of the look back."""
    _at['t_tilt'] = keys((0, 0), (1.3, 0), (1.42, -1.5), (1.85, 20), (2.05, 19), (3.5, 20), (3.62, 21), (4.1, -19), (4.3, -18), (5.9, -19), (6.02, -20), (6.5, 22), (6.75, 21), (7.3, 21), (7.6, 26), (8.7, 25), (9.4, 0), (TILT, 0))
    _at['t_head'] = keys((0, 0), (1.3, 0), (1.6, -4), (1.95, 4), (3.6, 3), (3.85, -3), (4.2, 4), (5.95, 3), (6.25, -4), (6.6, 5), (7.3, 5), (7.65, 2), (8.7, 3), (9.4, -3), (10.2, 4), (TILT, 0))
    _at['t_look'] = keys((0, 0), (1.3, 0), (1.9, 5), (3.6, 4), (4.15, -6), (5.9, -5), (6.55, 5), (8.7, 4), (9.5, 0), (TILT, 0))
    _at['t_keen'] = keys((0, .3), (1.0, .4), (1.5, 1), (8.6, 1), (9.6, .3), (TILT, .3))
    _at['t_lick'] = keys((0, 0), (10.12, 0), (10.36, 1), (10.46, .97), (10.70, 0), (TILT, 0))
    _at['t_mouth'] = keys((0, 0), (10.06, 0), (10.22, 8), (10.58, 8), (10.84, 0), (TILT, 0))
    _at['b_look'] = keys((0, 0), (1.45, 0), (1.62, -3), (2.55, 106), (2.8, 109), (6.9, 107), (7.05, 109), (8.05, -4), (8.3, 0), (BACK, 0))
    _at['b_head'] = keys((0, 0), (1.45, 1), (2.0, -7), (2.6, 7), (4.0, 6), (6.9, 6), (7.45, -8), (8.2, 1), (9.2, -3), (10.4, 0), (BACK, 0))
    _at['b_tilt'] = keys((0, 0), (1.6, 0), (2.6, -4), (3.7, -4), (4.15, -13), (6.0, -12), (6.4, -3), (7.0, -3), (8.0, 0), (BACK, 0))
    _at['b_keen'] = keys((0, .1), (1.0, .2), (2.3, .5), (2.7, 1), (6.2, .9), (7.6, .2), (BACK, .1))
    return _at


def tilting(t):
    """12 seconds, end to end: it sees something, tilts its head to one side, to the other and back again, and licks its nose."""
    from motion import blink, flick, held, keys, sniff, wave
    from rig import Face
    t = t % TILT
    at = {k: f(t) for k, f in (_at or _curves(keys)).items() if k[0] == 't'}
    keen = at['t_keen']
    b = watching(at['t_tilt'], at['t_head']+.35*wave(t, TILT/4), at['t_look'], .5*wave(t, TILT/3), 5*wave(t, TILT/2))
    s = blink(t, .55, 1.44, 3.70, 5.15, 6.10, 8.85, 11.1)
    gaze = np.clip(held(t, (.9, 5), (1.9, 0), (3.6, -6), (4.2, 0), (5.95, 5), (6.6, 0), (8.8, 0))-.3*at['t_look'], -12, 12)
    left, right = flick(t, .95, 20)+flick(t, 5.4, 24), flick(t, 2.7, 22)+flick(t, 8.0, 18)+flick(t, 8.3, 14)
    nose = max(sniff(t, 2.2, 3.1), .8*sniff(t, 4.6, 5.5), .7*sniff(t, 7.0, 7.9), .5*float(soft((t-10.16)/.1)*soft((10.8-t)/.15)))
    ears = tuple((2+k, .25+.6*keen, 5*keen) for k in (left, right))
    return b, Face(mouth=at['t_mouth'], lick=at['t_lick'], shut=(s, s), gaze=(gaze, 2*keen), nose=nose, brow=.45+.75*keen, puff=.3*nose, fan=9*keen+3*nose, ears=ears,
                   breath=.12*(1-np.cos(2*np.pi*t*5/TILT))/2), (0, 0, 0)


def glancing(t):
    """12 seconds, end to end: it stands and looks ahead, hears something behind it, looks back over its left shoulder, tilts its head, and turns ahead again."""
    from motion import blink, flick, held, keys, sniff, wave
    from rig import Face
    t = t % BACK
    at = {k: f(t) for k, f in (_at or _curves(keys)).items() if k[0] == 'b'}
    look, keen = at['b_look'], at['b_keen']
    round_ = float(np.clip(look/108, 0, 1))
    b = turned(look, at['b_head']+.4*wave(t, BACK/5), at['b_tilt'], (3.5*wave(t, BACK/3)-6*round_, 9*wave(t, BACK/3, .5)-10*round_), 3*wave(t, BACK, 1), .3*wave(t, BACK)-1.5*round_, up=18*round_, full=NAPE*round_)
    s = blink(t, .5, 1.75, 3.45, 5.3, 7.25, 9.6, 11.2)
    # The eyes lead the head on its way there and back and look at the camera as long as it stays.
    ahead = 13*float(soft((t-1.42)/.1)*soft((2.55-t)/.3))-13*float(soft((t-6.85)/.1)*soft((8.1-t)/.3))
    gaze = np.clip(held(t, (2.6, 6), (6.8, 0))+ahead, -14, 14)
    # The ear on that side hears it first and turns back.
    heard = 34*float(soft((t-.95)/.14)*soft((2.2-t)/.5))
    left, right = heard+flick(t, 5.0, 22), flick(t, 3.1, 20)+flick(t, 9.0, 24)+flick(t, 9.35, 14)
    nose = max(sniff(t, 2.9, 3.6), .8*sniff(t, 4.4, 5.2), .7*sniff(t, 8.7, 9.5))
    return b, Face(shut=(s, s), gaze=(gaze, 2*keen), nose=nose, brow=.45+.75*keen, puff=.3*nose, fan=8*keen+3*nose, ears=tuple((k, .1+.7*keen, 4*keen) for k in (left, right)),
                   breath=.13*(1-np.cos(2*np.pi*t*5/BACK))/2), (0, 0, 0)


if __name__ == '__main__':
    np.set_printoptions(precision=1, suppress=True)
    for clip, long in ((tilting, TILT), (glancing, BACK)):
        for t in np.arange(0, long, .5):
            b, look, _ = clip(t)
            print(f'{clip.__name__} {t:5.2f}', 'head', b.head.new, 'chest', b.chest(P.SPINE[5]), 'stretch', *(round(b.legs[k].stretch, 2) for k in ('foreL', 'foreR', 'hindL', 'hindR')))
