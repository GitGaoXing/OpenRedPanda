"""How an ear stands and moves. The lines in lines.json, and the skin of the 3D model built from them, have both ears raised.

At rest an ear stands lower, farther out and turned a little forward: `settled`. From there it has three ways to go: turned outwards, raised or lowered, tip forwards (`swung`). The white lock
below it is a part of the ear and goes with it. Points are counted from HEAD; `side` is 1 for the left ear, -1 for the right one."""
import numpy as np
from scipy.spatial.transform import Rotation as T

ROOT = np.array([8., 5., -.3])                                          # the middle of the root of the raised ear
SETTLE = np.radians([-9., 4., -11.]), np.array([.30, 1.02, -.84])       # from the raised ear to the one at rest: a turn (axis times angle) and a way, one for 21 ears of Beiguo
CORNER = np.array([8.8, 4.2, .4])                                       # front of the root beside the crown: the ear swings round it and the fur of the forehead stays where it is
PARTS = 'ear_band', 'ear_tuft', 'ear_front', 'ear_tip', 'ear_lock', 'ear_root'
down = 0.                                                               # how much lower the ears of the present drawing stand than the raised ones


def settled(side, much):
    """An ear on its way from its raised place (0) to its place at rest (1). The scalp round it goes along."""
    turn, m = T.from_rotvec(much*SETTLE[0]), np.array([1, side, 1])
    return lambda p: (turn.apply(np.asarray(p, float)*m-ROOT)+ROOT+much*SETTLE[1])*m


def swung(side, out=0., up=0., fore=0.):
    """What the ear alone does from there. `out`: turned outwards, degrees. `up`: 1 raised, 0 at rest, -1 hanging outwards. `fore`: tip forwards, degrees. A turned ear rises a little, as
    Beiguo's does."""
    more, m = max(-up, 0.), np.array([1, side, 1])
    turn = T.from_rotvec([np.radians(.40*max(out, 0)-28*more), 0, 0])*T.from_rotvec([0, np.radians(fore), 0])*T.from_rotvec([0, 0, np.radians(out)])
    o = settled(1, min(1-up, 1.))(CORNER)
    return lambda p: (turn.apply(np.asarray(p, float)*m-o)+o+more*np.array([0, .15, -.45]))*m


def moved(side, out=0., up=0., fore=0.):
    a, b = settled(side, min(1-up, 1.)), swung(side, out, up, fore)
    return lambda p: b(a(p))


raised = {}


def place(out=0., up=0., fore=0.):
    """Puts the ears of the drawings, which panda.py reads raised, into another place. The skin round an ear goes along: the ear stays rooted on the head, and the black fur behind it follows
    less and less with its distance from the ear."""
    global down
    import panda as A
    if not raised:
        raised.update({k: A.LINES[k]-A.HEAD for k in (*PARTS, 'ear_black')})
    step = lambda x: np.clip(x, 0, 1)**2*(3-2*np.clip(x, 0, 1))
    go, rest = moved(1, out, up, fore), settled(1, min(1-up, 1.))
    new = {k: go(raised[k]) for k in PARTS}
    root, was = rest(raised['ear_root']), raised['ear_root']
    wide = lambda p: np.array([A.side_of(A.SKULL, x, z) for x, _, z in p])
    root[:, 1] = wide(root)+was[:, 1]-wide(was)
    new['ear_root'] = root
    new['ear_front'][:, 1] -= .5*min(1-up, 1.)*np.linspace(0, 1, len(new['ear_front']))         # the brown fur in front of the ear stays on the head at its lower end
    black, ear = raised['ear_black'], np.vstack([raised[k] for k in PARTS])
    near = np.linalg.norm(black[:, None, [0, 2]]-ear[None][:, :, [0, 2]], axis=2).min(1)
    new['ear_black'] = black+step(1-near/6.)[:, None]*((rest if out else go)(black)-black)
    A.LINES.update({k: v+A.HEAD for k, v in new.items()})
    down = -SETTLE[1][2]*min(1-up, 1.)
