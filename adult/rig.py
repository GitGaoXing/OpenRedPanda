"""Moves the animal. The bones and poses are those of the turnaround drawings (poses.py); the skin follows them by weights, the hair follows the skin at its root.

A pose is a `Body` of poses.py plus a `Face`: how far the mouth is open, the lids shut, the ears turned and the chest filled.
"""
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import shape as S
import mesh
import poses as P
import face as F
from shape import A, H, M, SIZE, back, own, step, unit

HERE = Path(__file__).resolve().parent
KINDS = 'foreL', 'foreR', 'hindL', 'hindR'
TAILS = 18                                              # frames along the tail
BLUR = dict(fore=((17.6, 9.6, 2.6), (6, 5, 2.6)), hind=((19.5, 10.4, 4.0), (7, 6, 3)))        # as in poses.py: heights at which one bone hands over to the next, and over what length


def along(p):
    """How far round the lips a point lies, by its direction from the middle of the mouth: 0 in the corner, 1 in front."""
    global _WAY
    way = lambda q: np.arctan2(np.abs(q[:, 1]), q[:, 0]-9.)
    if _WAY is None:
        r = M.rim(); r = r[len(r)//2:]
        _WAY = np.maximum.accumulate(way(r)), np.minimum.accumulate(np.clip((r[:, 0]-M.CORNER[0])/(M.FRONT-M.CORNER[0]), 0, 1))
    return np.interp(way(p), *_WAY)


_WAY = None


def follow(p, angle, below=True):
    """Where the skin of the face goes when the mouth opens: the drawn head (mouth.follow), and two things photographs of an open mouth add to it. The gap is
    a wedge that starts narrow at the corners until the mouth is wide open, and the chin below the lip keeps its full pad of fur."""
    q = M.follow(p, angle, below)
    if not below or not angle:
        return q
    k, x, up = angle/M.FULL, p[:, 0], M.above(p)
    on = step((x-11.2)/1.2)*step((1.5+up)/1.)
    on = on*step((-up-.25)/.9)                          # the pad below the lip, not the lip: seen from the front the open lower lip narrows all the way down and is round at the bottom
    q[:, 1] *= (1+.04*k*on)/(1-.24*k*on)
    t = along(p)
    shut = 1-np.maximum(t, 1e-6)**(PART[0]*np.clip(1-k, 0, 1)**PART[1])
    q[:, 1] *= 1-.10*k*np.exp(-((t-.45)/.28)**2)*(1-step(-up/1.2))                 # and the sides of the lip run in towards the front
    q += M.turn(np.array([[.32, 0, -.10]]), angle, np.zeros(3))*(k*step((x-12.)/1.)*step((-up-.12)/.5))[:, None]          # the front of the chin stays blunt
    # The skin under the chin is loose and goes along with the lip: the band of white below it keeps its shape and runs out to the corners, as in the shut mouth.
    y = np.abs(p[:, 1])
    under = step((-up-.10)/.3)*k
    on = np.interp(x, *SLIP[:2])*np.interp(y, (0, .5, 1.), (.5, .8, 1))
    lift = np.interp(x+on, *SLIP[3:])-np.interp(x, *SLIP[3:])
    q += M.turn(np.c_[on, 0*on, lift], angle, np.zeros(3))*under[:, None]
    q[:, 1] += np.sign(p[:, 1])*under*np.interp(x, SLIP[0], SLIP[2])*np.interp(y/np.interp(x, *EDGE), (0, 1, 1.7), (0, 1, .1))
    shut = shut*(1-step(-up/1.3))*step((x-M.CORNER[0]+.5)/.5)
    edge = p-np.c_[0*up, 0*up, up]
    return q+(M.follow(edge, angle, False)+np.c_[0*up, 0*up, up]-q)*shut[:, None]


# How far (cm) that skin slips over the jaw in the wide open mouth, by the place x along the shut jaw: forwards, and outwards at the edge of the white; and the under side of the jaw (x, z) it slips on.
SLIP = (4, 7, 9, 10, 10.5, 11, 11.5, 12, 12.5, 13.1), (0, .6, .95, 1., .9, .75, .55, .4, .2, 0), (0, .3, .55, .55, .37, .24, .17, .14, .14, 0), M.A.JAW[:, 0], M.A.JAW[:, 2]
EDGE = (10, 10.5, 11, 11.5, 12, 12.5, 12.92, 13.1), (1.9, 1.72, 1.48, 1.22, .92, .58, .3, .3)
PART = 1.3, .8                                          # in a mouth that just opens the gap grows from the corner to the front with this power of the way, and how fast that ends


@dataclass
class Face:
    mouth: float = 0.                                   # degrees
    tongue: float = 0.
    shut: tuple = (0., 0.)                              # lids, left and right, 0 to 1
    ears: tuple = ((0., 0.), (0., 0.))                  # each ear: turned outwards, laid back, degrees
    breath: float = 0.                                  # centimetres the ribs move out
    gaze: tuple = (0., 0.)                              # eyes to the animal's left and up, degrees
    nose: float = 0.                                    # tip of the nose lifted, 0 to 1
    brow: float = 0.                                    # brows raised, up to 1, or drawn down, to -1
    puff: float = 0.                                    # whisker pads pushed up and out, 0 to 1
    fan: float = 0.                                     # whiskers swung forwards, degrees
    lick: float = 0.                                    # tip of the tongue from the lips, 0, up over the nose, 1


def tail_frames(b):
    """Frames along the tail of a pose, and where they stand along it."""
    s, line = b.way, b.tail_line
    d = unit(np.gradient(line, axis=0))
    flat = unit(np.c_[-d[:, 1], d[:, 0], 0*s])
    flat = flat*np.where(flat[:, 1:2] < 0, -1, 1)
    # The tail turns about its own axis with the pelvis, less towards its tip.
    at = np.linspace(0, s[-1]*.97, TAILS)
    i = np.abs(s[:, None]-at).argmin(0)
    return at, line[i], np.stack([d[i], flat[i], np.cross(d[i], flat[i])], 2)          # columns are the axes


def matrices(b, rest):
    """All bones of a pose as (n, 3, 4). `rest` is the standing pose of the size table."""
    out = [np.c_[f.R, f.new-f.R@f.old] for f in b.back[1:]]+[np.c_[b.head.R, b.head.new-b.head.R@b.head.old]]
    for k in KINDS:
        g = b.legs[k]
        first = g.frames[0]
        if k[:4] == 'fore':                             # the skin over the shoulder blade takes part of its movement, as in poses.fore
            m = np.array([1, 1 if k[4] == 'L' else -1, 1.])
            sho = P.FORE[1]*m
            q = b.chest.R.T@first.R
            blade = np.degrees(np.arctan2(q[2, 0], q[0, 0]))
            rise = (g.joints[1]-b.chest(sho))@b.chest.R
            first = P.Frame(sho, b.chest(sho)+b.chest.R@(rise*[1, 1, .3 if rise[2] > 0 else 1]), b.chest.R@P.turn(blade/2))
        out += [np.c_[f.R, f.new-f.R@f.old] for f in (first, *g.frames[1:], g.toes)]
    _, p0, R0 = tail_frames(rest)
    _, p1, R1 = tail_frames(b)
    for a, b_, U, V in zip(p0, p1, R0, R1):
        R = V@U.T
        out.append(np.c_[R, b_-R@a])
    return np.array(out)


def ear_turn(side, turn, lay=0.):
    """How an ear moves, for points counted from HEAD: as on the expression sheet. It never tips over backwards; an ear laid back is one turned farther."""
    return F.spin(side, turn+.8*lay)


def halfway(A, B, at):
    """A bone that has made half of the turn from A to B, about the joint that stands at `at` in the standing pose."""
    R = A[:, :3].T@B[:, :3]
    c = np.clip((np.trace(R)-1)/2, -1, 1)
    axis = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])
    if c > .99999 or np.linalg.norm(axis) < 1e-6:
        H = A[:, :3]
    else:
        x, y, z = axis/np.linalg.norm(axis)
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        t = np.arccos(c)/2
        H = A[:, :3]@(np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K)
    o = ((A[:, :3]+B[:, :3])@at+A[:, 3]+B[:, 3])/2
    return np.c_[H, o-H@at].astype('f')


LEVEL = float(unit(P.FORE[3]-P.FORE[2])[0])            # share of the forearm's direction that points along the foot when standing
DAMP = .05
OUT = .30                                               # share of the upper arm's direction that points away from the ribs from which on an arm counts as raised
FULL = 1.9                                              # centimetres by which the throat then stands out between jaw and chest
BOW = 25, 60                                            # degrees between chest and head from which on the throat is laid anew, and at which it is wholly so
HELPED = (1, 2, 2), (2, 3, 3)                           # helper bones of a foreleg: between upper arm and forearm at the elbow, between forearm and hand at the wrist; the last number is the joint in poses.FORE


def helped(w):
    """The shares with those of the helper bones behind them. Where two neighbours a and b share a point as a+b=1, the helper takes 2ab and they keep a*a and b*b."""
    more = np.zeros((len(w), 4), 'f')
    w = w.copy()
    for j in (0, 1):
        for i, (a, b, _) in enumerate(HELPED):
            a, b = 8+5*j+a, 8+5*j+b
            m = w[:, a]+w[:, b]+1e-9
            h = 2*w[:, a]*w[:, b]/m
            more[:, 2*j+i] = h
            w[:, a] -= h/2; w[:, b] -= h/2
    return np.c_[w, more]


def helpers(T):
    out = []
    for j, side in enumerate((1, -1)):
        for a, b, joint in HELPED:
            out.append(halfway(T[8+5*j+a], T[8+5*j+b], P.FORE[joint]*[1, side, 1]))
    return np.array(out)


def blend(w, T):
    """What every point does: bones and helper bones by their shares."""
    T = np.concatenate([T, helpers(T)])
    return (w@T.reshape(len(T), -1).astype('f')).reshape(-1, 3, 4)


class Flesh:
    """Keeps joints round. Weights alone let the inner side of a bent joint collapse; here, on a coarse copy of the skin, small forms are put back on the smoothed pose
    and the skin is held outside the balls that poses.py lays into every leg. What that adds is a smooth field, read back by the fine skin."""
    STEP, TIMES = .45, 26

    def __init__(self, rig):
        v, q = mesh.build(self.STEP, self.STEP)
        n, _ = mesh.normals(v, q)
        gap, i = cKDTree(np.hstack([rig.v, .5*rig.n])).query(np.hstack([v, .5*n]), workers=8)
        self.v, self.q, self.w, self.n = v.astype('f'), q, helped(rig.w)[i], n
        a, b = q.ravel(), np.roll(q, -1, 1).ravel()
        g = coo_matrix((np.ones(2*len(a), 'f'), (np.r_[a, b], np.r_[b, a])), (len(v), len(v))).tocsr()
        self.g = diags(1/np.maximum(np.asarray(g.sum(1)).ravel(), 1)).astype('f')@g
        self.delta = self.v-self.smooth(self.v, self.TIMES)
        gap, self.i = cKDTree(np.hstack([v, .5*n])).query(np.hstack([rig.v, .5*rig.n]), k=4, workers=8)
        w = 1/(gap+.05)**2
        self.much = (w/w.sum(1)[:, None]).astype('f')
        self.free = 1-self.w[:, 7]                       # the head keeps its form
        self.free *= 1-step((1.6-v[:, 2])/1.)
        self.balls = {k: rig.skin.leg_fur(P.LEGS[k][0][:, 2], k) for k in ('fore', 'hind')}
        self.n_ = n
        self._raised()

    def smooth(self, x, times):
        for _ in range(times):
            x = .5*x+.5*(self.g@x)
        return x

    @staticmethod
    def straight(b, k):
        """How far a hand is in line with its forearm: 0 with the sole flat on the ground, 1 raised as in poses.threat."""
        g = b.legs[k]
        d = unit(g.joints[3]-g.joints[2])
        return float(step(np.clip((d@g.frames[3].R[:, 0]-LEVEL)/(1-LEVEL)/.72, 0, 1)))

    @staticmethod
    def lifted(b, k):
        """How far an arm is raised: 0 as long as the elbow stays beside the ribs or open."""
        g = b.legs[k]
        out = abs(float(unit(g.joints[2]-g.joints[1])@b.chest.R[:, 1]))
        return float(step(np.clip((out-.12)/(OUT-.12), 0, 1))*step(np.clip((120-g.angles['elbow'])/45, 0, 1)))

    def _raised(self):
        """Two places of a raised arm where the skin is laid, in every pose anew, as the smoothest surface that joins its surroundings.
        `web`: from the ribs to the elbow. The upper arm lies within the skin of the chest and the limb leaves the body at the elbow; bones alone pull a cape over the chest,
        open a gap behind the upper arm and turn the bend of the elbow inside out. Trunk, forearm and the point of the elbow stay.
        `heel`: the heel of the hand. On the ground the sole ends behind in an edge at right angles to the forearm; in line with it the weights push that edge into the forearm and the skin folds over.
        The system of equations is the same in every pose, so it is factored once."""
        v = self.v
        y, one = np.abs(v[:, 1]), np.ones(len(v))
        arm = self.w[:, 8:18].sum(1)+self.w[:, 46:50].sum(1)
        point = np.linalg.norm(v*np.c_[one, np.sign(v[:, 1]), one]-(P.FORE[2]+[-2.2, .6, 0]), axis=1)
        L = (diags(one)-self.g).tocsr().astype(float)
        near = ((L != 0).astype(float)+diags(one)).tocsr()

        def surface(free, hold, B):
            k = free > 0
            for _ in range(3):
                k = near@k.astype(float) > 0
            i, rest = np.flatnonzero(k), np.flatnonzero(~k)
            M, out = B[i][:, i], B[i][:, rest]
            keep = diags((1-free[i])**2*20+hold[i])
            solve, share = splu((M.T@M+keep).tocsc()).solve, step(free[i]/.05)[:, None]
            return i, lambda x: (solve(keep@x[i].astype(float)-M.T@(out@x[rest]))-x[i])*share
        self.web = surface(step((v[:, 2]-6.5)/1.5)*step((22-v[:, 2])/3)*step((v[:, 0]-25)/3)*step((44-v[:, 0])/3)*step((y-.6)/1.5)*(self.w[:, 7] < .3), 1e-6+.003*step(1-(point-1.2)/1.8), L)
        self.heel = surface(step((39.2-v[:, 0])/1.6)*step((8-v[:, 2])/1.6)*(arm > .5)*(y > .5), 1e-6*one, (L@L).tocsr())

        self.dewlap = (step((v[:, 0]-39)/6)*step((52-v[:, 0])/6)*step((8-y)/6)*step((20.5-v[:, 2])/3)*step((.35-self.n_[:, 2])/.3)*step((.55-arm)/.4))[:, None]        # loose skin and thick fur under the chin
        self.throat = surface(step((v[:, 0]-33)/4)*step((52.5-v[:, 0])/2.5)*step((20.5-v[:, 2])/3)*step((.55-arm)/.4)*step((.35-self.n_[:, 2])/.3), 1e-6*one, L)

    @staticmethod
    def bowed(b):
        """How far the head is bent down against the chest: 0 on four feet, 1 upright with the eyes on the enemy."""
        a, c = b.head.R[:, 0], b.chest.R[:, 0]
        return float(step(np.clip((np.degrees(np.arccos(np.clip(a@c, -1, 1)))-BOW[0])/(BOW[1]-BOW[0]), 0, 1)))

    def lay(self, x, left, right, surface):
        if left or right:
            i, form = surface
            x[i] += form(x)*np.where(self.v[i, 1:2] > 0, left, right)
        return x

    def shape(self, b, T):
        """The coarse skin in a pose, and the turn of every point."""
        G = blend(self.w, T)
        p = np.einsum('ijk,ik->ij', G[:, :, :3], self.v)+G[:, :, 3]
        U, _, V = np.linalg.svd(G[:, :, :3])
        new = self.smooth(p, self.TIMES)+np.einsum('ijk,ik->ij', U@V, self.delta)
        new = p+(new-p)*self.free[:, None]
        up = [self.lifted(b, k) for k in KINDS[:2]]
        new = self.lay(new, *up, self.web)
        bow = self.bowed(b)
        if bow:
            new = self.lay(new, bow, bow, self.throat)
            new = new+self.smooth(FULL*bow*self.dewlap*unit(-.6*b.head.R[:, 2]-b.chest.R[:, 2]), 10)
        for j, k in enumerate(KINDS):
            f = b.legs[k].solid[0]
            r = (np.minimum(f.a, f.b)-self.balls[k[:4]])*.97
            on = r > .5
            share = self.w[:, 8+5*j+1:8+5*j+4].sum(1)+(self.w[:, 46+2*j:48+2*j].sum(1) if j < 2 else 0)
            i = np.flatnonzero(share > .05)
            d = new[i][:, None]-f.c[on][None]
            gap = np.linalg.norm(d, axis=2)
            e = gap-r[on][None]
            w = np.exp(-np.clip(e+3, 0, 20)/.35)
            m = e.min(1)
            go = np.einsum('ij,ijk->ik', w, d/gap[..., None])
            go /= np.linalg.norm(go, axis=1)[:, None]+1e-6
            if j < 2 and up[j]:                             # a skin laid through the middle of the arm has no side of its own there: it swells the way it faces
                go = unit(go*(1-up[j])+np.einsum('ijk,ik->ij', (U@V)[i], self.n[i])*up[j])
            push = np.zeros_like(new)
            push[i] = np.maximum(-m, 0)[:, None]*go*step(share[i]/.5)[:, None]
            new = new+self.smooth(push, 3+int(9*up[j]) if j < 2 else 3)            # a raised arm: wider, so that the flesh of the elbow swells and does not fold
        new = self.lay(new, self.straight(b, KINDS[0]), self.straight(b, KINDS[1]), self.heel)
        return new, U@V

    def __call__(self, b, T):
        G = blend(self.w, T)
        p = np.einsum('ijk,ik->ij', G[:, :, :3], self.v)+G[:, :, 3]
        return np.einsum('ij,ijk->ik', self.much, (self.shape(b, T)[0]-p)[self.i])


class Rig:
    def __init__(self, skin, coat, v, q, n, kept=None):
        self.skin, self.coat, self.v, self.q, self.n = skin, coat, v, q, n
        self.rest = P.standing()
        text = b''.join((HERE/f).read_bytes() for f in ('rig.py', 'shape.py', 'mesh.py'))+(S.DRAWINGS/'poses.py').read_bytes()+str(len(v)).encode()
        path = HERE/'out'/f'weights_{len(v)}_{hashlib.sha1(text).hexdigest()[:8]}.npy'
        if path.exists():
            self.w = np.load(path)
        else:
            self.w = self._weights()
            path.parent.mkdir(exist_ok=True)
            for old in path.parent.glob(f'weights_{len(v)}_*.npy'):
                old.unlink()
            np.save(path, self.w)
        self.flesh = Flesh(self)
        self.led = helped(self.w)                       # the shares of bones and helper bones
        self.h = own(v)
        self.up = coat.up                               # height above the line of the mouth, 9 away from it
        x, y = self.h[:, 0], np.abs(self.h[:, 1])
        self.jaws = np.flatnonzero((x > 1.) & (self.h[:, 2] < -2.5) & (y < 7))
        self.lids = {s: np.flatnonzero((np.linalg.norm(self.h*[1, s, 1]-skin.eye.mid, axis=1) < 2.2)) for s in (1, -1)}
        self.pinna = self._pinna()
        self.nape = np.flatnonzero((self.pinna > 1e-3) | (np.abs(self.trail(self.h, np.arange(len(v)), 1)+self.trail(self.h, np.arange(len(v)), -1)).sum(1) > 1e-3))
        self.mimic = np.flatnonzero((x > 9.) & (y < 5) & (self.h[:, 2] > -9.5) & (self.h[:, 2] < 0))
        self.neck = step((v[:, 0]-33)/9)*(self.w[:, :7].sum(1))
        self.ribs = np.exp(-((v[:, 0]-27)/8.)**2)*self.w[:, :7].sum(1)*np.clip(.55-.45*n[:, 2], 0, 1)

    def smooth(self, x, times, keep=None):
        """Averages values over neighbouring vertices of the skin."""
        n = len(self.v)
        a, b = self.q.ravel(), np.roll(self.q, -1, 1).ravel()
        g = coo_matrix((np.ones(2*len(a), 'f'), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
        g = diags(1/np.maximum(np.asarray(g.sum(1)).ravel(), 1)).astype('f')@g
        x = x.astype('f')
        for _ in range(times):
            y = .5*x+.5*(g@x)
            x = y if keep is None else x+(y-x)*keep
        return x

    def _weights(self):
        """Share of every bone at every vertex: seven of the back, the head, five of each leg, the tail."""
        v = self.v
        p = v*[1, 1, 1]; p[:, 1] = np.abs(p[:, 1])
        q = self.skin.coat.parts(p, 4.)
        d = dict(trunk=q['trunk'][0], tail=q['tail'][0], fore=np.minimum(q['fore'][0], q['forefoot'][0]), hind=np.minimum(q['hind'][0], q['hindfoot'][0]), head=np.minimum(q['skull'][0], q['jaw'][0]))
        x, z = v[:, 0], v[:, 2]
        # The trunk ends where head and tail begin; the legs gain their own movement below the belly.
        d['tail'] = d['tail']+6*step((x+1)/6)
        d['trunk'] = d['trunk']+6*step((-1-x)/6)
        d['head'] = d['head']-.6+3*np.clip(39.5-x, 0, 3)
        least = np.minimum.reduce(list(d.values()))
        part = {k: np.exp(-(a-least)/.8) for k, a in d.items()}
        total = sum(part.values())
        part = {k: a/total for k, a in part.items()}
        on = np.linalg.norm(own(p)-self.skin.ear.c, axis=1) < 4.2                 # ears and face belong to the head whole
        on |= own(p)[:, 0] > 8
        for k in part:
            part[k] = np.where(on, float(k == 'head'), part[k])
        W = np.zeros((len(v), 7+1+20+TAILS), 'f')
        c = P.MIDDLE                                                              # back: two nearest bones; the first two are the pelvis
        i = np.clip(np.searchsorted(c, x)-1, 0, len(c)-2)
        s = step((np.clip((x-c[i])/(c[i+1]-c[i]), 0, 1)-.5)/.8+.5)
        t = np.zeros((len(v), len(c)))
        t[np.arange(len(v)), i] = 1-s; t[np.arange(len(v)), i+1] = s
        t = np.c_[t[:, 0]+t[:, 1], t[:, 2:]]
        n = step((x-44)/3)*.7
        W[:, :7] = part['trunk'][:, None]*t*(1-n)[:, None]
        W[:, 7] = part['head']+part['trunk']*n
        left = {'L': S.step(v[:, 1]/1.6+.5), 'R': S.step(-v[:, 1]/1.6+.5)}
        for j, k in enumerate(KINDS):
            f = P.leg_weights(z, *BLUR[k[:4]])
            tip = P.TIP[k[:4]][0]
            roll = np.clip((x-tip+1.4)/2.2, 0, 1)*step((4.5-z)/2)
            a = 8+5*j
            much = part[k[:4]]*left[k[4]]
            W[:, a:a+3] = much[:, None]*f[:, :3]
            W[:, a+3], W[:, a+4] = much*f[:, 3]*(1-roll), much*f[:, 3]*roll
        s, line = self.rest.way, self.rest.tail_line
        at = np.linspace(0, s[-1]*.97, TAILS)
        way = s[cKDTree(line).query(v, workers=8)[1]]
        i = np.clip(np.searchsorted(at, way)-1, 0, TAILS-2)
        f = np.clip((way-at[i])/(at[i+1]-at[i]), 0, 1)
        r = np.arange(len(v))
        W[r, 28+i] += part['tail']*(1-f); W[r, 28+i+1] += part['tail']*f
        fine = np.where(own(p)[:, 0] > 6, .0, 1.)[:, None].astype('f')             # the face stays with the skull alone
        return self.smooth(W, 90 if len(v) < 5e5 else 200, fine*np.interp(z, (2.5, 6), (.06, 1.))[:, None].astype('f'))

    def _pinna(self):
        """Share of the turn of an ear that a vertex takes: all of the ear, fading out on the head around it."""
        E, h = self.skin.ear, self.h*[1, 1, 1]
        h[:, 1] = np.abs(h[:, 1])
        w = np.zeros(len(h), 'f')
        i = np.flatnonzero(np.linalg.norm(h-E.c, axis=1) < 5.5)
        d, _, _ = E.place(h[i])
        near = np.minimum(np.abs(E.cup(h[i])[0]), E.rim(h[i], 9.)[0])
        w[i] = np.maximum(self.coat.ear[i], step(1-near/1.1))*step((3.4-d)/2.6)
        return self.smooth(w, 12)

    @staticmethod
    def lag(turn, lay=0.):
        """Share of its whole way that the skin behind an ear follows: most of it early, little after 30 degrees."""
        return np.tanh((turn+.8*lay)/18)

    def trail(self, h, ids, side):
        """The whole way that the skin behind an ear can be dragged back by it. The black of the ear's back goes with the ear; the black fur on the head only slides after it, its upper
        edge more than its lower one, and the front edge under the white lock stays (BV1PEUPz4EG7, 17 and 23 s, the faces laid over each other)."""
        x, y, z = h[:, 0], h[:, 1]*side, h[:, 2]
        edge = np.interp(z, (-4, -2, 0, 1.2, 2.4, 3.2), (4.9, 3.9, 4.5, 5.1, 6., 7.5))          # rear edge of the black
        much = np.interp(z, (-3, 0, 2.5), (.72, .86, 1.5))
        much = much*step((8.2-x)/2.)*step((x-edge+4.)/4.)*step((y-2.2)/2.2)*step((z+5.6)/2.2)*(1-self.pinna[ids])
        way = np.array([-1., 0, 0])
        n = self.n[ids]
        return much[:, None]*(way-n*(n@way)[:, None])

    # ------------------------------------------------------------ face
    def _lids(self, h, k):
        """Points around the left eye with the lids shut by the share `k`: the skin slides over the ball, most at the edge of the gap."""
        Y = self.skin.eye
        q = (h-Y.c)@Y.m.T
        r = np.linalg.norm(q, axis=1)
        a = q[:, 1]
        up, low = self._gap
        o, b = q[:, 1]-0., q[:, 2]
        # The dark rim beside the gap goes with the last bit of the edge before the corner, or it would stand there as an upright line when the lids are shut.
        side_ = np.abs(o-self._mid)/self._half
        in_ = np.where(side_ > .86, .86+.14*np.clip((side_-.86)/.50, 0, 1), side_)
        o_ = self._mid+np.sign(o-self._mid)*self._half*in_
        hi, lo = np.maximum(np.interp(o_, *up), np.interp(o, *up)), np.minimum(np.interp(o_, *low), np.interp(o, *low))
        beside = step(1-(np.abs(o-self._mid)-self._half)/.55)               # beside the corners it moves less and less
        meet = np.interp(o, *self._seam)
        over = b > (hi+lo)/2
        gone = np.where(over, (meet-hi)*step(1-np.maximum(b-hi-.12, 0)/.34), (meet-lo)*step(1-np.maximum(lo-b-.10, 0)/.50))
        gone = gone*np.where(q[:, 0] > 0, 1, 0)*beside
        new = q*1.
        new[:, 2] = b+k*(gone+np.where(over, np.maximum(hi-b, 0), np.minimum(lo-b, 0))*(q[:, 0] > 0)*beside)
        # It keeps its distance from the middle of the ball, and never comes closer than the ball itself.
        far = np.maximum(r, Y.BALL+.035)
        side = far**2-new[:, 1]**2-new[:, 2]**2
        front = np.sqrt(np.maximum(side, .01))
        w = step((1.5-np.hypot(new[:, 1], new[:, 2]))/.6)*(q[:, 0] > 0)
        new[:, 0] = q[:, 0]+(np.where(over | (b > lo-.25), front, q[:, 0])-q[:, 0])*w*k*step(np.abs(gone)/.12)
        return Y.c+new@Y.m

    def _eye_lines(self):
        Y = self.skin.eye
        line = Y.line+((Y.mid-Y.c)@Y.m.T)[1:]
        self._mid, self._half = (line[:, 0].min()+line[:, 0].max())/2, np.ptp(line[:, 0])/2
        o = np.argsort(line[:, 0])
        m = (line[:, 1].max()+line[:, 1].min())/2
        top, low = line[line[:, 1] >= m], line[line[:, 1] < m]
        f = lambda q: (lambda q: (q[:, 0], q[:, 1]))(q[np.argsort(q[:, 0])])
        self._gap = f(top), f(low)
        s = ((F.seam()-Y.c)@Y.m.T)[:, 1:]
        s = s[np.argsort(s[:, 0])]
        self._seam = s[:, 0], s[:, 1]

    @staticmethod
    def gesture(h, look):
        """Ways of the small muscles of the face, for points of the closed head. They are a few millimetres long and fade out before lids and lips."""
        x, y, z = h.T
        y = np.abs(y)
        side = np.sign(h[:, 1])
        near = lambda c, r: np.exp(-(((np.c_[x, y, z]-c)/r)**2).sum(1))
        out = np.zeros_like(h)
        w = look.nose*near((14.5, 0, -7.0), (1.6, 1.3, 1.0))*step((z+8.4)/.7)
        out[:, 2] += .15*w; out[:, 0] -= .03*w; out[:, 1] += .05*w*side*step(y/.5)
        w = look.brow*near((12.9, 1.8, -2.9), (2.2, 1.35, 1.0))*step((z+3.9)/.7)
        out[:, 2] += .34*w*np.interp(y, (1.0, 2.8), (1.25, .35))          # the inner end most: the white marks lie flatter and the look is softer
        out[:, 1] += .05*w*side*step(y/.6)
        w = look.puff*near((12.9, 1.9, -6.5), (1.8, 1.1, 1.0))*step((z+8.)/.7)
        out[:, 2] += .15*w; out[:, 1] += .12*w*side*step(y/.6); out[:, 0] += .05*w
        return out

    def face(self, h, ids, look):
        """Where points of the head go within the head; `ids` are their vertices."""
        h0 = h
        h = h*1.
        if look.mouth:
            i = np.flatnonzero(np.isin(ids, self.jaws, assume_unique=False))
            up = M.above(h[i]) if ids is None else self.above[ids[i]]
            q = h[i]
            a, b = follow(q, look.mouth, False), follow(q, look.mouth, True)
            h[i] = np.where((up >= 0)[:, None], a, b)
        for s, k in zip((1, -1), look.shut):
            if k:
                if not hasattr(self, '_gap'):
                    self._eye_lines()
                i = np.flatnonzero(np.isin(ids, self.lids[s]))
                h[i] = self._lids(h[i]*[1, s, 1], k)*[1, s, 1]
        if look.nose or look.brow or look.puff:
            h = h+self.gesture(h0, look)
        for s, (turn, lay) in zip((1, -1), look.ears):
            if turn or lay:
                w = self.pinna[ids]*(h[:, 1]*s > 0)
                i = np.flatnonzero(w > 1e-3)
                # The share of the turn, not of the way, so that nothing shrinks between ear and head.
                n = 12
                step_ = np.minimum((w[i]*n).astype(int), n-1)
                f = w[i]*n-step_
                a = np.stack([ear_turn(s, turn*j/n, lay*j/n)(h[i]) for j in range(n+1)])
                r = np.arange(len(i))
                drag = self.trail(h, ids, s)*self.lag(turn, lay)
                h[i] = a[step_, r]*(1-f)[:, None]+a[step_+1, r]*f[:, None]
                h = h+drag
        return h

    # ------------------------------------------------------------ pose
    def place(self, b, look=Face()):
        """Vertices of the skin in a pose, and for every vertex the map (3, 4) that carries the hair rooted there."""
        T = matrices(b, self.rest).astype('f')
        G = blend(self.led, T)
        v = self.v.astype('f')
        J = None
        p = v*1.
        if any(b.neck):
            p += (P.stretched(p, *b.neck)-p)*self.neck[:, None].astype('f')
        for j, k in enumerate(KINDS[:2]):               # behind the wrist of a raised hand the fur belongs partly to the forearm: poses.hand
            much = getattr(b, 'hands', (0, 0))[j]
            if much:
                w = self.w[:, 8+5*j+3]+self.w[:, 8+5*j+4]
                p[:, 0] += much*.45*np.maximum(P.FORE[3][0]-p[:, 0], 0)*w
        if look.breath:
            p += (look.breath*self.ribs)[:, None]*self.n
        small = look.nose or look.brow or look.puff
        moving = look.mouth or any(look.shut) or any(map(any, look.ears)) or small
        if moving:
            if not hasattr(self, 'above'):
                self.above = np.full(len(v), 9., 'f')
                self.above[self.jaws] = M.above(self.h[self.jaws])
            ids = np.unique(np.concatenate([self.jaws if look.mouth else [], self.mimic if small else [], *[self.lids[s] for s, k in zip((1, -1), look.shut) if k], self.nape if any(map(any, look.ears)) else []]).astype(int))
            h = self.h[ids]
            new = self.face(h, ids, look)
            e = .04
            J = np.stack([(self.face(h+e*np.eye(3)[k], ids, look)-new)/e for k in range(3)], 2)
            # Hair turns with the skin but keeps its length.
            U, D, V = np.linalg.svd(J)
            det = np.linalg.det(U@V)
            U[..., -1] *= np.sign(det)[:, None]
            J = (U@V).astype('f')
            p[ids] = back(new).astype('f')
        out = np.einsum('ijk,ik->ij', G[:, :, :3], p)+G[:, :, 3]+self.flesh(b, T)
        R = G[:, :, :3].copy()
        if J is not None:
            R[ids] = R[ids]@J
        t = out-np.einsum('ijk,ik->ij', R, v)
        return out, np.concatenate([R, t[..., None]], 2)

    def unposed(self, b):
        """Where the vertices would have to stand in the standing pose for bones and helper bones alone to bring them to where `place` puts them: for programs that only have bones and shape keys."""
        G = blend(self.led, matrices(b, self.rest).astype('f')).astype(float)
        A = G[:, :, :3]
        way = self.place(b)[0]-np.einsum('ijk,ik->ij', A, self.v)-G[:, :, 3]
        # Damped: in the bend of the elbow the mean of two bones nearly flattens the skin, and an exact answer there would shoot out in any other pose.
        return self.v+np.linalg.solve(A.transpose(0, 2, 1)@A+DAMP*np.eye(3), np.einsum('ikj,ik->ij', A, way)[..., None])[..., 0]

    def head(self, b):
        f = b.head
        return lambda p: np.asarray(p)@f.R.T+f.new-f.R@f.old


def carry(points, corners, weights, maps, part=60000):
    """Hairs moved with their roots."""
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty_like(points)

    def some(a):
        s = slice(a, a+part)
        m = np.einsum('ij,ijkl->ikl', weights[s], maps[corners[s]])
        out[s] = points[s]@m[:, :, :3].transpose(0, 2, 1)+m[:, None, :, 3]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(some, range(0, len(points), part)))
    return out
