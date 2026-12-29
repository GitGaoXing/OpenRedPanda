"""The animal in any pose, and strips of pictures of it moving.

    film.py still OUT POSE VIEW [PIXELS_PER_CM] [SAMPLES]        one picture; POSE is a name of motion.STILLS or CLIP@SECONDS
    film.py clip OUT CLIP [WIDTH] [SAMPLES] [FROM TO [STEP]]     the frames of a clip of motion.py as OUT/0000.png ...; frames that exist are kept
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import animal
from lips import ROWS, WIDE, Lips, along, away, follow
import mesh
import rig
from shape import M, back, chain, own

LICK = np.array([(11.6, 0, -8.25), (12.6, 0, -8.68), (13.4, 0, -8.92), (14.1, 0, -8.98), (14.7, 0, -8.74), (15.08, 0, -8.25), (15.27, 0, -7.7), (15.28, 0, -7.15), (15.12, 0, -6.7)])       # way of the tongue over the lip and the nose, in the head
TONGUE = 34, 40                                         # rows of the tongue from its root to its tip, points round each
OPEN = .6                                               # degrees: below this the lips are shut
LAG, LOOSE = .055, .9                                   # when the skin changes its speed, the tips of the hair go on as before by this share, seen over so many seconds


def own_normal(n):
    n = np.atleast_2d(n).mean(0)
    return n/(np.linalg.norm(n)+1e-9)


class Actor:
    def __init__(self, px, level=None, seed=1, near=False):
        """`px`: pixels per centimetre the hair is grown for. `level`: how fine the skin is (mesh.py). `near`: only what a close-up of the head shows, or a point of the head and how far around it."""
        self.skin, self.coat, self.s, self.f = animal.dress(level or (mesh.FINE if px >= 30 else mesh.MIDDLE))
        self.share = float(np.clip(px/animal.FULL, .16, 1))
        s = self.s
        self.rig = rig.Rig(self.skin, self.coat, s.v, s.q, s.n)
        s.wider = self.rig.lids_wider()
        seen = np.where(s.v[s.q].mean(1)[:, 0] > 31, 1., .3)*(s.v[s.q].mean(1)[:, 2] > 7)*(s.v[s.q].mean(1)[:, 0] > 4) if near else None
        if isinstance(near, tuple):
            seen = seen*np.where(np.linalg.norm(self.rig.h[s.q[:, 0]]-near[0], axis=1) < near[1], 1., .15)
        self.hairs = animal.hair(self.skin, self.coat, s, self.share, seen, seed)
        head = np.flatnonzero(self.coat.ear < .05)
        for name, of in (('tufts', head), ('fans', np.flatnonzero(self.coat.ear > .5)), ('whiskers', head), ('bristles', head)):
            h = self.hairs[name]
            gap, i = cKDTree(s.v[of]).query(h[0][:, 0], k=4)
            w = 1/(gap+.03)**2
            if name in ('whiskers', 'bristles'):                      # each stands on one spot
                w = np.eye(4)[[0]*len(w)]
            w, i = w/w.sum(1)[:, None], of[i]
            if name == 'tufts':                         # the lock is the lower end of the ear and goes with it whole
                mid = h[0][:, h[0].shape[1]//2]
                arm = np.flatnonzero((self.coat.rimmed > .6) & (self.rig.pinna > .98) & (self.rig.h[:, 2] < 1.3) & (np.abs(self.rig.h[:, 1]) > 5.8))
                i, w = arm[cKDTree(s.v[arm]).query(mid, k=4)[1]], np.full((len(mid), 4), .25)
            self.hairs[name] = (*h[:3], i, w.astype('f'))
        self.claws = animal.claws(self.skin)
        tree = cKDTree(s.v)                             # a claw goes with the skin around its root
        self.beds = {k: tree.query(v[:len(v)//5].mean(0), k=16)[1] for k, (v, *_) in self.claws.items()}
        self.lips = self.rig.lips
        # How much of its length the hair at each point keeps with the mouth open: the lips are bare up to their edge, and the fur on the taut lower lip lies close, so
        # that less of it is seen. Here it does not lie down but grows shorter, for the live model knows only the length.
        h, up = self.rig.h, self.coat.up
        self.keeps = np.ones(len(h))
        for kind, on, far, much in (('high', up >= 0, (.099, .1), (0, 1)), ('low', up < 0, (.05, .07, .35, 1., 1.6), (0, .35, .5, .62, 1))):
            i = np.flatnonzero(on & (np.abs(up) < 3))
            near_, at, _ = self.lips.place(kind, h[i])
            short = 1-np.interp(at[0]*WIDE[kind]/(ROWS-1), far, much)
            self.keeps[i[near_]] = 1-short*np.interp(at[1], np.arange(len(self.lips.fade)), self.lips.fade)
        self.watch()
        self.studio = None

    def thin(self, keep, tight=None):
        """Only a share of the hairs of some layers, `keep` = {layer: (share on the body, share on the head)}; those that stay grow wider.

        `tight` marks the points of the skin that stretch, 0 to 1: there every hair stays."""
        rng = np.random.default_rng(11)
        for k, (body, head) in keep.items():
            p, w, *more = self.hairs[k]
            share = np.interp(own(p[:, 0])[:, 0], (1.5, 4.5), (body, head))
            share = share if tight is None else np.maximum(share, tight[self.hairs[k][3][:, 0]])
            i = np.flatnonzero(rng.random(len(p)) < share)
            self.hairs[k] = (p[i], w[i]*share[i, None]**-.55, *(m[i] for m in more))
        self.watch()

    def watch(self):
        """Hairs near enough to the mouth to hang into it when it opens."""
        near_ = np.flatnonzero(np.linalg.norm(self.rig.h*[1, .8, 1]-[11, 0, -8.5], axis=1) < 6)
        inside = np.zeros(len(self.s.v), bool); inside[near_] = True
        self.close = {k: np.flatnonzero(inside[h[3][:, 0]]) for k, h in self.hairs.items() if k not in ('whiskers', 'bristles', 'tufts', 'fans')}

    def hollow(self, p, angle, shy=0.):
        """Which points of the head, posed with its mouth open by `angle`, lie between the lips."""
        from shapely import contains_xy
        from shapely.geometry import Polygon
        rim = M.rim()
        k = np.ones(len(p), bool)
        way = lambda a: np.arctan2(np.abs(a[:, 1]), a[:, 0]-M.CORNER[0]+.6)
        for p_, line, sign in ((p, M.follow(rim, angle, False), -1), (M.turn(p, -angle), M.turn(follow(rim, angle), -angle), 1)):   # the lower lip is seen from the jaw
            o = np.argsort(way(line))
            lip = np.interp(way(p_), way(line)[o], line[o, 2])                  # the height of the drawn lip in that direction
            area = Polygon(np.vstack([line[:, :2], line[-1, :2]-[3, .15], line[0, :2]-[3, -.15]])).buffer((-.12 if sign < 0 else .1)-shy)
            k &= contains_xy(area, p_[:, 0], p_[:, 1]) & (sign*(p_[:, 2]-lip) > .03+shy)
        return k

    def parted_at(self, h, angle):
        """The same for points of the closed head, by their direction from the middle of the mouth."""
        rim = M.rim(); n = len(rim)//2
        t = along(rim[n:])
        o = np.argsort(t)
        return np.interp(along(h), t[o], self.lips.parted(angle)[n:][o])

    @staticmethod
    def cave(p, angle):
        """Which points of the posed head lie inside the mouth, behind the lips."""
        r = M.turn(p, -angle)
        at, w = (7.2, 8.4, 9.3, 10.3, 11.3, 12.2, 12.9, 13.3), (.9, 2.1, 2.55, 2.5, 2.2, 1.6, 1.1, .7)
        k = (p[:, 0] > 7.) & (np.maximum(p[:, 0], r[:, 0]) < 13.3)
        k &= (np.abs(p[:, 1]) < np.interp(np.maximum(p[:, 0], r[:, 0]), at, w))
        return k & (p[:, 2] < M.bite(p[:, 0])+1.1) & (r[:, 2] > M.bite(r[:, 0])-.7)

    @staticmethod
    def inward(p, angle=M.FULL):
        """Which points, counted from the head, lie inside the line of the upper lip, open by `angle`, and not above it."""
        from shapely import contains_xy
        from shapely.geometry import Polygon
        U = Lips().edges(angle)[0]
        way = lambda a: np.arctan2(np.abs(a[:, 1]), a[:, 0]-9.)
        k = way(U[len(U)//2:]); o = np.argsort(k)
        lip = np.interp(way(p), k[o], U[len(U)//2:][o, 2])
        return contains_xy(Polygon(np.vstack([U[:, :2], U[-1, :2]-[3, .15], U[0, :2]-[3, -.15]])).buffer(-.03), p[:, 0], p[:, 1]) & (p[:, 2] < lip+.16)

    @staticmethod
    def outside(q, angle):
        """Share of each hair, given as points from its root, that stays out of the mouth open by `angle`."""
        n = q.shape[1]-1
        k = Actor.inward(q.reshape(-1, 3), angle).reshape(-1, n+1); k[:, 0] = False
        return np.where(k.any(1), np.maximum(k.argmax(1)-1.3, 0)/n, 1.)

    def mouth(self, angle, tongue=0., lick=0.):
        """Teeth, gums, tongue, lips and lining: name -> vertices counted from the head, triangles."""
        out = {}

        def add(name, v, t):
            out.setdefault(name, []).append((np.asarray(v), np.asarray(t)))
        rows = {}
        for k, (v, _, t) in M.build(angle, tongue).items():
            if k[:2] in ('up', 'lo') and k not in ('upper', 'lower') and 'M2' not in k:          # the last molars lie behind the corner of the lips
                v, t, root = self.tooth(k, v, t, angle)
                add('teeth', v, t)
                rows.setdefault(k[:2], []).append(root)
        # Gums: a soft ridge along the roots of each row.
        for way, roots in rows.items():
            p = np.array(roots)
            left, right = p[p[:, 1] > 0], p[p[:, 1] < 0]
            far_ = lambda q: np.argsort(-np.abs(q[:, 1])-.3*(13-q[:, 0]))
            line = np.vstack([left[far_(left)], right[far_(right)][::-1]])
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            at = np.linspace(0, s[-1], 90)
            line = gaussian_filter1d(np.stack([np.interp(at, s, line[:, i]) for i in range(3)], 1), 2.2, axis=0, mode='nearest')
            r = np.interp(line[:, 0], (11.6, 12.6), (.16, .115))+.012*np.sin(at*17)
            line = line+[0, 0, .03 if way == 'up' else -.07]
            add('ridge', *M.ribbon(*[np.vstack([g, g[:1]]) for g in chain(line, r, 20)])[:2])
        add('tongue', *self.tongue(angle, tongue, lick))
        rim = M.rim()
        n = len(rim)
        U, L = self.lips.edges(angle)
        # One lining from the lips to the throat: rings that run round the cheeks, over the palate and under the tongue. Their upper half stays with the skull, the lower one turns with the jaw.
        way = lambda q: (lambda s: s/s[-1])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        phi = np.r_[np.pi*(1-way(rim)), -np.pi*way(rim)]
        P, X = np.vstack([U, L[::-1]]), np.r_[rim[:, 0], rim[::-1, 0]]
        c, s = np.cos(phi), np.sin(phi)
        inwards = np.c_[-.35*(X > 12.)-.10, -np.sign(P[:, 1])*np.minimum(np.abs(P[:, 1]), 1), .55*s]
        inwards /= np.linalg.norm(inwards, axis=1)[:, None]
        g = self.lips.skin('low', angle)
        T, S_ = np.gradient(g, axis=0), np.gradient(g, axis=1)
        out_, down = away(L), M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
        nrm = np.cross(S_, T); nrm /= np.linalg.norm(nrm, axis=2)[..., None]+1e-9
        nrm *= np.sign((nrm*(out_+down)[None]).sum(2).mean())
        under = g-.13*nrm                               # the lining keeps inside the skin of the jaw
        rings = [P, P+.10*inwards]
        for f, row in zip((.03, .06, .09, .12), (3, 5, 7, 9)):
            x = X-.2+(7.2-(X-.2))*f
            R = np.c_[x, np.interp(x, (7.2, 8.4, 9.3, 10.3, 11.3, 12.2, 12.9, 13.8), (.9, 2.05, 2.5, 2.45, 2.15, 1.55, 1.1, .6))*np.sign(c)*np.abs(c)**.6, M.bite(x)+.7*np.abs(s)**.65]
            r = rings[1]*(1-M.step((f+.02)/.30))+R*M.step((f+.02)/.30)
            r[n:] = under[row][::-1]
            rings.append(r)
        for f in np.linspace(.2, 1, 9):
            x = X-.2+(7.2-(X-.2))*f
            w = np.interp(x, (7.2, 8.4, 9.3, 10.3, 11.3, 12.2, 12.9, 13.8), (.9, 2.05, 2.5, 2.45, 2.15, 1.55, 1.1, .6))
            up = np.interp(x, (7.2, 8.4, 9.3, 12.9, 13.8), (.3, .85, .85, .62, .45))
            down = np.interp(x, (7.2, 9.3, 12.9, 13.8), (.5, .80, .72, .40))
            R = np.c_[x, w*np.sign(c)*np.abs(c)**.6, M.bite(x)+np.where(s > 0, up, -down)*np.abs(s)**.65]
            m = M.step((s+.35)/.7)[:, None]
            slim = np.interp(x, (7.2, 8.4, 9.3, 10.3, 11.3, 12.2, 12.9, 13.8), (.9, 1.6, 1.6, 1.55, 1.4, 1.1, .8, .4))        # the floor is narrower: it lies inside the jaw
            Q = R*1.; Q[:, 1] *= slim/w
            g = M.step((f+.02)/.30)
            upper = rings[1]*(1-g)+R*g
            lower = rings[5]*(1-g)+M.turn(Q, angle)*g
            r = upper*m+lower*(1-m)
            rings.append(r)
        # It keeps inside the skins beside the lips, or their fur would be seen from within the mouth.
        skins = [(self.lips.skin('high', angle), 1), (self.lips.skin('low', angle), -1)]
        at, way_out = [], []
        for g, up in skins:
            m = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)); m /= np.linalg.norm(m, axis=2)[..., None]+1e-9
            m *= np.sign((m*away(g.reshape(-1, 3)).reshape(g.shape)).sum(2).mean())
            at.append(g.reshape(-1, 3)); way_out.append(m.reshape(-1, 3))
        self._jaw = cKDTree(at[1]), at[1], way_out[1], skins[1][0].shape[1]
        at, way_out = np.vstack(at), np.vstack(way_out)
        tree = cKDTree(at)
        rings = np.array(rings)
        for _ in range(4):                              # a little at a time and spread wide, so that no folds arise
            gap, i = tree.query(rings.reshape(-1, 3), k=12)
            w = 1/(gap+.05)**2; w /= w.sum(1)[:, None]
            m = (way_out[i]*w[..., None]).sum(1); m /= np.linalg.norm(m, axis=1)[:, None]+1e-9
            d = ((rings.reshape(-1, 3)-(at[i]*w[..., None]).sum(1))*m).sum(1)+.12
            push = (np.clip(d, 0, .8)*(1-M.step((gap[:, 0]-.7)/.8)))[:, None]*m
            push = push.reshape(rings.shape)
            push[0] = 0
            rings = rings-1.3*gaussian_filter1d(gaussian_filter1d(push, 2.5, axis=1, mode='wrap'), .7, axis=0, mode='nearest')*np.r_[0, np.ones(len(rings)-1)][:, None, None]
        for _ in range(3):                              # what is left, on the spot
            gap, i = tree.query(rings.reshape(-1, 3), k=12)
            w = 1/(gap+.03)**2; w /= w.sum(1)[:, None]
            m = (way_out[i]*w[..., None]).sum(1); m /= np.linalg.norm(m, axis=1)[:, None]+1e-9
            d = ((rings.reshape(-1, 3)-(at[i]*w[..., None]).sum(1))*m).sum(1)+.06
            push = ((np.clip(d, 0, .8)*(gap[:, 0] < .5))[:, None]*m).reshape(rings.shape); push[0] = 0
            rings = rings-1.5*gaussian_filter1d(push, .8, axis=1, mode='wrap')
        rings = list(rings)
        close = lambda q: np.vstack([q, q[:1]])
        back_ = rings[-1].mean(0)-[.5, 0, 0]
        add('lining', *M.ribbon(*[close(r) for r in rings], np.tile(back_, (2*n+1, 1)))[:2])
        # The lower lip: a bare dark roll over its edge, and outside it the skin that carries the white fur.
        down = M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
        op = self.lips.parted(angle)[:, None]
        w = op*(.02+.075*M.step((1-np.abs(L[:, 1])/np.abs(L[:, 1]).max())/.75))[:, None]
        L = L-.12*(1-op)*out_
        inner = L+.10*inwards[n:][::-1]
        v_ = .3+.7*op
        rows_ = [inner-.02*down, L-.055*v_*down+.25*w*inwards[n:][::-1], L-.06*v_*down+.35*w*out_, L-.02*down+w*out_, L+.05*down+1.15*w*out_, L+.12*down+.7*w*out_]
        rows_ = [gaussian_filter1d(r, 1.5, axis=0, mode='nearest') for r in rows_]
        add('gums', *M.ribbon(*rows_)[:2])
        # The edge of the upper lip: a narrow dark band over the line where the skin is cut.
        oU = self.lips.parted(angle)
        n_ = np.c_[(U[:, 0]-10.8)/2.6, U[:, 1]/2.2, 0*U[:, 0]]; n_ /= np.linalg.norm(n_, axis=1)[:, None]+1e-9
        U = U-.12*(1-oU[:, None])*n_
        rows_ = [U+n_*a+oU[:, None]*[0, 0, b] for a, b in ((-.02, .06), (.025, .03), (.03, -.01), (0, -.045), (-.10, -.04), (-.18, .10))]
        add('gums', *M.ribbon(*rows_)[:2])
        done = {}
        for name, parts in out.items():
            at = np.cumsum([0]+[len(v) for v, _ in parts])
            done[name] = np.vstack([v for v, _ in parts]), np.vstack([t+a for (_, t), a in zip(parts, at)])
        # Nothing comes out through the skin of the jaw.
        for name in ('ridge', 'lining'):
            v, t = done[name]
            i = len(M.rim())*2+1 if name == 'lining' else 0         # its first ring is the lip
            gap, j = self._jaw[0].query(v[i:])
            high = ((v[i:]-self._jaw[1][j])*self._jaw[2][j]).sum(1)+.05
            v[i:] -= self._jaw[2][j]*(np.clip(high, 0, .4)*(gap < .6)*(j > 3*self._jaw[3]))[:, None]
        return done

    @staticmethod
    def tongue(angle, out=0., lick=0.):
        """The tongue, one closed body with the same points and faces in every pose: rows from the root to the tip, each a ring. In the mouth it has the upper side of the
        drawing (mouth.tongue) and lies in the lower jaw; `out` slides its front forwards. To `lick` it leaves the jaw from the root on and runs along LICK, up to its end at 1."""
        rows, round_ = TONGUE
        u = np.sin(np.linspace(0, np.pi/2, rows))       # rows close together at the tip
        a = np.linspace(0, 2*np.pi, round_+1)
        c, s = np.cos(a), np.sin(a)
        at = np.linspace(0, 1, 26)
        drawn = M.tongue(out)[0][0].reshape(26, 21, 3)
        if out:                                         # the drawing lifts the front of any tongue that comes out by the same amount: here it rises bit by bit
            drawn[..., 2] -= (.28*M.step((at-.25)/.6)*(1-M.step(out/.3)))[:, None]
        some = lambda k: np.interp(u, at, k)
        tip = lambda start: np.sqrt(np.clip(1-np.clip((u-start)/(1-start), 0, 1)**2, 0, 1))+.001
        x = some(drawn[:, 10, 0])
        half = np.interp(u, (0, .2, .5, .8), (.95, 1., 1., .88))*tip(.8)
        across = np.linspace(-1, 1, 21)
        top = np.stack([some(np.array([np.interp(k, across, r) for r in drawn[:, :, 2]])) for k in c], 1)
        edge = top[:, :1]
        z = edge+np.where(s >= 0, top-edge, -.12*np.abs(s))*tip(.8)[:, None]
        lying = np.stack([np.repeat(x[:, None], round_+1, 1), half[:, None]*c, z], 2)
        # As long as it stays in the mouth its underside does not reach down into the skin of the chin.
        lying[..., 2] += np.maximum(-8.58-3*out-lying[..., 2], 0)*M.step((lying[..., 0]-11.6)/.5)
        lying = M.lay(lying.reshape(-1, 3), angle).reshape(lying.shape)
        if lick:
            mid = lying[:, [0, round_//2]].mean(1)
            way = np.vstack([mid[u < .55][::4], LICK])
            way = gaussian_filter1d(np.stack([np.interp(np.linspace(0, len(way)-1, 90), np.arange(len(way)), way[:, i]) for i in range(3)], 1), 5, axis=0, mode='nearest')
            far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
            long = np.linalg.norm(np.diff(mid, axis=0), axis=1).sum()
            line = np.stack([np.interp(u*(long+(far[-1]-long)*lick), far, way[:, i]) for i in range(3)], 1)
            go = np.gradient(line, axis=0); go /= np.linalg.norm(go, axis=1)[:, None]+1e-9
            face = np.c_[-go[:, 2], 0*u, go[:, 0]]      # its upper side looks back at the face while it curls up
            half = np.interp(u, (0, .45, .75, 1), (.80, .72, .74, .70))*tip(.72)
            thick = np.minimum(half/.45, 1)
            # Seen across: a flat pad with round edges that wraps a little round the nose, and a groove along the middle of both sides.
            high = .13*np.sign(s)*np.abs(s)**.7+.16*c**2-.045*np.sign(s)*np.exp(-(c/.13)**2)
            licking = line[:, None]+(half[:, None]*c)[..., None]*[0, 1, 0]+face[:, None]*(thick[:, None]*high)[..., None]
            share = (M.step(lick/.3)*M.step((u-.05)/.45))[:, None, None]
            lying = lying+(licking-lying)*share
        return M.ribbon(*lying)[:2]

    @staticmethod
    def tooth(name, v, t, angle):
        """A tooth of the drawing with a rounded, closed tip, and the middle of its root. The roots of the lower ones stay inside the lip."""
        v = v.copy()
        up, n = name[:2] == 'up', 17
        kind = name[2] if up else name[3]
        if not up:
            v = M.turn(v, -angle)
            rim = M.rim(); rim = rim[rim[:, 1] >= 0]
            lip = M.turn(M.follow(rim, angle), -angle)
            o = np.argsort(lip[:, 0])
            root = v[:n].mean(0)
            most = max(float(np.interp(root[0], lip[o, 0], lip[o, 1]))-.36, .08)
            v[:, 1] -= np.sign(root[1])*max(abs(root[1])-most, 0)
        g = v.reshape(-1, n, 3)
        root, tip = g[0].mean(0), g[-1].mean(0)
        u = np.linspace(0, 1, len(g))
        if kind == 'C':                                 # the drawn cone is sharp to the last: a real one is blunt and a little bent
            mid = g.mean(1, keepdims=True)
            g = mid+(g-mid)*(np.sqrt(1-.97*u**5)*(1-.62*u)/((1-u**1.5)*.97+.03))[:, None, None]
        size = dict(I=1.05, C=.98 if up else .80).get(kind, .82)
        axis = (tip-root)/np.linalg.norm(tip-root)
        long = (g-root)@axis
        g = g-((1-size)*long)[..., None]*axis
        v = np.vstack([g.reshape(-1, 3), g[-1].mean(0)+.012*axis])
        i = np.arange(len(v)-1-n, len(v)-2)
        t = np.vstack([t, np.c_[i, i+1, np.full(len(i), len(v)-1)]])
        root = root+.05*axis
        if not up:
            v, root = M.turn(v, angle), M.turn(root[None], angle)[0]
        return v, t, root

    def within_mouth(self):
        """The parts of the mouth with their colours: name -> vertices at one degree, triangles, colour of each vertex, roughness."""
        tint = dict(teeth=((.74, .66, .52), .20), tongue=((.57, .20, .21), .22), gums=((.030, .019, .019), .36), ridge=((.45, .15, .145), .25), lining=((.36, .105, .10), .30))
        out = {}
        for k, (w, t) in self.mouth(1.).items():
            c = np.tile(tint[k][0], (len(w), 1))
            if k == 'lining':                           # dark at the lips and in the throat
                row = np.arange(len(w))//(2*len(M.rim())+1)
                c = c*np.interp(row, (0, 1, 2, 4, 9, 12, 14), (.08, .10, .35, .95, .75, .22, .04))[:, None]
            if k == 'tongue':                           # paler and rougher on top, deeper red in the groove and at the root
                g = np.random.default_rng(2)
                c = c*(1+g.normal(0, .035, len(c)))[:, None]
                i, j = np.divmod(np.arange(len(c)), TONGUE[1]+1)
                back_, deep = 1-i/(TONGUE[0]-1), np.exp(-(np.cos(j/TONGUE[1]*2*np.pi)/.10)**2)
                c = c*np.stack([1.05-.12*deep-.10*back_, 1.05-.35*deep-.15*back_, 1.05-.32*deep-.12*back_], 1)
            if k == 'teeth':                            # yellower towards the root
                c = c*np.array([1., .97, .93])
            out[k] = w, t, c, tint[k][1]
        return out

    def solids(self, b, look, shift, maps):
        out = {}
        for k, (v, *_) in self.claws.items():           # claw_foreL0
            m = maps[self.beds[k]].mean(0)
            out[k] = v@m[:, :3].T+m[:, 3]
        for k, p in props(b).items():
            out[k] = p+shift
        head = self.rig.head(b)
        for k, (v, _) in self.mouth(max(look.mouth, OPEN), look.tongue, look.lick).items():
            out[k] = head(back(v))+shift if look.mouth > OPEN else None
        return out

    def eyes(self, b, look, shift):
        head = self.rig.head(b)
        out = []
        for (c, d, r), gaze in zip(animal.eyes(self.skin), look.gazes()):
            a, e = np.radians(gaze)
            z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            y = np.array([[np.cos(e), 0, -np.sin(e)], [0, 1, 0], [np.sin(e), 0, np.cos(e)]])
            out.append((head(c)+shift, b.head.R@z@y@d, r))
        return out

    def pose(self, b, look, shift=(0, 0, 0), before=None):
        """Everything that moves, in this pose. `before` is the same one and two moments earlier: [(body, face, shift), ...]."""
        shift = np.asarray(shift, float)
        with ThreadPoolExecutor(3) as pool:
            (v, maps), *was = pool.map(lambda x: self.rig.place(*x[:2]), [(b, look), *(before or ())])
        maps[:, :, 3] += shift.astype('f')
        old = None
        if before is not None:
            one, two = (m for _, m in was)
            one[:, :, 3] += np.asarray(before[0][2], 'f'); two[:, :, 3] += np.asarray(before[1][2], 'f')
            old = 2*one-two                             # where steady motion would have brought the skin: hair lags only behind a change
        hairs = {}
        for k, (p, _, _, c, w) in self.hairs.items():
            q = rig.carry(p, c, w, maps)
            if old is not None and k not in ('whiskers', 'bristles'):
                s = np.linspace(0, 1, p.shape[1], dtype='f')**1.8*LOOSE
                d = rig.carry(p, c, w, old)-q
                most = .30*np.linalg.norm(p[:, -1]-p[:, 0], axis=1)[:, None, None]+1e-4       # never farther than a share of its length
                q += s[None, :, None]*d/(1+np.linalg.norm(d, axis=2)[..., None]/most)
            if k == 'whiskers' and look.fan:            # they swing about the upright axis of the head, those of the muzzle only
                r = own(p[:, 0])
                on = np.abs(look.fan)*(r[:, 2] < -5.5)*(r[:, 2] > -8.4)*np.sign(look.fan)*-np.sign(r[:, 1])
                axis = b.head.R[:, 2]
                a = np.radians(on)[:, None, None]
                d = q-q[:, :1]
                q = (q[:, :1]+d*np.cos(a)+np.cross(axis, d)*np.sin(a)+axis*(d@axis)[..., None]*(1-np.cos(a))).astype('f')
            if look.mouth > OPEN:                        # the hair beside the lips, as they part, so that nothing jumps
                i = np.flatnonzero(self.keeps[c[:, 0]] < .999) if k in self.close else np.zeros(0, int)
                q[i] = q[i][:, :1]+(q[i]-q[i][:, :1])*(1-(1-self.keeps[c[i, 0]])*np.maximum(self.parted_at(self.rig.h[c[i, 0]], look.mouth), M.step((look.mouth-6)/8)))[:, None, None]
                if k in self.close:                     # and no hair hangs into the mouth
                    i = self.close[k]
                    n = q.shape[1]
                    some = q[i][:, [n//3, 2*n//3, n-1]].reshape(-1, 3)
                    f = b.head
                    h = own((some-shift-f.new)@f.R+f.old)
                    over = self.coat.over[c[i, 0]] >= .3                         # the hair of the upper lip hangs over its edge, but not into the mouth
                    out_ = self.hollow(h, look.mouth, .04).reshape(-1, 3).any(1) & ~over
                    j = i[self.coat.up[c[i, 0]] > -.05]
                    much = self.outside(own((q[j].reshape(-1, 3)-shift-f.new)@f.R+f.old).reshape(-1, n, 3), look.mouth)
                    much = 1-(1-much)*self.parted_at(self.rig.h[c[j, 0]], look.mouth)
                    q[j] = q[j][:, :1]+(q[j]-q[j][:, :1])*much[:, None, None]
                    cave = self.cave(h, look.mouth).reshape(-1, 3).any(1) & (self.coat.up[c[i, 0]] > -.05)      # the hair below the lower lip grows on its outer side
                    i = i[out_ | cave]
                    q[i] = q[i][:, :1]+(q[i]-q[i][:, :1])*(1-self.parted_at(self.rig.h[c[i, 0]], look.mouth))[:, None, None]
            hairs[k] = grounded(q)
        solids = self.solids(b, look, shift, maps)
        return v+shift, hairs, solids, self.eyes(b, look, shift)

    def stage(self, state, shut, samples, **k):
        """Puts a pose into the studio, which is built the first time. `shut`: how far the lids are shut in it. The arrays of the pose are not needed afterwards."""
        from studio import Studio
        v, hairs, solids, balls = state
        if self.studio is None:
            first = {k: (solids[k], q, t, r) for k, (_, q, t, r) in self.claws.items()}
            first.update({k: (w*0-[0, 0, 50], *more) for k, (w, *more) in self.within_mouth().items()})
            first.update({k: (v_, *looks(k)) for k, v_ in solids.items() if k[:-1] in PROPS})
            self.studio = Studio(self.s, self.coat, self.hairs, first, balls, samples, **k)
        self.studio.lids(shut)
        self.studio.move(*state)

    def film(self, clip, todo, out, width, samples, done=lambda i: None):
        """Frames `todo` of a clip as pictures in `out`. While the graphics chip renders one frame, the processor poses the next.

        `Rig.place` runs in several threads for this: what it and `Lips` keep for later has to be complete before it is stored. After a change there compare
        the points of some poses with those of the code before it: they must be the same to the last bit."""
        def posed(i):
            t = i/clip.rate
            now = clip.at(t)
            return self.pose(*now, [clip.at(t-LAG), clip.at(t-2*LAG)]), now[1].shut
        with ThreadPoolExecutor(1) as ahead:
            state = posed(todo[0]) if todo else None
            for i, following in zip(todo, [*todo[1:], None]):
                self.stage(*state, samples, ground=0.)
                state = None                            # Blender has its own copy: without this one there is room to pose the next frame
                coming = ahead.submit(posed, following) if following is not None else None
                cam = clip.camera(i/clip.rate)
                part = out/f'{i:04}.part.png'
                self.studio.shoot(cam, part, width/cam[4])
                part.rename(out/f'{i:04}.png')
                done(i)
                state = coming.result() if coming else None


PROPS = 'apple', 'twig'


def props(b):
    """What an animal eats and what lies beside it: name -> points. Empty in poses without food."""
    return {f'{k}{i}': np.asarray(p) for k, group in zip(PROPS, ('food', 'twigs')) for i, p in enumerate(getattr(b, group, None) or ())}


def looks(name):
    """Faces, colours and roughness of one of them."""
    import bamboo
    import food
    m = food if name[:-1] == 'apple' else bamboo
    tone, rough = m.tints()
    return m.faces(), tone, float(np.mean(rough))


def grounded(q):
    """The ground bends hair over: what would stand below it lies on it, spread outwards, each hair at a height of its own. As in web/live.js."""
    low = np.flatnonzero(q[..., 2].min(1) < 1.2)
    if len(low):
        p = q[low]
        lie = .06+.32*((np.arange(len(q))[low]*.61803399) % 1)[:, None]
        up = lie+.2*np.logaddexp(0, (p[..., 2]-lie)/.2)-p[..., 2]
        way = p[:, -1, :2]-p[:, 0, :2]; way = way/np.maximum(np.linalg.norm(way, axis=1), 1e-4)[:, None]
        q[low] = (p+np.concatenate([.7*up[..., None]*way[:, None], up[..., None]], 2)).astype(q.dtype)
    return q


def frame(v, view, near=None, ground=True):
    """Camera that holds the whole animal. `view` is a name or (turn, height) in degrees."""
    if isinstance(view, str) and view in animal.HEADS:
        raise ValueError('close-ups need a centre')
    return animal.look(view if isinstance(view, str) else ','.join(map(str, view)), v)


def main(a):
    import motion
    t0 = time.time()
    say = lambda *x: print(*x, round(time.time()-t0, 1), 's', flush=True)
    if a[1] == 'still':
        out, pose, view = a[2:5]
        px, samples = float(a[5]) if len(a) > 5 else 14., int(a[6]) if len(a) > 6 else 48
        if '@' in pose:
            clip, at = pose.split('@')
            clip = motion.CLIPS[clip]
            now, before = clip.at(float(at)), [clip.at(float(at)-LAG), clip.at(float(at)-2*LAG)]
        else:
            now, before = motion.STILLS[pose](), None
        near = view[:4] == 'head'
        if near:
            _, _, w, at, up = (*[float(k) for k in view[5:].split(',')], *(24., 5., -2.)[view.count(',')-1:])
            near = w > 16 or ((at, 0, up), .75*w)
        x = Actor(px if near else min(px, 22.), near=near); say('dressed')
        state = x.pose(*now, before)
        if view[:4] == 'head':                          # head:TURN,HEIGHT[,WIDE[,X,Z]]: a close-up that goes with the head, on a point of its middle plane
            az, el, *w = [float(k) for k in view[5:].split(',')]
            w, at, up = (*w, *(24., 5., -2.)[len(w):])
            c = now[0].head(back([[at, 0, up]]))[0]+now[2]
            cam = animal.look(f'{az},{el},{c[0]},{c[1]},{c[2]},{w},{w*.84}', None)
        else:
            cam = animal.look(view, state[0])
        x.stage(state, now[1].shut, samples, ground=0. if cam[2][2] > -.02 else None)
        x.studio.shoot(cam, out, px)
        say('done')
        return
    out, name = Path(a[2]), a[3]
    width, samples = int(a[4]) if len(a) > 4 else 960, int(a[5]) if len(a) > 5 else 48
    clip = motion.CLIPS[name]
    n = round(clip.long*clip.rate)
    lo, hi = (int(a[6]), int(a[7])) if len(a) > 7 else (0, n)
    todo = [i for i in range(lo, min(hi, n), int(a[8]) if len(a) > 8 else 1) if not (out/f'{i:04}.png').exists()]
    out.mkdir(parents=True, exist_ok=True)
    x = Actor(width/clip.camera(0.)[4], near=clip.near); say('dressed', len(todo), 'frames')
    x.film(clip, todo, out, width, samples, lambda i: i % 10 or say('frame', i))
    say('done')


if __name__ == '__main__':
    main(sys.argv)
