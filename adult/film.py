"""The animal in any pose, and strips of pictures of it moving.

    film.py still OUT POSE VIEW [PIXELS_PER_CM] [SAMPLES]        one picture; POSE is a name of motion.STILLS or CLIP@SECONDS
    film.py clip OUT CLIP [WIDTH] [SAMPLES] [FROM TO [STEP]]     the frames of a clip of motion.py as OUT/0000.png ...; frames that exist are kept
"""
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import animal
import fur
from coat import M_REAR as REAR, UNDER_REAR
import mesh
import rig
from shape import M, back, chain, own

LICK = np.array([(10.6, 0, -7.9), (11.6, 0, -8.25), (12.6, 0, -8.68), (13.4, 0, -8.92), (14.1, 0, -8.98), (14.7, 0, -8.74), (15.08, 0, -8.25), (15.27, 0, -7.7), (15.28, 0, -7.15), (15.12, 0, -6.7)])       # middle of the tongue that licks the nose, in the head
OPEN = .6                                               # degrees: below this the lips are shut
EXT = 4                                                 # the skins beside the lips run on by so many columns behind each corner, under the fur of the cheek
CUTS = np.array([3., 5, 7, 10, 14, 19, 26])              # degrees of the mouth at which the hair above the upper lip is measured
LAG, LOOSE = .055, .9                                   # when the skin changes its speed, the tips of the hair go on as before by this share, seen over so many seconds


def own_normal(n):
    n = np.atleast_2d(n).mean(0)
    return n/(np.linalg.norm(n)+1e-9)


def beyond(g):
    """Rows of a skin along the lips, carried on behind both corners and sinking under the skin there."""
    def end(c):
        return [c+k*np.array([-1, 0, -.12])-k*k*np.sign(c[0, 1])*np.array([0, .10, 0]) for k in (.35, .7, 1.05, 1.4)]
    return np.stack([*end(g[:, 0])[::-1], *g.transpose(1, 0, 2), *end(g[:, -1])], 1)


def muzzle_edge(p):
    """How far a point of the open face lies in front of the rear edge of the white muzzle, which runs down into the corner of the mouth."""
    return (p[..., 0]-9.95)-.30*(p[..., 2]+8.40)+.07


class Actor:
    def __init__(self, px, fine=None, seed=1, near=False):
        """`px`: pixels per centimetre the hair is grown for. `fine`: the finest skin, or the widths of its cells on body and head. `near`: only what a close-up of the head shows, or a point of the head and how far around it."""
        fine = px >= 30 if fine is None else fine
        self.skin, self.coat, self.s, self.f = animal.dress(*(fine if isinstance(fine, tuple) else (mesh.STEP, mesh.FACE) if fine else (.2, .11)))
        self.share = float(np.clip(px/animal.FULL, .16, 1))
        s = self.s
        self.rig = rig.Rig(self.skin, self.coat, s.v, s.q, s.n)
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
        self.beds = {k: tree.query(v[len(v)//4:len(v)//2].mean(0), k=16)[1] for k, (v, *_) in self.claws.items()}
        h = self.rig.h                                  # the skin deep in the shut mouth, where the drawn mouth has its own surfaces, bears no hair
        self.deep = (h[:, 0] > 7.5) & (h[:, 0] < 9.15) & (np.abs(h[:, 1]) < 1.75) & (h[:, 2] > -8.75) & (h[:, 2] < -7.3)
        for name in ('guard', 'lone', 'middle', 'under'):
            i = np.flatnonzero(~self.deep[self.hairs[name][3][:, 0]])
            self.hairs[name] = tuple(a[i] for a in self.hairs[name])
        self.within = (self.coat.m[:, 1] < .42) & (self.rig.h[:, 0] < 11.5)       # near the mouth: skin that faces inwards or down
        stay = np.unique(s.q[self.lips()])              # whiskers stand on skin that is there also when the mouth is open
        for name in ('whiskers', 'bristles'):
            p, r, t, i, w = self.hairs[name]
            i, p = i.copy(), p.copy()
            for low in (True, False):
                some = np.flatnonzero(~np.isin(i[:, 0], stay) & ((self.coat.up[i[:, 0]] < 0) == low))
                of = stay[(self.coat.up[stay] < 0) == low]
                to = of[cKDTree(s.v[of]).query(p[some, 0])[1]]
                p[some] += (s.v[to]-p[some, 0])[:, None].astype(p.dtype); i[some] = to[:, None]
            self.hairs[name] = p, r, t, i, w
        self.hairs['apron'] = self.apron_hair(np.random.default_rng(seed+7))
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
        self.__dict__.pop('_torn', None)
        self.watch()

    def watch(self):
        """Hairs near enough to the mouth to hang into it when it opens."""
        near_ = np.flatnonzero(np.linalg.norm(self.rig.h*[1, .8, 1]-[11, 0, -8.5], axis=1) < 6)
        inside = np.zeros(len(self.s.v), bool); inside[near_] = True
        self.close = {k: np.flatnonzero(inside[h[3][:, 0]]) for k, h in self.hairs.items() if k not in ('whiskers', 'bristles', 'tufts', 'fans', 'apron')}

    def hollow(self, p, angle, shy=0.):
        """Which points of the head, posed with its mouth open by `angle`, lie between the lips."""
        from shapely import contains_xy
        from shapely.geometry import Polygon
        rim = M.rim()
        k = np.ones(len(p), bool)
        way = lambda a: np.arctan2(np.abs(a[:, 1]), a[:, 0]-M.CORNER[0]+.6)
        for p_, line, sign in ((p, M.follow(rim, angle, False), -1), (M.turn(p, -angle), M.turn(rig.follow(rim, angle), -angle), 1)):   # the lower lip is seen from the jaw
            o = np.argsort(way(line))
            lip = np.interp(way(p_), way(line)[o], line[o, 2])                  # the height of the drawn lip in that direction
            area = Polygon(np.vstack([line[:, :2], line[-1, :2]-[3, .15], line[0, :2]-[3, -.15]])).buffer((-.12 if sign < 0 else .1)-shy)
            k &= contains_xy(area, p_[:, 0], p_[:, 1]) & (sign*(p_[:, 2]-lip) > .03+shy)
        return k

    @staticmethod
    def parted(angle):
        """How far apart the lips are, 0 to 1 with a gap of four millimetres, at every point of the drawn line of the mouth."""
        rim = M.rim()
        gap = np.linalg.norm(rig.follow(rim, angle, False)-rig.follow(rim, angle), axis=1)
        return gaussian_filter1d(M.step((gap-.05)/.35), 2, mode='nearest')

    @staticmethod
    def sunk(angle):
        """How far the drawn lips and the skins beside them wait under the fur, at every point of the line of the mouth: they come out where the lips part."""
        return .45*(1-np.maximum(M.step(Actor.parted(angle)/.12), M.step((angle-6.)/8.)))[:, None]

    def parted_at(self, h, angle):
        """The same for points of the closed head, by their direction from the middle of the mouth."""
        rim = M.rim(); n = len(rim)//2
        t = rig.along(rim[n:])
        o = np.argsort(t)
        return np.interp(rig.along(h), t[o], self.parted(angle)[n:][o])

    @staticmethod
    def away(p):
        """Out of the mouth, level, at points of the lip."""
        o = np.c_[(p[:, 0]-p[:, 0].min())/2.6*1.2, p[:, 1]/1.6, 0*p[:, 0]]
        return o/(np.linalg.norm(o, axis=1)[:, None]+1e-9)

    @staticmethod
    def cave(p, angle):
        """Which points of the posed head lie inside the mouth, behind the lips."""
        r = M.turn(p, -angle)
        at, w = (7.2, 8.4, 9.3, 10.3, 11.3, 12.2, 12.9, 13.3), (.9, 2.1, 2.55, 2.5, 2.2, 1.6, 1.1, .7)
        k = (p[:, 0] > 7.) & (np.maximum(p[:, 0], r[:, 0]) < 13.3)
        k &= (np.abs(p[:, 1]) < np.interp(np.maximum(p[:, 0], r[:, 0]), at, w))
        return k & (p[:, 2] < M.bite(p[:, 0])+1.1) & (r[:, 2] > M.bite(r[:, 0])-.7)

    def rest(self):
        """Two lines on the skin of the closed head, right corner to left corner: where the skin that stays begins below the lower lip, and a little farther down."""
        if not hasattr(self, '_rest'):
            h, up, q = self.rig.h, self.coat.up, self.s.q[self.lips()]
            e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
            e, many = np.unique(e, axis=0, return_counts=True)
            edge = np.unique(e[many == 1])
            p = h[edge]*[1, 0, 1]+np.abs(h[edge])*[0, 1, 0]
            p = p[(up[edge] < 0) & (p[:, 0] > 9.15) & (p[:, 2] > -9.5) & (p[:, 1] < 3.2) & ((p[:, 0] > 12.45) | (p[:, 1] > .95))]          # in front the outer edge, not that of the lining
            a = np.arctan2(p[:, 1], p[:, 0]-9.)
            at = np.linspace(0, np.quantile(a, .985), 200)
            line = np.array([np.average(p, axis=0, weights=np.exp(-((a-t)/.045)**2)+1e-12) for t in at])
            line = gaussian_filter1d(np.vstack([line[:0:-1]*[1, -1, 1], line]), 14, axis=0, mode='nearest')[len(line)-1:]          # one smooth bend across the middle
            s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(rig.follow(line, M.FULL), axis=0), axis=1))]
            n = len(M.rim())//2+1
            line = np.stack([np.interp(np.linspace(s[-1], 0, n), s, line[:, i]) for i in range(3)], 1)          # corner to front, even in the open mouth
            stay = np.unique(q); stay = stay[(up[stay] < -.02) & (h[stay, 0] > 7) & (h[stay, 1] > -.3) & (h[stay, 2] < -7.5)]
            tree = cKDTree(h[stay])
            low = []
            for r in line:
                i = np.array(tree.query_ball_point(r, .75), int)
                d = np.linalg.norm(h[stay[i]]-r, axis=1)
                i = stay[i[(d > .35) & (h[stay[i], 2] < r[2]+.05)]]
                low.append(h[i].mean(0)-.05*own_normal(self.s.n[i]) if len(i) > 3 else r-[0, 0, .5])
            low = np.array(low)
            low = gaussian_filter1d(np.vstack([low, low[:-1][::-1]*[1, -1, 1]]), 5, axis=0, mode='nearest')[:len(low)]
            both = lambda p: np.vstack([p*[1, -1, 1], p[:-1][::-1]])
            self._rest = both(line), both(low)
        return self._rest

    def beside(self):
        """Share of white in the fur of the chin where the drawn skin of the lower lip ends, for each of its columns."""
        c = self.pale()
        stay = np.unique(self.s.q[self.lips()])
        stay = stay[(self.coat.up[stay] < 0) & (self.rig.h[stay, 0] > 6.5)]
        g, i = cKDTree(self.rig.h[stay]).query(self.rest()[1], k=24)
        k = gaussian_filter1d(c[stay[i]].mean(1), 2, mode='nearest')
        return np.r_[[k[0]]*EXT, k, [k[-1]]*EXT]

    @staticmethod
    def edges(angle):
        """The drawn lines of the upper and the lower lip, which meet in one corner."""
        rim = M.rim(); n = len(rim)
        U, L = rig.follow(rim, angle, False), rig.follow(rim, angle)
        end = 1-M.step(np.minimum(np.arange(n), np.arange(n)[::-1])/7)[:, None]
        return U+(L-U)*end/2, L+(U-L)*end/2

    def apron(self, angle):
        """The skin between the edge of the lower lip and the chin, as rows from the lip down: it turns over the lip into a level shoulder, then falls to the jaw (see the
        sections of the lower lip on the expression sheet)."""
        L = self.edges(angle)[1]
        A_, B_ = (rig.follow(p, angle) for p in self.rest())
        half = np.abs(L[:, 1]).max()
        open_ = self.parted(angle)
        wide = (.05+.47*M.step((1-np.abs(L[:, 1])/half)/.42))*open_          # where the lips still touch, the skin runs straight on
        wide = wide*(1-.25*np.exp(-(L[:, 1]/.6)**2))     # in the middle the bare rim falls more steeply to the dark patch
        o_ = open_[:, None]
        o, down = self.away(L), M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
        far = np.linalg.norm(A_-L, axis=1)[:, None]
        way = B_-A_; way /= np.linalg.norm(way, axis=1)[:, None]+1e-9
        a = L+(.03*o_-.10*(1-o_))*o+.02*down
        s = a+(.30*wide+.03*open_)[:, None]*o+(.10*wide+.02)[:, None]*down
        rows = [a, (a+s)/2-.02*down]
        for t in np.linspace(0, 1, 9):                  # one bend from the shoulder to the skin of the jaw
            h0, h1, h2, h3 = 2*t**3-3*t**2+1, t**3-2*t**2+t, 3*t**2-2*t**3, t**3-t**2
            rows.append(h0*s+h1*(.35+.55*o_)*far*(.45*o_*o+.89*down)+h2*A_+h3*.7*far*way)
        rows += [(A_+B_)/2, B_]
        return beyond(np.array([gaussian_filter1d(r-self.sunk(angle)*o, 1.5, axis=0, mode='nearest') for r in rows]))

    def hem(self):
        """Two lines on the skin of the closed head: where the skin that stays begins above the upper lip, a little inside it, and a little farther up. Four columns more behind each corner, as in `beyond`."""
        if not hasattr(self, '_hem'):
            h, up, q = self.rig.h, self.coat.up, self.s.q[self.lips()]
            e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
            e, many = np.unique(e, axis=0, return_counts=True)
            edge = np.unique(e[many == 1])
            flat = lambda p: p*[1, 0, 1]+np.abs(p)*[0, 1, 0]
            around = lambda p: np.arctan2(np.abs(p[:, 1]), p[:, 0]-9.)
            p = flat(h[edge])[(up[edge] >= 0) & (up[edge] < 1.2) & (h[edge, 0] > 8.4)]
            p = p[(p[:, 0] > 12.4) | (p[:, 1] > 1.7)]
            rim = M.rim(); half = rim[len(rim)//2:]              # front to left corner
            a = around(half); a = np.maximum.accumulate(a)
            at = np.r_[a, a[-1]+np.radians(np.array([.35, .7, 1.05, 1.4])*17)]
            of = around(p)
            line = np.array([np.average(p, axis=0, weights=np.exp(-((of-t)/.06)**2)+1e-12) for t in at])
            line[:, 2] = [np.quantile(p[np.argsort(np.abs(of-t))[:8], 2], .8) for t in at]          # the cut is jagged: up to its upper teeth
            line = gaussian_filter1d(np.vstack([line[:0:-1]*[1, -1, 1], line]), 2.5, axis=0, mode='nearest')[len(line)-1:]
            stay = np.unique(q); stay = stay[(up[stay] > .02) & (up[stay] < 2.5) & (h[stay, 0] > 8) & (h[stay, 1] > -.3)]
            tree, n = cKDTree(h[stay]), self.s.n
            low, high = [], []
            for r in line:
                i = stay[tree.query(r, k=6)[1]]
                low.append(r-.06*own_normal(n[i]))
                i = np.array(tree.query_ball_point(r, .8), int)
                d = h[stay[i]]-r
                i = stay[i[(d[:, 2] > .22) & (np.linalg.norm(d, axis=1) > .3)]]
                high.append(h[i].mean(0)-.10*own_normal(n[i]) if len(i) > 3 else r+[0, 0, .4])
            both = lambda p: (lambda p: np.vstack([p[::-1]*[1, -1, 1], p[1:]]))(gaussian_filter1d(np.array(p), 1.5, axis=0, mode='nearest'))
            self._hem = both(low), both(high)
        return self._hem

    def flap(self, angle):
        """The skin between the edge of the upper lip and the skin of the face, as rows from the lip up. Its last rows lie under the face."""
        U = beyond(Actor.edges(angle)[0][None])[0]
        low, high = (rig.follow(p, angle, False) for p in self.hem())
        out = Actor.away(U)
        rows = [U+.02*out]
        for t in (.2, .45, .72, 1.):
            rows.append(U+(low-U)*t+out*(.02+.05*np.sin(np.pi*t))*(1-t))
        rows += [(low+high)/2, high]
        return np.array(rows)-.45*(1-M.step((angle-4)/6))*out          # it comes out after its hair

    @staticmethod
    def inward(p, angle=M.FULL):
        """Which points, counted from the head, lie inside the line of the upper lip, open by `angle`, and not above it."""
        from shapely import contains_xy
        from shapely.geometry import Polygon
        U = Actor.edges(angle)[0]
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

    def apron_hair(self, rng):
        """The fur of that skin. In front of the slanting line below the corner it is white, behind it red; below the middle of the lip it is black, short and thin."""
        import fur
        g = self.apron(M.FULL)
        R, C = g.shape[:2]
        area = np.linalg.norm(np.cross(g[1:, :-1]-g[:-1, :-1], g[:-1, 1:]-g[:-1, :-1]), axis=2)
        n = int(52000*max(self.share, .3))
        c = rng.choice(area.size, n, p=area.ravel()/area.sum())
        i, j = np.unravel_index(c, area.shape)
        u, w = i+rng.random(n), j+rng.random(n)
        p = self.on_apron(g, u, w)[0]
        lip = g[0][np.clip(np.round(w).astype(int), 0, C-1)]
        d = np.linalg.norm(p-lip, axis=1)
        near_, beside_ = self.covered(p)
        white = self.chin_white(g, u/(R-1), w, p)*(1-near_)+beside_*near_+rng.normal(0, .10, n) > .5
        y = np.abs(p[:, 1])
        r = d/(.44*np.exp(-(y/.40)**2)+.02)
        dark = (y < 1.) & (rng.random(n) < 1-M.step((r-.70)/.80))
        bare = self.bare_rim()[np.clip(np.round(w).astype(int), 0, C-1)]
        in_ = M.step((d-bare)/.45)                      # 0 at the bare edge of the lip
        dark |= rng.random(n) < .6*(1-M.step((d-bare)/.09))         # a few short dark hairs beside it
        # Where the fur of the chin already covers it no dark hair comes out through the white.
        keep = (white | dark | (near_ < .3)) & ~(dark & (rng.random(n) < .12)) & (d > bare+rng.uniform(-.03, .03, n))
        long = np.where(dark, rng.uniform(.15, .27, n), rng.uniform(.34, .58, n)*(.55+.45*in_))
        long = np.where(white | dark, long, rng.uniform(.6, 1.1, n))
        t = np.linspace(0, 1, 9)
        shade = rng.random(n)
        tone = np.zeros((n, 9, 3))
        pick = lambda *k: fur.linear(np.array(k, float))
        W, K, T = pick((226, 214, 202), (248, 245, 240), (254, 254, 253)), pick((24, 20, 20), (34, 28, 28), (54, 46, 44)), pick((50, 22, 14), (112, 46, 23), (140, 62, 33))
        for m, c_ in ((white & ~dark, W), (dark, K), (~white & ~dark, T)):
            tone[m] = np.stack([np.interp(t, (0, .35, 1), c_[:, k]) for k in range(3)], 1)[None]
        low = (~white & ~dark)*M.step((d-.35)/.6)       # towards the throat the red darkens to black
        tone += (pick((14, 11, 12), (9, 8, 9), (26, 18, 15))[[0]*3+[1]*4+[2]*2][None]-tone)*(.92*low)[:, None, None]
        tone *= (.80+.24*shade)[:, None, None]
        radius = np.where(dark, .0030, .0036)[:, None]*(1-.85*t[None]**1.7)*rng.uniform(.8, 1.2, (n, 1))
        self._grown = [a[keep] for a in (u, w, long, rng.normal(0, .16, n), np.where(dark, rng.uniform(.10, .30, n), rng.uniform(.30, .75, n))*(.15+.85*in_)*np.where((w < EXT) | (w > C-1-EXT), .3, 1), rng.normal(0, .10, n), dark)]
        # The fur between the upper lip and the face continues that of the cheek and the muzzle: each hair is a copy of one that grows nearby.
        g = self.flap(M.FULL)
        m = int(34000*max(self.share, .3))
        area = np.linalg.norm(np.cross(g[1:, :-1]-g[:-1, :-1], g[:-1, 1:]-g[:-1, :-1]), axis=2)
        i, j = np.unravel_index(rng.choice(area.size, m, p=area.ravel()/area.sum()), area.shape)
        at = i+rng.random(m), j+rng.random(m)
        p = self.on_apron(g, *at)[0]
        pale = muzzle_edge(p)+rng.normal(0, .08, m) > 0
        line, wide, tint, seat = [], [], [], []
        for name in ('guard', 'middle', 'under'):
            q, w, c, *_ = self.hairs[name]
            i = np.flatnonzero(np.linalg.norm(own(q[:, 0])*[1, 0, 1]+np.abs(own(q[:, 0]))*[0, 1, 0]-[10.4, 2.6, -7.2], axis=1) < 3.2)
            i = np.setdiff1d(i, self.torn_hair(name))
            i = i[self.coat.up[self.hairs[name][3][i, 0]] > .1]
            to = np.linspace(0, q.shape[1]-1, 9); lo = np.minimum(to.astype(int), q.shape[1]-2); f = (to-lo)[None, :, None]
            line.append(own((q[i][:, lo]*(1-f)+q[i][:, lo+1]*f).reshape(-1, 3)).reshape(-1, 9, 3))
            wide.append(w[i][:, lo]); tint.append(c[i][:, lo])
        line, wide, tint = np.concatenate(line), np.concatenate(wide), np.concatenate(tint)
        light = tint.mean((1, 2)) > .35
        shape, red, thick = np.zeros((m, 9, 3)), np.zeros((m, 9, 3)), np.zeros((m, 9))
        for kind in (True, False):
            some, of = np.flatnonzero(pale == kind), np.flatnonzero(light == kind)
            i = of[cKDTree(line[of, 0]).query(p[some], k=60)[1][np.arange(len(some)), rng.integers(0, 60, len(some))]]
            shape[some], red[some], thick[some] = line[i]-line[i, :1], tint[i], wide[i]
        shape *= rng.uniform(.75, 1., m)[:, None, None]
        # No hair hangs into the open mouth: it is as long as it stays outside, and there is none on the edge itself.
        self._cut = np.stack([self.outside(self.on_apron(self.flap(a), *at)[0][:, None]+shape, a) for a in CUTS], 1)
        lip = g[0][np.clip(np.round(at[1]).astype(int), 0, g.shape[1]-1)]
        shape *= (np.linalg.norm(p-lip, axis=1) > .07)[:, None, None]
        self._red = *at, np.linalg.norm(shape[:, -1], axis=1), shape
        radius = np.vstack([radius[keep], thick])
        tone = np.vstack([tone[keep], red])
        zero = np.zeros((len(tone), 4), int)
        return self.apron_curves(M.FULL).astype('f'), radius.astype('f'), np.minimum(tone, 1).astype('f'), zero, zero.astype('f')

    def covered(self, p):
        """For points of the open head: how close they lie to the skin that stays below the lip (1 = upon it), and the share of white in the fur there. Hair that comes out through that fur has its colour."""
        c, h = self.coat, self.rig.h
        stay = np.unique(self.s.q[self.lips()])
        stay = stay[(c.up[stay] < 0) & (h[stay, 0] > 5.5)]
        gap, i = cKDTree(rig.follow(h[stay], M.FULL)).query(p, k=12)
        return 1-M.step((gap[:, 0]-.30)/.25), M.step((self.pale()[stay[i]].mean(1)-.25)/.4)

    def pale(self):
        """Share of white in the colour of the coat."""
        from coat import COLOURS
        return self.coat.colour[:, [COLOURS.index(k) for k in ('white', 'cream', 'strand', 'smoke', 'grey')]].sum(1)

    def chin_white(self, g, u, w, p):
        """Share of white in the fur of the skin below the lower lip, at the share `u` of the way to the chin, column `w`: up to the slanting line below the corner, and towards the chin like the fur there."""
        next_ = np.interp(w, np.arange(g.shape[1]), gaussian_filter1d(M.step((self.beside()-.25)/.4), 2, mode='nearest'))
        far_ = M.step((u-.10)/.70)
        back_ = np.minimum(np.interp(-p[..., 2], -REAR[:, 1], REAR[:, 0]), np.interp(np.abs(p[..., 1]), *UNDER_REAR))
        return np.maximum(M.step((p[..., 0]-back_+.12)/.30), next_*far_)

    def bare_rim(self):
        """How wide the lower lip is bare outside its dark roll, for each column of the skin below it: photographs of open mouths show a dark edge without fur, narrower at the corners."""
        y = np.abs(self.apron(M.FULL)[0][:, 1])
        return .04+.11*M.step((1-y/y.max())/.5)

    @staticmethod
    def on_apron(g, u, w):
        """Places on the skin at row `u`, column `w`, with the ways down it, along the lip and out of it."""
        i, j = np.minimum(u.astype(int), len(g)-2), np.minimum(w.astype(int), g.shape[1]-2)
        a, b = (u-i)[:, None], (w-j)[:, None]
        p = (g[i, j]*(1-b)+g[i, j+1]*b)*(1-a)+(g[i+1, j]*(1-b)+g[i+1, j+1]*b)*a
        unit = lambda v: v/(np.linalg.norm(v, axis=1)[:, None]+1e-9)
        T, S = np.gradient(g, axis=0), np.gradient(g, axis=1)
        k = np.round(u).astype(int).clip(0, len(g)-1), np.round(w).astype(int).clip(0, g.shape[1]-1)
        fall, side = unit(T[k]), unit(S[k])
        out = unit(np.cross(side, fall))
        mid = g.reshape(-1, 3).mean(0)
        out *= np.sign(np.mean((out*(Actor.away(p)-[0, 0, 1])).sum(1)))          # outwards and down
        return p, fall, side, out

    def _long(self, angle):
        """Share of its length that each of these hairs has with the mouth so far open."""
        w = self._grown[1]
        wide = np.interp(w-EXT, np.arange(len(M.rim())), self.parted(angle))
        k = np.clip(np.searchsorted(CUTS, angle), 1, len(CUTS)-1); f = np.clip((angle-CUTS[k-1])/(CUTS[k]-CUTS[k-1]), 0, 1)
        return np.r_[.3+.7*wide, M.step((angle-2.)/3.)*(self._cut[:, k-1]*(1-f)+self._cut[:, k]*f)]

    def apron_curves(self, angle):
        u, w, long, fan, rise, bend, dark = self._grown
        p, fall, side, out = self.on_apron(self.apron(angle), u, w)
        down = M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
        sag = np.where(dark, 1.3, .55)[:, None]
        q = [p]
        for t in np.linspace(0, 1, 9)[1:]:
            go = fall+out*(rise*(1-.55*t))[:, None]+side*(fan+bend*t)[:, None]+down*sag*t
            go /= np.linalg.norm(go, axis=1)[:, None]
            q.append(q[-1]+go*(long/8)[:, None])
        q = np.stack(q, 1)
        u, w, _, shape = self._red
        q = np.vstack([q, self.on_apron(self.flap(angle), u, w)[0][:, None]+shape])
        return back(q.reshape(-1, 3)).reshape(-1, 9, 3)

    def mouth(self, angle, tongue=0., lick=0.):
        """Teeth, gums, tongue, lips and lining: name -> vertices counted from the head, triangles."""
        out = {}

        def add(name, v, t):
            out.setdefault(name, []).append((np.asarray(v), np.asarray(t)))
        rows = {}
        for k, (v, _, t) in M.build(angle, tongue).items():
            if k == 'tongue0':                          # a round tip without the notch of the drawn one
                v = v.copy(); v[-21:] = v[-42:-21]*.35+v[-42:-21].mean(0)*.65+M.turn(np.array([[.10, 0, -.40]]), angle, np.zeros(3))
            if k[:6] == 'tongue':
                add('tongue', v, t)
            elif k[:2] in ('up', 'lo') and k not in ('upper', 'lower') and 'M2' not in k:          # the last molars lie behind the corner of the lips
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
        # The tip of the tongue on its way over the lip and the nose: a flat strip along the middle of the face.
        way_ = gaussian_filter1d(np.stack([np.interp(np.linspace(0, len(LICK)-1, 60), np.arange(len(LICK)), LICK[:, i]) for i in range(3)], 1), 4, axis=0, mode='nearest')
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way_, axis=0), axis=1))]
        u = np.sin(np.linspace(0, np.pi/2, 26))         # rows close together at the tip
        mid = np.stack([np.interp(u*(s[-1]*(.12+.88*lick) if lick else .01), s, way_[:, i]) for i in range(3)], 1)
        go = np.gradient(mid, axis=0); go /= np.linalg.norm(go, axis=1)[:, None]+1e-9
        face_ = np.c_[-go[:, 2], 0*go[:, 0], go[:, 0]]          # its upper side looks back at the face while it curls up
        half = (np.interp(u, (0, .45, .75, 1), (.60, .66, .74, .70))*np.sqrt(np.clip(1-np.clip((u-.66)/.34, 0, 1)**2, 0, 1))+.001)*(1 if lick else .01)
        if not lick:                                    # it waits below the other tongue
            mid = M.turn(np.tile([[10.5, 0, -8.3]], (26, 1))+np.outer(u, [.01, 0, 0]), angle); face_ = np.tile([[0, 0, 1.]], (26, 1))
        a_ = np.linspace(0, 2*np.pi, 41)
        thick = np.minimum(half/.45, 1)
        # Seen across: a flat pad with round edges that wraps a little round the nose, and a groove along the middle of both sides.
        body = [mid+np.outer(half*np.cos(t), [0, 1, 0])+face_*(thick*(.13*np.sign(np.sin(t))*np.abs(np.sin(t))**.7+.16*np.cos(t)**2-.045*np.sign(np.sin(t))*np.exp(-(np.cos(t)/.13)**2)))[:, None] for t in a_]
        add('tongue', *M.ribbon(*body)[:2])
        rim = M.rim()
        n = len(rim)
        U, L = self.edges(angle)
        # One lining from the lips to the throat: rings that run round the cheeks, over the palate and under the tongue. Their upper half stays with the skull, the lower one turns with the jaw.
        way = lambda q: (lambda s: s/s[-1])(np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        phi = np.r_[np.pi*(1-way(rim)), -np.pi*way(rim)]
        P, X = np.vstack([U, L[::-1]]), np.r_[rim[:, 0], rim[::-1, 0]]
        P = P-np.vstack([self.sunk(angle), self.sunk(angle)[::-1]])*self.away(P)
        c, s = np.cos(phi), np.sin(phi)
        inwards = np.c_[-.35*(X > 12.)-.10, -np.sign(P[:, 1])*np.minimum(np.abs(P[:, 1]), 1), .55*s]
        inwards /= np.linalg.norm(inwards, axis=1)[:, None]
        g = self.apron(angle)[:, EXT:-EXT]
        T, S_ = np.gradient(g, axis=0), np.gradient(g, axis=1)
        out_, down = self.away(L), M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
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
        skins = [(self.flap(angle), 1), (self.apron(angle), -1)]
        at, way_out = [], []
        for g, up in skins:
            m = np.cross(np.gradient(g, axis=1), np.gradient(g, axis=0)); m /= np.linalg.norm(m, axis=2)[..., None]+1e-9
            m *= np.sign((m*self.away(g.reshape(-1, 3)).reshape(g.shape)).sum(2).mean())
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
        op = self.parted(angle)[:, None]
        w = op*(.02+.075*M.step((1-np.abs(L[:, 1])/np.abs(L[:, 1]).max())/.75))[:, None]
        L_ = L; L = L-(.12*(1-op)+self.sunk(angle))*out_
        inner = L+.10*inwards[n:][::-1]
        v_ = .3+.7*op
        rows_ = [inner-.02*down, L-.055*v_*down+.25*w*inwards[n:][::-1], L-.06*v_*down+.35*w*out_, L-.02*down+w*out_, L+.05*down+1.15*w*out_, L+.12*down+.7*w*out_]
        rows_ = [gaussian_filter1d(r, 1.5, axis=0, mode='nearest') for r in rows_]
        add('gums', *M.ribbon(*rows_)[:2])
        add('apron', *M.ribbon(*self.apron(angle))[:2])
        # At the corner the skin of the cheek comes down to the lip: seen from the side fur, not the lining, ends there.
        add('flap', *M.ribbon(*self.flap(angle))[:2])
        # The edge of the upper lip: a narrow dark band over the line where the skin is cut.
        oU = self.parted(angle)
        n_ = np.c_[(U[:, 0]-10.8)/2.6, U[:, 1]/2.2, 0*U[:, 0]]; n_ /= np.linalg.norm(n_, axis=1)[:, None]+1e-9
        U = U-(.12*(1-oU[:, None])+self.sunk(angle))*n_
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
        if not up:                                      # the lower lip covers its teeth until the mouth is well open
            size *= .50+.50*M.step((angle/M.FULL-.15)/.35)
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
        tint = dict(teeth=((.74, .66, .52), .20), tongue=((.57, .20, .21), .22), gums=((.030, .019, .019), .36), apron=((.78, .72, .66), .6), ridge=((.45, .15, .145), .25), flap=((.10, .035, .016), .7), lining=((.36, .105, .10), .30))
        out = {}
        for k, (w, t) in self.mouth(1.).items():
            c = np.tile(tint[k][0], (len(w), 1))
            if k == 'lining':                           # dark at the lips and in the throat
                row = np.arange(len(w))//(2*len(M.rim())+1)
                c = c*np.interp(row, (0, 1, 2, 4, 9, 12, 14), (.08, .10, .35, .95, .75, .22, .04))[:, None]
            if k == 'apron':                            # pale under the white fur, dark at the lip and below its middle, red behind the corner
                g = w.reshape(-1, len(M.rim())+2*EXT, 3)
                d = np.linalg.norm(g-g[:1], axis=2)
                full = self.apron(M.FULL)
                rim_ = 1-M.step((np.linalg.norm(full-full[:1], axis=2)-self.bare_rim()[None])/.07)
                at = np.meshgrid(np.linspace(0, 1, len(full)), np.arange(full.shape[1]), indexing='ij')
                rear = 1-M.step((self.chin_white(full, *at, full)-.3)/.4)
                spot = 1-M.step((d/(.44*np.exp(-(g[..., 1]/.40)**2)+.02)-.95)/.45)
                for much, tone in ((rear, (.030, .014, .010)), (np.maximum(spot, rim_), (.035, .026, .025))):
                    c = c+(np.array(tone)-c)*much.reshape(-1, 1)
            if k == 'flap':
                full = self.flap(M.FULL)
                pale = M.step((muzzle_edge(full).reshape(-1, 1)+.10)/.20)
                c = c*.6*(1-pale)+np.array([.60, .575, .55])*pale
                c = c+(np.array([.035, .026, .025])-c)*(1-M.step((np.linalg.norm(full-full[:1], axis=2)-.05)/.05)).reshape(-1, 1)          # its edge belongs to the lip
            if k == 'tongue':                           # paler and rougher on top, deeper red in the groove and at the root
                g = np.random.default_rng(2)
                c = c*(1+g.normal(0, .035, len(c)))[:, None]
                tip = np.arange(len(c))-(len(c)-26*41)   # the one that licks the nose: rows across, one after another round its section
                j, i = np.divmod(np.maximum(tip, 0), 26)
                deep = np.exp(-(np.cos(j/40*2*np.pi)/.10)**2)
                c = np.where((tip >= 0)[:, None], c*np.stack([1.05-.12*deep-.10*(1-i/25), 1.05-.35*deep-.15*(1-i/25), 1.05-.32*deep-.12*(1-i/25)], 1), c)
            if k == 'teeth':                            # yellower towards the root
                c = c*np.array([1., .97, .93])
            out[k] = w, t, c, tint[k][1]
        return out

    def swallowed(self):
        """Which points of the skin of the head lie inside the lining of the open mouth."""
        if not hasattr(self, '_in'):
            n = 2*len(M.rim())+1
            ring = self.mouth(M.FULL)['lining'][0][:15*n].reshape(-1, n, 3)[1:]
            near, mid = ring.reshape(-1, 3), np.repeat(ring.mean(1), n, 0)
            p = np.where((self.coat.up >= 0)[:, None], rig.follow(self.rig.h, M.FULL, False), rig.follow(self.rig.h, M.FULL))
            self._in = np.zeros(len(p), bool)
            some = np.flatnonzero(np.linalg.norm(p-[9.5, 0, -8.8], axis=1) < 4.5)
            gap, i = cKDTree(near).query(p[some])
            self._in[some] = (((p[some]-near[i])*(mid[i]-near[i])).sum(1) > 0) & (gap < .8) & (p[some, 0] < 9.9)
        return self._in

    def torn_hair(self, layer):
        """Which hairs of a layer grow on faces that the open mouth leaves out."""
        if not hasattr(self, '_torn'):
            edge = np.unique(self.s.q[~self.lips()])
            gap = cKDTree(self.rig.h[edge]).query(self.rig.h, distance_upper_bound=1., workers=8)[0]
            lost = gap < np.where(self.coat.up >= 0, .10, np.where(self.within, .13, .05))       # and the lips are bare up to their edge
            lost |= self.between
            # The under side of the upper lip, inside its edge, is bare.
            from shapely import contains_xy
            from shapely.geometry import Polygon
            h, c = self.rig.h, self.coat
            lost |= contains_xy(Polygon(M.rim()[:, :2]).buffer(-.08), h[:, 0], h[:, 1]) & (c.up > -.3) & (c.up < 1.) & (c.m[:, 2] < -.30)
            self._torn = {k: np.flatnonzero(lost[h[3]].mean(1) > .4) if k not in ('whiskers', 'bristles', 'tufts', 'fans', 'apron') else np.zeros(0, int) for k, h in self.hairs.items()}
        return self._torn[layer]

    def cheek(self):
        """Share of the skin beside the teeth and deep in the mouth, which shows its inner side when the mouth opens."""
        c, h = self.coat, self.rig.h
        return ((c.up > -.85) & (c.up < .7) & self.within & (h[:, 0] > 8.5) & ((c.up < 0) | (c.m[:, 2] < -.45)) | self.swallowed()).astype(float)

    def lips(self):
        """Faces of the skin that stay when the mouth opens: not those that join the lips, nor the lining, for which the drawn mouth has its own surfaces."""
        q, c = self.s.q, self.coat
        up, x = c.up[q], self.rig.h[q][:, :, 0]
        torn = (up.min(1) < 0) & (up.max(1) >= 0) & (up.max(1) < 8) & (x.mean(1) > M.CORNER[0]-.1)
        h = self.rig.h
        wide = rig.follow(h, M.FULL)
        side = lambda p: np.linalg.norm(p[np.roll(q, -1, 1)]-p[q], axis=2)
        near = (np.abs(up) < 2.5).all(1) & (up.min(1) < 0) & (x.mean(1) > 8.)
        pulled = near & ((side(wide)/np.maximum(side(h), 1e-6)).max(1) > 2.6)
        pulled &= self.within[q].all(1)                   # the outer side of the lip stretches and stays
        # What lies behind the edge of the upper lip hides its teeth and gums.
        behind = (c.sunk > .08) & (c.up > -.02) & (c.up < 1.3) & (h[:, 0] > 6)
        # Nor may any skin hang between the lips.
        k = self.hollow(wide, M.FULL) & (c.up > -3) & (c.up < 0) & (h[:, 0] > 5.5)
        # Nothing of the skin hangs into the mouth.
        k |= self.cave(wide, M.FULL) & (h[:, 0] > 8.3) & (np.abs(c.up) < 3)
        k |= self.inward(rig.follow(h, M.FULL, False)) & (c.up > -.02) & (c.up < 1.) & (h[:, 0] > 11.)
        k |= (c.up < 0) & (c.up > -1.2) & (np.abs(h[:, 1]) < .95) & (h[:, 0] > 12.62)          # in front the drawn skin reaches back to one level line
        web = (x.mean(1) < M.CORNER[0]-.7) & (c.sunk[q].max(1) < .12) & ~c.lining[q].any(1)          # behind the corner the skin of the cheek runs on, however far it stretches
        pulled &= ~web
        self.between = k
        return ~(torn | pulled | behind[q].any(1) | (k[q].any(1) & ~(web & (up.min(1) < 0))) | c.lining[q].any(1))

    def solids(self, b, look, shift, maps):
        out = {}
        for k, (v, *_) in self.claws.items():           # claw_foreL0
            m = maps[self.beds[k]].mean(0)
            out[k] = v@m[:, :3].T+m[:, 3]
        self.shut, self.wide = look.shut, look.mouth
        head = self.rig.head(b)
        for k, (v, _) in self.mouth(max(look.mouth, OPEN), look.tongue, look.lick).items():
            out[k] = head(back(v))+shift if look.mouth > OPEN else None
        return out

    def eyes(self, b, look, shift):
        head = self.rig.head(b)
        out = []
        for (c, d, r), s in zip(animal.eyes(self.skin), (1, -1)):
            a, e = np.radians(look.gaze)
            z = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            y = np.array([[np.cos(e), 0, -np.sin(e)], [0, 1, 0], [np.sin(e), 0, np.cos(e)]])
            out.append((head(c)+shift, b.head.R@z@y@d, r))
        return out

    def pose(self, b, look, shift=(0, 0, 0), before=None):
        """Everything that moves, in this pose. `before` is the same one and two moments earlier: [(body, face, shift), ...]."""
        shift = np.asarray(shift, float)
        v, maps = self.rig.place(b, look)
        maps[:, :, 3] += shift.astype('f')
        old = None
        if before is not None:
            one, two = (self.rig.place(*x[:2])[1] for x in before)
            one[:, :, 3] += np.asarray(before[0][2], 'f'); two[:, :, 3] += np.asarray(before[1][2], 'f')
            old = 2*one-two                             # where steady motion would have brought the skin: hair lags only behind a change
        hairs = {}
        for k, (p, _, _, c, w) in self.hairs.items():
            if k == 'apron':                            # it grows on a skin that only the open mouth has
                if look.mouth > OPEN:
                    q = (self.rig.head(b)(self.apron_curves(look.mouth).reshape(-1, 3))+shift).reshape(p.shape)
                    hairs[k] = (q[:, :1]+(q-q[:, :1])*self._long(look.mouth)[:, None, None]).astype('f')
                else:
                    hairs[k] = np.zeros_like(p)-np.array([0, 0, 50], 'f')
                continue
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
            if look.mouth > OPEN:                        # hair of the parts that an open mouth does without
                i = np.flatnonzero(self.swallowed()[c[:, 0]])          # nor any hair within its lining
                q[i] = q[i][:, :1]+(q[i]-q[i][:, :1])*(1-M.step((look.mouth-3.)/7.))
                i = self.torn_hair(k)                    # it grows shorter as the lips part, so that nothing jumps
                q[i] = q[i][:, :1]+(q[i]-q[i][:, :1])*(1-self.parted_at(self.rig.h[c[i, 0]], look.mouth))[:, None, None]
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
                    i = i[out_ | self.cave(h, look.mouth).reshape(-1, 3).any(1)]
                    q[i] = q[i][:, :1]+(q[i]-q[i][:, :1])*(1-self.parted_at(self.rig.h[c[i, 0]], look.mouth))[:, None, None]
            hairs[k] = q
        solids = self.solids(b, look, shift, maps)
        solids['bridge'] = None
        if look.mouth > OPEN:                           # where the lips still touch, the shut skin stays: the gap grows from the middle to the corners
            q = self.s.q[~self.lips()]
            g = v[q]+shift
            gone = self.parted_at(self.rig.h[q.ravel()], look.mouth).reshape(q.shape).max(1) > .05
            g[gone] = g[gone][:, :1]
            solids['bridge'] = g.reshape(-1, 3)
        return v+shift, hairs, solids, self.eyes(b, look, shift)

    def shoot(self, state, camera, out, px, samples, **k):
        from studio import Studio, SHADES_SKIN
        v, hairs, solids, balls = state
        if self.studio is None:
            first = {k: (solids[k], q, t, r) for k, (_, q, t, r) in self.claws.items()}
            first.update({k: (w*0-[0, 0, 50], *more) for k, (w, *more) in self.within_mouth().items()})
            q = self.s.q[~self.lips()]
            tone = (self.coat.colour@fur.linear(np.array(SHADES_SKIN)))*(1-self.coat.dark[:, None])+np.array([.006, .005, .005])*self.coat.dark[:, None]
            first['bridge'] = self.s.v[q].reshape(-1, 3)-[0, 0, 50], np.arange(q.size).reshape(q.shape), tone[q].reshape(-1, 3), .5
            self.studio = Studio(self.s, self.coat, self.hairs, first, balls, samples, open_=self.lips(), cheek=self.cheek(), **k)
        self.studio.gape(solids['teeth'] is not None)
        if solids['teeth'] is not None:
            self.studio.blush(self.parted_at(self.rig.h, self.wide))
        self.studio.lids(self.shut)
        self.studio.move(*state)
        self.studio.shoot(camera, out, px)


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
        x.shoot(state, cam, out, px, samples, ground=0. if cam[2][2] > -.02 else None)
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
    for i in todo:
        t = i/clip.rate
        cam = clip.camera(t)
        part = out/f'{i:04}.part.png'
        x.shoot(x.pose(*clip.at(t), [clip.at(t-LAG), clip.at(t-2*LAG)]), cam, part, width/cam[4], samples, ground=0.)
        part.rename(out/f'{i:04}.png')
        if i % 10 == 0:
            say('frame', i)
    say('done')


if __name__ == '__main__':
    main(sys.argv)
