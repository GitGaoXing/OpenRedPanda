"""The animal for a web page that draws it live: any view, any moment of a clip, no pictures rendered beforehand.

    web.py OUT [CLIP ...]        writes OUT/model.json, still.bin.gz (surfaces and a part of the hair), fine.bin.gz (the other hair) and CLIP.bin.gz; `still` as a clip: no clips

The shape of every frame comes from the same code as the films. The frames of a clip are written as their mean and a few patterns of movement (principal components); a frame is the
mean plus a sum of patterns, which the page works out on the graphics chip. Each hair keeps its form relative to a small triangle of the surface it grows on and is carried by it.
"""
import gzip
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.cluster.vq import kmeans2
from scipy.spatial import cKDTree
import blend
import bamboo
import film
import food
import mesh
import fur
import motion
import poses as P
import rig
from lips import seam
from rig import Face
from coat import shadowed
from shape import back, own
from studio import SHADES_SKIN, eyeball

HAIRS = 60.                                             # pixels per centimetre for which the coat is dense enough
KEEP = dict(guard=(.55, 1), lone=(.7, 1), middle=(.28, .75), under=(.07, .38))       # share of the hairs of each layer that stay, on the body and on the head
FIRST = .3                                              # share of them in the file that every page loads; the others come after it
PATCHES = 420                                           # the coat is drawn by patches: only those in the picture, and only as many hairs of each as can be seen
DEEP = 3.                                               # centimetres: the deepest place in the coat that is told apart
POINTS = 5                                              # points of a hair
ANGLES = np.array([0, 1, 3, 6, 10, 15, 20, 26.])        # of the mouth, at which the length of the hairs around it is written down
CLIPS = dict(idle='idle', walk='walk_side', yawn='yawn', threat='threat', eat='eat', leaves='leaves', sleep='sleep', tilt='tilt', glance='glance')
RINGS = 40, 56
PLATES = 4                                              # slices of apple: the one in the hand and those on the ground
CLOSE = .012                                            # centimetres a frame may differ from the film, for 999 of 1000 points


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.round(255*np.where(c < .0031308, 12.92*c, 1.055*c**(1/2.4)-.055)).astype('u1')


def frames_of(p):
    """Axes of triangles (n, 3 corners, 3)."""
    a = p[:, 1]-p[:, 0]; a = a/np.linalg.norm(a, axis=1)[:, None]
    n = np.cross(a, p[:, 2]-p[:, 0]); n = n/np.linalg.norm(n, axis=1)[:, None]
    return np.stack([a, np.cross(n, a), n], 1)


class File:
    def __init__(self, path):
        self.path, self.parts, self.at, self.index = path, [], 0, {}

    def add(self, name, a):
        a = np.ascontiguousarray(a)
        gap = -self.at % 4
        self.parts.append(b'\0'*gap+a.tobytes())
        self.index[name] = dict(at=self.at+gap, type=a.dtype.str[1:], shape=list(a.shape))
        self.at += gap+a.nbytes

    def save(self):
        self.path.write_bytes(gzip.compress(b''.join(self.parts), 3))
        return self.index


class Web:
    def __init__(self):
        x = self.x = film.Actor(HAIRS, mesh.PLAIN)
        self.tight = np.maximum(self.stretched(), self.parting())
        x.thin(KEEP, self.tight)
        self.groups, self.at = {}, 0
        self.claws = list(x.claws)
        self.inside = x.within_mouth()
        s = x.s
        self.take('skin', len(s.v))
        for k in self.claws:
            self.take(k, len(x.claws[k][0]))
        for k, (w, *_) in self.inside.items():
            self.take(k, len(w))
        ball = RINGS[0]*RINGS[1]
        self.take('eyeL', ball); self.take('eyeR', ball)
        self.take('food', PLATES*len(food.points(0)))
        self.take('twig', bamboo.TWIGS*bamboo.count())

    def stretched(self):
        """Where the skin grows wide when the mouth opens or the eyes shut, 0 to 1: hair must be dense there."""
        x = self.x; q = x.s.q
        side = lambda p: np.linalg.norm(p[np.roll(q, -1, 1)]-p[q], axis=2).max(1)
        shut = side(x.rig.place(P.standing(), Face())[0])
        out = np.zeros((2, len(x.s.v)))
        for k, look in enumerate((Face(mouth=26.), Face(shut=(1, 1)))):
            far = np.clip((side(x.rig.place(P.standing(), look)[0])/np.maximum(shut, 1e-6)-1.25)/.5, 0, 1)
            np.maximum.at(out[k], q.ravel(), np.repeat(far, 4))
        self.lid = out[1]
        return out.max(0)

    def parting(self):
        """Where the hair runs apart, as in the whorl above the nose, 0 to 1: the skin would show there between thinned hairs."""
        s, w = self.x.s, self.x.coat.way
        w = w/(np.linalg.norm(w, axis=1)[:, None]+1e-9)
        far, i = cKDTree(s.v).query(s.v, k=40, distance_upper_bound=.45, workers=8)
        near = np.isfinite(far); i = np.where(near, i, 0)
        same = np.linalg.norm((w[i]*near[..., None]).sum(1), axis=1)/near.sum(1)
        return np.clip((.93-same)/.13, 0, 1)

    def take(self, name, n):
        self.groups[name] = self.at, n
        self.at += n

    def points(self, b, look, shift=(0, 0, 0)):
        """All points of all surfaces in a pose. The inside of the mouth is there also when the lips are shut; the page hides it then."""
        x, shift = self.x, np.asarray(shift, float)
        v, maps = x.rig.place(b, look)
        out = [v]
        for k in self.claws:
            m = maps[x.beds[k]].mean(0)
            out.append(x.claws[k][0]@m[:, :3].T+m[:, 3])
        head = x.rig.head(b)
        inside = x.mouth(max(look.mouth, film.OPEN), look.tongue, look.lick)
        out += [head(back(inside[k][0])) for k in self.inside]
        self.axes = []
        for c, d, r in x.eyes(b, look, np.zeros(3)):
            out.append(eyeball(c, d, r, *RINGS)[0]); self.axes.append(d)
        # Apple and bamboo are always there; the page draws each only in the clip that has it.
        out += getattr(b, 'food', None) or [food.points(0)]*PLATES
        out += getattr(b, 'twigs', None) or bamboo.ground()+bamboo.ground()[:1]
        return np.concatenate(out).astype('f')+shift.astype('f')

    # ------------------------------------------------------------ what does not move
    def surfaces(self, f):
        x = self.x; s, c, h = x.s, x.coat, x.rig.h
        n = self.at
        tone, extra, more = np.zeros((n, 3)), np.zeros((n, 4)), np.zeros((n, 4), 'f')
        rough = np.full(n, .5)
        # Skin: bare it has its own colour; under the fur it takes that of the undercoat, or it would shine through between the hairs.
        base = c.colour@fur.linear(np.array(SHADES_SKIN))
        base = base+(np.array([.006, .005, .005])-base)*c.dark[:, None]
        roots = np.concatenate([x.hairs[k][0][:, 0] for k in ('guard', 'middle', 'under')])
        tint = np.concatenate([x.hairs[k][2].mean(1) for k in ('guard', 'middle', 'under')])
        gap, i = cKDTree(roots).query(s.v, k=8, workers=8)
        furred = np.clip((.45-gap[:, 5])/.25, 0, 1)*np.clip((c.pad-.03)/.05, 0, 1)*(1-c.wet)*(1-self.lid)        # none on the pad of the nose, its nostrils and its groove
        down = tint[i].mean(1)
        light = np.clip((down@[.3, .6, .1]-.15)/.3, 0, 1)*(c.ear < .5)          # between white hairs it is not dark: they pass the light on
        tone[:len(s.v)] = base+(down*np.maximum(.42+.5*self.tight, .42+.45*light)[:, None]-base)*furred[:, None]
        rough[:len(s.v)] = .6-.18*c.dark-.22*c.wet
        left = s.v[:, 1] > 0
        extra[:len(s.v)] = np.c_[.5*np.clip((.07-c.pad)/.03, 0, 1)*(h[:, 0] > 11)+.5*c.nose, c.wet*left, c.wet*~left, 0*c.wet]
        more[:len(s.v), 2:] = h[:, 1:]                   # where the grain of the nose lies
        quads = {'skin': s.q}
        for k in self.claws:
            a, m = self.groups[k]; _, q, t, r = x.claws[k]
            tone[a:a+m], rough[a:a+m] = t, r
            quads.setdefault('claws', []).append(np.asarray(q)+a)
        for k, (_, q, t, r) in self.inside.items():
            a, m = self.groups[k]
            t = t*np.interp(self.inside[k][0][:, 0], (6.5, 9, 11.5), (.3, .7, 1))[:, None]       # little light comes to the back of the mouth
            tone[a:a+m], rough[a:a+m] = t, r
            quads.setdefault('mouth', []).append(np.asarray(q)+a)
        for j, k in enumerate(('eyeL', 'eyeR')):
            a, m = self.groups[k]
            i, t = np.meshgrid(np.linspace(0, np.pi, RINGS[0]), np.linspace(0, 2*np.pi, RINGS[1], endpoint=False), indexing='ij')
            more[a:a+m] = np.stack([np.cos(i), np.sin(i)*np.cos(t), np.sin(i)*np.sin(t), 0*i+j], -1).reshape(-1, 4)
            rough[a:a+m] = .05
            quads[k] = eyeball(np.zeros(3), np.array([1., 0, 0]), 1., *RINGS)[1]+a
        a, m = self.groups['food']
        t, r = food.tints()
        tone[a:a+m], rough[a:a+m] = np.tile(t, (PLATES, 1)), np.tile(r, PLATES)
        quads['food'] = np.concatenate([food.faces()+a+k*len(t) for k in range(PLATES)])
        a, m = self.groups['twig']
        t, r = bamboo.tints()
        tone[a:a+m], rough[a:a+m] = np.tile(t, (bamboo.TWIGS, 1)), np.tile(r, bamboo.TWIGS)
        quads['twig'] = np.concatenate([bamboo.faces()+a+k*len(t) for k in range(bamboo.TWIGS)])
        tri = lambda q: q if q.shape[1] == 3 else np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        faces, draws, at = [], {}, 0
        every = []
        for k, q in quads.items():
            q = [np.asarray(a) for a in q] if isinstance(q, list) else [q]
            every += q
            t = np.concatenate([tri(a) for a in q])
            draws[k] = [at, int(t.size)]; at += t.size
            faces.append(t)
        f.add('faces', np.concatenate(faces).astype('u4'))
        # The gap between the lips, as a strip from the edge of the upper to that of the lower one: the page looks into the mouth through it (live.js).
        a, b = seam(s.v, s.q).T
        t = tri(np.stack([a[:-1], a[1:], b[1:], b[:-1]], 1))
        f.add('gap', t.astype('u4').ravel())
        f.add('tone', np.c_[srgb(tone), np.round(255*np.clip(rough, 0, 1)).astype('u1')])
        f.add('extra', np.round(255*np.clip(extra, 0, 1)).astype('u1'))
        f.add('more', more)
        f.add('ring', self.ring(every).astype('u4'))
        return draws

    def ring(self, quads):
        """For the normal of each point: its two neighbours in one face and in the face across."""
        n = self.at
        own_, after, prior = [], [], []
        for q in quads:
            k = q.shape[1]
            for j in range(k):
                own_.append(q[:, j]); after.append(q[:, (j+1) % k]); prior.append(q[:, j-1])
        o, a, p = (np.concatenate(t) for t in (own_, after, prior))
        order = np.argsort(o, kind='stable'); o, a, p = o[order], a[order], p[order]
        first = np.searchsorted(o, np.arange(n)); has = first < np.searchsorted(o, np.arange(n), 'right')
        first = np.minimum(first, len(o)-1)
        out = np.zeros((n, 4), int)
        out[:, 0], out[:, 1] = a[first], p[first]
        mid = self.rest[a]+self.rest[p]-2*self.rest[o]
        face = np.einsum('ij,ij->i', mid, mid[first[o]])
        across = np.lexsort((face, o))                  # the face that points away most comes first
        out[:, 2], out[:, 3] = a[across][first], p[across][first]
        out[~has] = np.arange(n)[~has, None]
        return out

    # ------------------------------------------------------------ hair
    def hair(self, f, more):
        x = self.x; s, h = x.s, x.rig.h
        rng = np.random.default_rng(3)
        rest = self.rest
        at = np.linspace(0, 1, POINTS)
        # Hair that belongs to an ear goes with one wide triangle of it, for the ear is stiff.
        ear = {}
        for side in (1, -1):
            i = np.flatnonzero((x.rig.pinna > .995) & (h[:, 1]*side > 0) & (x.coat.ear > .5))
            p = rest[i]; a = p[:, 2].argmin(); b = np.linalg.norm(p-p[a], axis=1).argmax()
            c = np.linalg.norm(np.cross(p-p[a], p[b]-p[a]), axis=1).argmax()
            ear[side] = i[[a, b, c]]
        beside = self.ring([s.q])[:, :2]
        out = {k: [] for k in ('corner', 'point', 'root', 'middle', 'tip', 'long')}
        most = 9.
        sizes = {}
        # The hairs near the mouth grow shorter as it opens, just as in the films.
        long_ = {k: np.ones((len(v[0]), len(ANGLES))) for k, v in x.hairs.items()}
        for j, a in enumerate(ANGLES):
            b, look = P.standing(), Face(mouth=a)
            _, now, _, _ = x.pose(b, look)
            _, maps = x.rig.place(b, look)
            for k, (p, _, _, c, w) in x.hairs.items():
                if a > film.OPEN and k not in ('whiskers', 'bristles', 'tufts', 'fans'):
                    q = rig.carry(p[:, [0, -1]], c, w, maps)
                    d, e = q[:, 1]-q[:, 0], now[k][:, -1]-now[k][:, 0]
                    long_[k][:, j] = np.clip((d*e).sum(1)/np.maximum((d*d).sum(1), 1e-9), 0, 1)
        _, laid, _, _ = x.pose(P.standing(), Face())     # the hair grows on raised ears; here it is kept as it lies on ears at rest
        for k in ('whiskers', 'bristles', 'tufts', 'fans', 'guard', 'lone', 'middle', 'under'):
            grown, w, t, c, share = x.hairs[k]
            p = laid[k]
            m = len(p)
            if k in ('tufts', 'fans'):
                corner = np.where((p[:, 0, 1] > 0)[:, None], ear[1], ear[-1])
            elif k in ('whiskers', 'bristles'):
                corner = np.c_[c[:, 0], beside[c[:, 0]]]
            else:
                corner = c[:, :3]
            tri = rest[corner]
            F, o = frames_of(tri), tri.mean(1)
            place = at*(p.shape[1]-1)
            lo = np.minimum(place.astype(int), p.shape[1]-2); g = (place-lo)[None, :, None]
            q = p[:, lo]*(1-g)+p[:, lo+1]*g
            under = self.buried((grown[:, lo]*(1-g)+grown[:, lo+1]*g)[:, [0, 2, 4]], k)
            q = np.einsum('nij,nkj->nki', F, q-o[:, None])
            good = np.isfinite(q).all((1, 2)) & (np.abs(q).max((1, 2)) < most) & (np.linalg.norm(p[:, -1]-p[:, 0], axis=1) > 1e-3)
            share_ = .5+.35*np.clip((t.mean(1)@[.3, .6, .1]-.3)/.3, 0, 1)[:, None, None]         # a white hair has little colour of its own: on the edge of the brow it takes on the brown around it
            in_ear = (x.coat.ear[c[:, 0]] > .5)[:, None, None]
            crowd, plain = self.among(grown[:, 0], t, k)
            share_ = share_*(1-np.clip(x.coat.rings[c[:, 0]].astype(float), 0, 1))[:, None, None]          # on the tail the colour changes along each hair: the mean of whole hairs would wash the rings out
            t = np.where(in_ear, .4*t+.6*plain[:, None], (1-share_)*t+share_*np.sqrt(t*crowd[:, None]))            # in an ear, white runs into grey softly: there it is the mean of the colours
            if k == 'tufts':                            # no light comes through a hair from behind on the page: the dark ones on the outer side of the lock would look like a gap below the ear, those beside the brown fur too pale
                deep = shadowed(np.abs(own(grown[:, grown.shape[1]//4]))*[1, 1, 0]+own(grown[:, grown.shape[1]//4])*[0, 0, 1])[:, None, None]
                t = (t+.45*np.maximum(np.median(t, 0)-t, 0)*(1-np.minimum(2*deep, 1)))*(1-.6*deep)
            tone = [srgb(t[:, a:b].mean(1)) for a, b in ((0, 2), (p.shape[1]//2-1, p.shape[1]//2+1), (-3, None))]
            kind = np.full((m, 1), {'whiskers': 255, 'bristles': 255}.get(k, {'tufts': 128, 'fans': 110}.get(k, 0)), 'u1')
            order = rng.permutation(np.flatnonzero(good))
            out['corner'].append(corner[order].astype('u4'))
            extra = np.c_[w.max(1)/.05, under/DEEP, rng.random(m)]                # greatest radius, how deep in the coat at root, middle and tip, and a chance
            out['point'].append(np.round(np.concatenate([q/most, extra[..., None]], 2)[order]*32767).clip(-32767, 32767).astype('i2'))
            for name, tint in zip(('root', 'middle', 'tip'), tone):
                out[name].append(np.c_[tint, kind][order])
            out['long'].append(np.round(255*long_[k][order]).astype('u1'))
            sizes[k] = len(order)
        fixed = sum(sizes[k] for k in ('whiskers', 'bristles', 'tufts', 'fans'))
        out = {k: np.concatenate(v) for k, v in out.items()}
        # Patches of the coat, and in each the hairs by chance, so that any first part of them covers it evenly.
        some = rng.choice(len(s.v), 30000, replace=False)
        seat = kmeans2(np.c_[rest[some], 2.5*s.n[some]].astype('f8'), PATCHES, minit='++', seed=4, iter=12)[0]
        of = cKDTree(seat).query(np.c_[rest[out['corner'][fixed:, 0]], 2.5*s.n[out['corner'][fixed:, 0]]], workers=8)[1]
        chance = rng.random(len(of))
        first = chance < FIRST
        patches, order = [], [[np.arange(fixed)], []]
        by = np.lexsort((chance, of)); edge = np.searchsorted(of[by], np.arange(PATCHES+1))
        at0, at1 = fixed, 0
        for k in range(PATCHES):
            i = by[edge[k]:edge[k+1]]
            if not len(i):
                continue
            root = rest[out['corner'][fixed+i, 0]]; mid = root.mean(0)
            v0 = int(out['corner'][fixed+i[np.linalg.norm(root-mid, axis=1).argmin()], 0])
            n0 = int(first[i].sum())
            patches.append([v0, round(float(np.linalg.norm(root-rest[v0], axis=1).max()), 2), at0, n0, at1, len(i)-n0])
            order[0].append(fixed+i[:n0]); order[1].append(fixed+i[n0:])
            at0 += n0; at1 += len(i)-n0
        for file, i in zip((f, more), map(np.concatenate, order)):
            for k, v in out.items():
                file.add('hair_'+k, v[i].reshape(len(i), -1) if k != 'corner' else v[i])
        return dict(sizes=sizes, fixed=fixed, count=at0, more=at1, most=most, thick=.05, deep=DEEP, patches=patches, angles=ANGLES.tolist())

    def among(self, root, tint, name):
        """Mean colour of the hairs around each hair. The light in a coat has passed through many of them: half the colour of a hair is that of its neighbours, so a pale one among dark ones looks dark. And the plain mean of the nearest ones."""
        if name in ('whiskers', 'bristles'):
            return tint.mean(1), tint.mean(1)
        if not hasattr(self, 'crowd'):
            h = [self.x.hairs[k] for k in ('guard', 'middle', 'under', 'tufts', 'fans')]
            at, of = np.concatenate([a[0][:, 0] for a in h]), np.concatenate([a[2].mean(1) for a in h])
            i = np.random.default_rng(2).choice(len(at), min(len(at), 500000), replace=False)
            self.crowd = cKDTree(at[i]), of[i]
        tree, of = self.crowd
        plain, thick = np.empty((2, len(root), 3))
        for a in range(0, len(root), 200000):
            near = of[tree.query(root[a:a+200000], k=64, workers=10)[1]]           # light goes further in pale fur: more neighbours count there
            plain[a:a+200000], thick[a:a+200000] = near[:, :16].mean(1), np.exp(np.log(near+.004).mean(1))-.004
        # In pale fur the light passes so many hairs that a few brown ones dim it all: there what they swallow adds up.
        pale = np.clip((plain@[.3, .6, .1]-.12)/.2, 0, 1)[:, None]
        return plain*(1-pale)+thick*pale, plain

    def buried(self, p, name):
        """How far points of hairs lie below the outside of the coat, in centimetres: the light of the sky reaches them through that much hair."""
        x = self.x
        if name in ('whiskers', 'bristles', 'tufts', 'fans'):
            much = dict(tufts=.45, fans=.3).get(name, 0.)
            return np.tile(much*np.array([1, .5, 0]), (len(p), 1))
        v, n = x.s.v, x.s.n
        if not hasattr(self, 'top'):
            rng = np.random.default_rng(1)
            q = np.concatenate([h[0][:, [-1, -3]].reshape(-1, 3) for h in (x.hairs['guard'],)])
            q = q[rng.random(len(q)) < .35]
            self.near = cKDTree(v)
            i = self.near.query(q, workers=10)[1]
            high = np.einsum('ij,ij->i', q-v[i], n[i])
            i = cKDTree(q).query(v, k=40, workers=10)[1]
            self.top = np.percentile(high[i], 85, axis=1)
        i = self.near.query(p.reshape(-1, 3), workers=10)[1]
        high = np.einsum('ij,ij->i', p.reshape(-1, 3)-v[i], n[i])
        return np.clip(self.top[i]-np.maximum(high, 0), 0, DEEP).reshape(len(p), -1)

    # ------------------------------------------------------------ what moves
    def clip(self, name, path):
        c = motion.CLIPS[CLIPS[name]]
        n = round(c.long*c.rate)
        X, info, bones, eyes = np.zeros((n, 3*self.at), 'f'), [], [], []
        line = blend.skeleton(self.x.rig)
        ends = np.array([[a, e] for _, _, a, e in line[:self.x.rig.w.shape[1]]])        # without ears and helper bones
        middle, head = [], []
        on = (self.x.rig.h[:, 0] > 6)*np.bincount(self.x.s.q.ravel(), np.repeat(self.x.s.area, 4), len(self.x.s.v)); on /= on.sum()      # centre of the head: by area, not by count of points
        for i in range(n):
            b, look, shift = c.at(i/c.rate)
            eats = next((group for k, group in (('food', 'food'), ('twigs', 'twig')) if hasattr(b, k)), None)
            p = self.points(b, look, shift)
            X[i] = p.ravel()
            T = rig.matrices(b, self.x.rig.rest)[:len(ends)]
            bones.append(np.einsum('nij,nkj->nki', T[:, :, :3], ends)+T[:, None, :, 3]+np.asarray(shift, float))
            eyes.append(self.axes)
            info.append([look.mouth, *look.shut, 0])
            skin = p[:len(self.x.s.v)]
            middle.append((skin.min(0)+skin.max(0))/2); head.append(on@skin)
        flat = X.reshape(n, -1, 3)[:, :len(self.x.s.v)]
        speed = 0.
        if name == 'walk':                              # how fast the ground runs by: points of the paws that stand
            d = np.roll(flat, -1, 0)-flat
            still = (flat[..., 2] < .8) & (np.abs(d[..., 2]) < .004)
            speed = float(-np.median(d[..., 0][still])*c.rate)
        mean = X.mean(0)
        X -= mean
        G = (X@X.T).astype(float)
        e, U = np.linalg.eigh(G); U = U[:, ::-1]
        for k in range(4, min(n, 64)+1, 2):
            B = (U[:, :k].T@X.astype('f8')).astype('f') if k == 4 else np.vstack([B, (U[:, k-2:k].T@X.astype('f8')).astype('f')])
            if k % 4 and k < min(n, 64)-1:
                continue
            some = X[::max(1, n//40)].reshape(-1, self.at, 3)
            off = np.linalg.norm(some-(U[::max(1, n//40), :k].astype('f')@B).reshape(some.shape), axis=2)
            worst = np.percentile(off, 99.9)
            if worst < CLOSE:
                break
        size = np.abs(B).max(1)
        f = File(path)
        f.add('mean', mean.reshape(-1, 3))
        q = np.round(B/size[:, None]*32767).astype('i2').reshape(k, -1, 3)
        f.add('pattern', np.concatenate([q, np.zeros_like(q[..., :1])], 2))
        f.add('weight', (U[:, :k]*size/32767).astype('f'))
        f.add('look', np.array(info, 'f')); f.add('eyes', np.array(eyes, 'f')); f.add('bones', np.array(bones, 'f'))
        calm = lambda p: gaussian_filter1d(np.array(p), 14, axis=0, mode='wrap').astype('f') if name in ('threat', 'glance') else np.tile(np.mean(p, 0), (n, 1)).astype('f')
        f.add('middle', calm(middle)); f.add('head', calm(head))
        parts = f.save()
        print(f'{name}: {n} frames, {k} patterns, 999 of 1000 points within {worst*10:.2f} mm, farthest {off.max()*10:.1f} mm, ground {speed:.1f} cm/s, {path.stat().st_size/1e6:.1f} MB', flush=True)
        return dict(frames=n, rate=c.rate, patterns=k, speed=speed, food=eats, parts=parts)


def main(out, *names):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    say = lambda *a: print(*a, round(time.time()-t0, 1), 's', flush=True)
    w = Web(); say('dressed')
    w.rest = w.points(P.standing(), Face())
    kept = out/'model.json'
    old = json.loads(kept.read_text()) if kept.exists() and names else dict(clips={})
    f = File(out/'still.bin.gz')
    draws = w.surfaces(f)
    fine = File(out/'fine.bin.gz')
    hair = w.hair(f, fine); say('hair', hair['sizes'], 'more', hair['more'])
    parts, finer = f.save(), fine.save(); say('written', *(f'{k.path.stat().st_size/1e6:.1f} MB' for k in (f, fine)))
    clips = old['clips']
    for name in [k for k in names if k in CLIPS] if names else CLIPS:
        clips[name] = w.clip(name, out/f'{name}.bin.gz'); say(name)
    kept.write_text(json.dumps(dict(points=w.at, skin=len(w.x.s.v), draws=draws, hair=hair, parts=parts, finer=finer, clips=clips, version=int(time.time()))))
    say('done')


if __name__ == '__main__':
    main(*sys.argv[1:])
