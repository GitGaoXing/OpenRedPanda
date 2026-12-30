"""Fur of the adult red panda: guard hairs in wisps, lone guard hairs, a middle layer and underfur, grown from the skin.

Guide paths march over the skin along the direction field. Every hair follows the paths next to its root, rises to the
depth of its layer and is drawn towards the middle of its lock. The style is given for the flank; elsewhere it scales with
the length and depth of the coat. Lengths are centimetres.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from coat import COLOURS


@dataclass
class Layer:
    """One kind of hair. Pairs are mean and spread between hairs."""
    density: float          # hairs per square centimetre
    length: tuple
    depth: float            # height of the tip above the skin
    radius: float
    gather: tuple           # pull towards the middle of the lock at the tip, least and most
    wave: tuple             # sideways amplitude and wave length
    vary: float = .2        # spread of brightness between hairs
    points: int = 12
    stray: float = .04      # share of hairs outside any lock
    yaw: float = 4.         # degrees
    close: float = 1.15     # how early along the hair the pull towards the lock acts: small is early
    shape: tuple = ((0, .5, .8, .92, 1), (.7, .8, 1, .85, .2))  # radius along the hair: thickest near the end


@dataclass
class Locks:
    density: float
    yaw: float              # spread of direction, degrees
    lift: float             # spread of depth
    length: float           # spread of length
    bend: float = 0.        # spread of the turn between root and tip, degrees
    pull: float = 0.        # towards the larger lock
    tone: float = .10       # spread of brightness


LONG, DEEP = 2.7, 1.95      # guard hair and coat depth on the flank, to which the style refers
STYLE = dict(
    large=Locks(2.0, 6, .12, .05, 8),
    small=Locks(34., 24, .40, .10, 30, .15, .34),
    layers=dict(
        guard=Layer(320, (2.7, .33), 1.95, .0033, (.72, .97), (.026, 1.9), yaw=8, close=.45),
        lone=Layer(26, (2.8, .25), 2.05, .0046, (.1, .5), (.06, 1.7), vary=.35, yaw=11),
        middle=Layer(420, (2.4, .25), .90, .0026, (.3, .7), (.05, 1.4), points=9, yaw=10),
        under=Layer(1500, (1.9, .3), .85, .0020, (.1, .5), (.07, .7), points=10, stray=.2, yaw=14)))

# Colours as shown on a screen: a guard hair at the shares ALONG of its length, then the underfur at root and tip.
ALONG = 0, .66, .82, .92, 1
SHADES = dict(
    rust=[(36, 14, 11), (106, 25, 11), (168, 43, 14), (176, 56, 20), (168, 63, 28), (40, 28, 25), (64, 36, 28)],
    maroon=[(22, 12, 10), (43, 15, 10), (70, 22, 13), (106, 38, 21), (122, 52, 33), (27, 21, 20), (37, 26, 23)],
    black=[(14, 11, 12), (7, 6, 8), (7, 6, 8), (9, 8, 10), (15, 13, 16), (16, 13, 14), (14, 11, 12)],
    white=[(226, 217, 208), (245, 240, 235), (252, 250, 248), (254, 253, 252), (254, 254, 253), (242, 236, 230), (250, 247, 243)],
    cream=[(182, 156, 128), (203, 180, 152), (214, 194, 168), (223, 207, 184), (233, 221, 203), (189, 166, 141), (205, 183, 158)],
    orange=[(72, 33, 20), (132, 52, 22), (182, 80, 34), (234, 134, 66), (244, 176, 116), (66, 42, 31), (104, 62, 42)],
    pale=[(66, 35, 26), (160, 76, 47), (218, 126, 80), (244, 158, 104), (240, 178, 130), (104, 72, 59), (162, 106, 79)],
    ring=[(42, 20, 17), (98, 30, 22), (156, 54, 36), (212, 92, 60), (228, 128, 94), (52, 38, 34), (80, 52, 44)],
    sand=[(132, 90, 56), (190, 136, 82), (226, 174, 112), (246, 206, 148), (251, 228, 186), (142, 104, 72), (190, 144, 100)],
    grey=[(92, 84, 82), (120, 111, 107), (146, 137, 132), (170, 161, 156), (188, 180, 174), (92, 84, 82), (126, 117, 113)],
    smoke=[(20, 17, 16), (52, 46, 42), (98, 88, 79), (158, 144, 130), (216, 202, 187), (24, 20, 19), (66, 58, 52)],
    gold=[(40, 19, 9), (106, 54, 18), (186, 108, 46), (244, 176, 92), (252, 212, 140), (42, 23, 13), (82, 45, 22)],
    russet=[(26, 10, 6), (64, 19, 7), (100, 32, 9), (114, 40, 11), (120, 46, 15), (32, 20, 16), (52, 26, 17)],
    strand=[(243, 241, 240), (252, 251, 250), (254, 254, 254), (254, 254, 254), (254, 254, 254), (240, 238, 237), (250, 249, 248)],
    tear=[(24, 12, 10), (50, 19, 12), (78, 30, 17), (108, 46, 25), (124, 58, 33), (32, 22, 19), (44, 28, 22)])
LONE = 0, .55, .72, .86, 1
BELOW = .76  # brightness of the hair under the guard hairs, in red fur only: the gaps between wisps look dark
PALE = .70, .89  # tail: which part of its shade a pale hair shows from root to end. Beiguo's pale rings are an even orange tan; hairs dark below and bright at the end would drown the dark rings along the edge
RED = 'rust', 'maroon', 'orange', 'ring', 'tear', 'gold', 'russet'
STEADY = dict(strand=.9, white=.45, cream=.4, sand=.7, grey=.5)     # light hair varies less in brightness from hair to hair
SMOOTH = .3  # share of its length over which the direction of the hair is averaged


def linear(c):
    c = np.asarray(c, float)/255
    return np.where(c < .04045, c/12.92, ((c+.055)/1.055)**2.4)


def table(layer, steps=128):
    """Colour of a hair of this layer, for every entry of COLOURS, at `steps` places from root to tip."""
    s, out = np.linspace(0, 1, steps), []
    for name in COLOURS:
        c = linear(SHADES[name])
        if layer == 'under':
            at, c = (0, 1), c[5:]
        elif layer == 'middle':
            at, c = (0, .6, 1), c[:3]*[[1], [1.1], [1.1]]
        elif layer == 'lone':
            at, c = LONE, np.vstack([c[:1], c[1:5]*[[1.3], [1.5], [1.25], [1.15]]])
        else:
            at, c = ALONG, c[:5]
        c = c*(BELOW if name in RED and layer in ('middle', 'under') else 1)
        out.append(np.stack([np.interp(s, at, c[:, k]) for k in range(3)], -1))
    return np.array(out)


def facing(v, q, n, deep):
    """Normals of the base of the outer coat and the area of its faces. Where it lies on the skin the normals are those of the skin."""
    f = np.cross(v[q[:, 2]]-v[q[:, 0]], v[q[:, 3]]-v[q[:, 1]])
    out = np.stack([np.bincount(q.ravel(), np.repeat(f[:, k], 4), len(v)) for k in range(3)], 1)
    out /= np.linalg.norm(out, axis=1)[:, None]+1e-12
    out = n+np.clip(deep/.2, 0, 1)[:, None]*(out-n)
    return out/(np.linalg.norm(out, axis=1)[:, None]+1e-12), np.linalg.norm(f, axis=1)/2


class Skin:
    """Surface of the skin with everything hair needs: `depth`, `length`, direction and colours at each vertex."""
    def __init__(self, vertices, quads, normals, area, coat):
        self.v, self.q, self.n, self.area = vertices, quads, normals, area
        # Hair is laid out on the base of the outer coat, `deep` above the skin, and goes on from there straight down to its root: so what one sees does not depend on how lean the body below is.
        self.deep = coat.deep
        self.base = vertices + self.deep[:, None]*normals
        vertices, normals, self.wide = self.base, *facing(self.base, quads, normals, self.deep)
        self.rise = normals
        self.depth, self.length, self.colour, self.bare = coat.depth, coat.length, coat.colour, coat.bare.astype(float)
        self.beyond = coat.beyond
        self.wider = np.ones(len(quads))                  # how many times as large each face grows when the lids shut: it needs as many more hairs
        self.calm, self.free, self.gather, self.fine = coat.calm, coat.free, coat.gather, coat.fine
        self.mixed, self.uneven, self.ragged = coat.mixed, coat.uneven, coat.ragged
        self.rings, self.along, self.banded = coat.rings.astype(float), coat.along, coat.banded
        self.tree = cKDTree(vertices)
        # Hair bridges creases: its direction and the normal it rises along vary over a share of its length, not over a grid
        # cell. They are averaged on a thinned set of points and read back from the nearest ones.
        cell = np.where(coat.length < 1.6, .11, .22)
        _, some = np.unique(np.column_stack([cell > .2, np.floor(vertices/cell[:, None])]).astype('i4'), axis=0, return_index=True)
        p, n, value = vertices[some], normals[some], np.hstack([normals, coat.way])[some]
        wide = np.clip(SMOOTH*coat.length[some], .10, 1.)
        gap, i = cKDTree(p).query(p, k=72, workers=8)
        w = np.exp(-(gap/wide[:, None])**2)*np.clip(np.einsum('ijk,ik->ij', n[i], n)+.3, 0, 1)
        w = (w/w.sum(1)[:, None]).astype('f')
        for _ in range(4):
            value = np.einsum('ij,ijk->ik', w, value[i])
        gap, i = cKDTree(np.hstack([p, .5*n])).query(np.hstack([vertices, .5*normals]), k=4, workers=8)
        w = 1/(gap+.02)**2
        value = np.einsum('ij,ijk->ik', w/w.sum(1)[:, None], value[i])
        self.up, self.way = value[:, :3]/(np.linalg.norm(value[:, :3], axis=1)[:, None]+1e-9), value[:, 3:]
        self.size = np.clip(self.length/LONG, .06, 2)     # length of the coat against the flank

    def roots(self, density, rng, power, most, seen=None, more=1.):
        """Random points, denser where the coat is shorter: `size` to the `power`, at most `most` times as many, times `more`."""
        rate = (more*np.ones(len(self.v)))[self.q].mean(1)*np.clip(self.size**power, .6, most)[self.q].mean(1)*self.wide*self.wider*density*(self.bare[self.q].mean(1) < .4)*(self.beyond[self.q].max(1) > 0)
        if seen is not None:
            rate = rate*seen
        f = np.repeat(np.arange(len(self.q)), rng.poisson(rate))
        s, t = rng.random((2, len(f)))
        c, w = self.q[f], np.stack([(1-t)*(1-s), (1-t)*s, t*s, t*(1-s)], 1)
        k = (w*self.beyond[c]).sum(1) > 0                # the edge of the nose runs across the faces: each hair asks for itself
        return Roots(c[k], w[k], self)

    def land(self, p):
        """Nearest point of the skin, the direction hair rises in and the direction it lies in."""
        gap, i = self.tree.query(p, k=4, workers=8)
        w = 1/(gap+1e-4)**2
        w /= w.sum(1)[:, None]
        mix = lambda a: np.einsum('ij,ijk->ik', w, a[i])
        unit = lambda a: a/(np.linalg.norm(a, axis=1)[:, None]+1e-9)
        n, up, way = unit(mix(self.rise)), unit(mix(self.up)), mix(self.way)
        off = np.einsum('ij,ij->i', w, np.einsum('ijk,ijk->ij', p[:, None]-self.base[i], self.rise[i]))
        return p-off[:, None]*n, up, unit(way-np.einsum('ij,ij->i', way, up)[:, None]*up)


class Roots:
    """Points on the skin, and the values of the skin at them."""
    def __init__(self, corners, weights, skin):
        self.c, self.w, self.skin = corners, weights, skin
        self.p, self.n = self.at(skin.base), self.at(skin.rise)
        self.foot = self.at(skin.v)
        self.size, self.depth = self.at(skin.size), self.at(skin.depth)

    def __len__(self):
        return len(self.c)

    def at(self, a):
        return np.einsum('ij,ij...->i...', self.w, a[self.c])

    def key(self):
        """Place and facing, so that points on the two sides of an ear or of a toe are not neighbours."""
        return np.hstack([self.p, .8*self.n])


class Paths:
    """Ways along the skin from guide roots; hairs between them follow a mix of the nearest ones."""
    def __init__(self, skin, density, reach, rng, seen, step=.3):
        root = skin.roots(density, rng, -2, 14, seen)
        p, n, go = skin.land(root.p)
        self.root, self.step = p, step*root.size
        way, up = [p], [n]
        for _ in range(int(np.ceil(reach/step))):
            p, n, go = skin.land(p+self.step[:, None]*go)
            way.append(p); up.append(n)
        self.way, self.up = np.stack(way, 1).astype('f'), np.stack(up, 1).astype('f')
        self.tree = cKDTree(root.key())

    def follow(self, key, along):
        """Displacement, normal and direction of the path after travelling `along` (hairs, points) from each root."""
        gap, i = self.tree.query(key, k=3, workers=8)
        w = 1/(gap+.17*self.step[i[:, 0], None])
        w /= w.sum(1)[:, None]
        r = np.arange(len(key))[:, None]
        move, up, ahead = 0, 0, 0
        for m in range(3):
            way, n, a = self.way[i[:, m]], self.up[i[:, m]], w[:, m, None, None]
            k = np.clip(along/self.step[i[:, m], None], 0, self.way.shape[1]-1.001)
            j = k.astype(int)
            f = (k-j)[..., None]
            move = move+a*(way[r, j]*(1-f)+way[r, j+1]*f-way[:, :1])
            up = up+a*(n[r, j]*(1-f)+n[r, j+1]*f)
            ahead = ahead+a*(way[r, j+1]-way[r, j])
        return move, up/(np.linalg.norm(up, axis=-1)[..., None]+1e-9), ahead


def rise(depth, length, points):
    """Way along the skin and height above it, for hairs that rise all the way, so only their ends lie on top."""
    s = np.linspace(0, 1, points)
    mid = (s[1:]+s[:-1])/2
    lean = lambda a: a[:, None]*(1.25-.5*mid)
    lo, hi = np.zeros(len(depth)), np.full(len(depth), 1.45)
    for _ in range(16):
        a = (lo+hi)/2
        high = np.sin(np.minimum(lean(a), 1.5)).mean(1)*length > depth
        hi, lo = np.where(high, a, hi), np.where(high, lo, a)
    angle = np.minimum(lean(a), 1.5)
    seg = (length/(points-1))[:, None]
    zero = np.zeros((len(depth), 1))
    return np.hstack([zero, np.cumsum(np.cos(angle)*seg, 1)]), np.hstack([zero, np.cumsum(np.sin(angle)*seg, 1)])


def curves(paths, root, length, depth, yaw, bend, points):
    along, height = rise(depth, length, points)
    turn = yaw[:, None]+bend[:, None]*(np.linspace(0, 1, points)[None]-.4)
    turn = 1.2*np.tanh(turn/1.2)  # no hair turns back towards the head
    mid, go = (turn[:, 1:]+turn[:, :-1])/2, np.diff(along, axis=1)
    sums = lambda v: np.hstack([np.zeros((len(root), 1)), np.cumsum(v*go, 1)])
    gone, aside = sums(np.cos(mid)), sums(np.sin(mid))
    move, up, ahead = paths.follow(root.key(), gone)
    way = root.at(root.skin.way)
    way = way-np.einsum('ij,ij->i', way, root.n)[:, None]*root.n
    way = (way/(np.linalg.norm(way, axis=1)[:, None]+1e-9))[:, None]

    def straighten(i, f):
        """Let hairs `i` leave the skin in a straight line, by the share `f`, instead of following it."""
        f = f[:, None, None]
        move[i] = move[i]*(1-f)+f*gone[i][..., None]*way[i]
        up[i] = up[i]*(1-f)+f*root.n[i][:, None]
        ahead[i] = ahead[i]*(1-f)+f*way[i]*np.linalg.norm(ahead[i], axis=-1)[..., None]

    def shape(i):
        side = np.cross(up[i], ahead[i])
        side /= np.linalg.norm(side, axis=-1)[..., None]+1e-9
        return root.p[i][:, None]+move[i]+aside[i][..., None]*side+height[i][..., None]*up[i], side
    free = root.at(root.skin.free)
    i = np.flatnonzero(free > .02)
    straighten(i, free[i])
    line, side = shape(slice(None))
    # In folds between two parts of the body the nearest paths can part; a hair torn between them goes straight.
    torn = np.flatnonzero(np.linalg.norm(np.diff(line, axis=1), axis=-1).sum(1) > 1.2*length+.05)
    if len(torn):
        straighten(torn, np.ones(len(torn)))
        line[torn], side[torn] = shape(torn)
    return line, side, up


def at_length(curve, total, length, points):
    """Points of each curve (n, k, 3) of length `total` at the same distances from the root as on a hair of `length`."""
    s = np.linspace(0, 1, points)[None]*np.minimum(length/total, 1)[:, None]*(curve.shape[1]-1)
    j = np.minimum(s.astype(int), curve.shape[1]-2)
    r = np.arange(len(curve))[:, None]
    f = (s-j)[..., None]
    return curve[r, j]*(1-f)+curve[r, j+1]*f


def grow(skin, style=STYLE, seed=1, share=1., seen=None, part=200000):
    """Hairs of every layer as (points, radii, colours, corners, weights): arrays shaped (hairs, points per hair, ...), then the four vertices around each root and their shares.

    `share` grows fewer but thicker hairs for pictures in which single hairs are smaller than a pixel. `seen` weighs the faces
    of the skin, so that hair outside the picture is left out.
    """
    rng = np.random.default_rng(seed)
    top = style['layers']['guard']
    paths = Paths(skin, 5, 1.6*top.length[0], rng, seen)
    K = 14
    big, small = style['large'], style['small']
    lock = {}
    for name, l in (('large', big), ('small', small)):
        root = skin.roots(l.density, rng, -1.6, 14, seen, skin.fine)
        g = lambda: rng.normal(size=len(root))
        long = top.length[0]*root.size*np.exp(l.length*g())
        yaw, bend, lift = np.radians(l.yaw)*g(), np.radians(l.bend)*g(), np.exp(l.lift*g()*root.at(skin.ragged))
        if name == 'small':
            up = lock['large']
            i = up['tree'].query(root.key(), workers=8)[1]
            yaw, bend, lift, long = yaw+up['yaw'][i], bend+up['bend'][i], lift*up['lift'][i], long*up['more'][i]
        c, *_ = curves(paths, root, long, np.minimum(top.depth/DEEP*root.depth*lift, .8*long), yaw, bend, K)
        if name == 'small':
            w = l.pull*np.linspace(0, 1, K)[None, :, None]**1.4
            c += w*(at_length(up['curve'][i], up['long'][i], long, K)-c)
        lock[name] = dict(curve=c.astype('f'), long=long, more=long/(top.length[0]*root.size), yaw=yaw, bend=bend, lift=lift,
                          tree=cKDTree(root.key()), tone=np.exp(l.tone*g()*root.at(skin.uneven)), pick=.55*rng.gumbel(size=(len(root), len(COLOURS))))
    small = lock['small']
    out = {}
    for name, l in style['layers'].items():
        every = skin.roots(l.density*share, rng, -1, 3.5, seen)
        shades = table(name)

        def some(a, rng):
            root = Roots(every.c[a:a+part], every.w[a:a+part], skin)
            n = len(root)
            i = small['tree'].query(root.key(), workers=2)[1]
            g = lambda: rng.normal(size=n)
            size, calm = root.size, root.at(skin.calm)
            long = np.clip(l.length[0]+l.length[1]*g(), .6*l.length[0], 1.4*l.length[0])*size*small['more'][i]
            c, side, up = curves(paths, root, long, np.minimum(l.depth/DEEP*root.depth*small['lift'][i]*np.exp(.08*g()), .8*long),
                                 calm*(small['yaw'][i]+np.radians(l.yaw)*g()), calm*(small['bend'][i]+np.radians(l.yaw)*g()), l.points)
            s = np.linspace(0, 1, l.points)
            pull = rng.uniform(*l.gather, n)*(rng.random(n) > l.stray)*root.at(skin.gather)
            w = pull[:, None]*s[None]**l.close
            c += w[..., None]*(at_length(small['curve'][i], small['long'][i], long, l.points)-c)
            for axis, much in ((side, 1.), (up, .6)):
                phase = rng.uniform(0, 2*np.pi, n)[:, None]
                swing = np.sin(phase+2*np.pi*s[None]*(long/(l.wave[1]*size))[:, None])-np.sin(phase)
                c += ((much*l.wave[0]*size*calm)[:, None]*swing*s[None]**.6*rng.uniform(.4, 1.6, n)[:, None])[..., None]*axis
            c[:, 0] = root.foot                       # the hidden part of the hair, down to the skin
            radius = (l.radius*share**-.6*np.clip(size, .15, 1.6)**.3*np.exp(.15*g()))[:, None]*np.interp(s, *l.shape)[None]
            shift = np.clip(s[None]+.05*g()[:, None], 0, 1)
            # Each hair has one colour, and neighbours in a wisp mostly share it, so edges between colours interlock.
            kind = (np.log(root.at(skin.colour)+1e-5)+small['pick'][i]+.35*root.at(skin.mixed)[:, None]*rng.gumbel(size=(n, len(COLOURS)))).argmax(1)
            tint = shades[kind[:, None], (shift*(shades.shape[1]-1)).astype(int)]
            # On the tail every hair carries the bands that its own length lies over, a little out of step with its neighbours.
            j = np.flatnonzero(root.at(skin.rings) > .5)
            if len(j):
                t = np.log(root.at(skin.colour)[j]+1e-5)+small['pick'][i[j]]
                t[:, [COLOURS.index(k) for k in ('ring', 'maroon', 'black')]] = -99
                light = shades[t.argmax(1)[:, None], ((PALE[0]+(PALE[1]-PALE[0])*shift[j])*(shades.shape[1]-1)).astype(int)]
                of = lambda name: shades[COLOURS.index(name)][(shift[j]*(shades.shape[1]-1)).astype(int)]
                way = skin.along(c[j].reshape(-1, 3)).reshape(len(j), -1)+(.14*g()+.10*small['pick'][i, 0])[j, None]
                ring, tip = skin.banded(way)
                # Dark to the very end: from behind one sees little but the ends of the hairs, and pale ends would hide the rings.
                dim = lambda name: shades[COLOURS.index(name)][(np.minimum(shift[j], .78)*(shades.shape[1]-1)).astype(int)]
                dark = .62*of('russet')+.20*dim('ring')+.18*dim('smoke')
                tint[j] = light*(1-ring-tip)[..., None]+dark*ring[..., None]+(.84*of('black')+.16*of('smoke'))*tip[..., None]
            tone = (l.vary*g()+np.log(small['tone'][i]))*np.array([STEADY.get(c_, 1) for c_ in COLOURS])[kind]
            tone[j] *= .5                                               # rings are even from hair to hair
            tint = tint*(np.exp(tone)*share**-.2)[:, None, None]  # fewer hairs scatter less light
            return c.astype('f'), radius.astype('f'), np.clip(tint, .001, .985).astype('f')
        starts = range(0, max(len(every), 1), part)
        with ThreadPoolExecutor(5) as pool:
            done = list(pool.map(some, starts, rng.spawn(len(starts))))
        out[name] = (*(np.concatenate(x) for x in zip(*done)), every.c, every.w.astype('f'))
    return out
