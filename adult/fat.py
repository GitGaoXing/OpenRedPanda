"""Fat and loose skin of the bare animal, between the skin and what laid.py lays it over: bones and muscles alone leave a folded leg standing out of the body like a stick. Called by rig.py for the lean skin only.

On a cat without fur haunch, flank and belly run into each other when it sits, crouches or curls up: skin is stretched from the knee to the flank, fat fills what lies behind it, and the knee is a soft corner.
Fat lies behind the last rib and on the belly, round the root of the tail, the hip and in the groin (body condition chart for red pandas, San Diego Zoo Wildlife Alliance 2023); there is hardly any at wrist, heel and head.

Two things, both read from the shape alone, so that the same pose always gives the same skin:
- Hollows that a ball of BALL cm cannot reach are filled. What is hollow in the standing animal already stays as it is.
- On the trunk the skin does not show the lumps that a bent spine presses out of ribs and muscles.
"""
import numpy as np
from scipy import ndimage as N
from scipy.spatial import cKDTree
import mesh

BALL, CELL = 3., .35                                    # radius of the ball and size of the cells in which it is rolled round the body, cm
SOFT = .8                                               # cells over which the filled form is evened out
SLIGHT = .05                                            # cm that count for nothing
TURNS, LAST, MOST = 24, 3, .6                           # the skin comes up in so many turns, of which the last ones even it out less, and by so many cm in one
EVEN, FORM, LUMP = 20, 40, 25                           # rounds of smoothing: for the way the trunk faces, for its form, and how wide a lump is
BURIED = .3, 1.                                         # cm below the outside of the body: skin of a fold that lies so deep needs less filling, and none
step = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))


def solid(v, t, low, n, h):
    """How many times every cell lies inside the skin: signed crossings of upright rays through the middles of the cells. A skin that runs through itself is no hindrance."""
    x = (v[t]-low)/h; e = np.cross(x[:, 1, :2]-x[:, 0, :2], x[:, 2, :2]-x[:, 0, :2]); on = np.abs(e) > 1e-12; x, e = x[on], e[on]
    a = np.maximum(np.ceil(x[:, :, :2].min(1)), 0).astype(int); m = np.maximum(np.minimum(np.floor(x[:, :, :2].max(1)), np.array(n[:2])-1).astype(int)-a+1, 0); c = m.prod(1)
    f = np.repeat(np.arange(len(x)), c); k = np.arange(c.sum())-np.repeat(np.cumsum(c)-c, c); wide = np.maximum(m[f, 1], 1); i, j = a[f, 0]+k//wide, a[f, 1]+k % wide
    y = x[f]; p = np.c_[i, j]+1e-7*np.array([1., .618])          # a hair off the edges
    side = lambda q, r: (q[:, 0]-p[:, 0])*(r[:, 1]-p[:, 1])-(q[:, 1]-p[:, 1])*(r[:, 0]-p[:, 0])
    s = np.sign(e[f]); u = np.c_[side(y[:, 1], y[:, 2]), side(y[:, 2], y[:, 0]), side(y[:, 0], y[:, 1])]*s[:, None]; on = (u >= 0).all(1)
    z = (u[on]*y[on, :, 2]).sum(1)/np.abs(e[f][on]); k = np.maximum(np.ceil(z), 0).astype(int); up = k < n[2]
    w = np.zeros(n, 'i2'); np.add.at(w, (i[on][up], j[on][up], k[up]), -s[on][up].astype('i2')); return np.cumsum(w, 2)


class Fat:
    def __init__(self, flesh):
        """`flesh`: the coarse skin of rig.Flesh."""
        f = self.f = flesh; v, w = f.v.astype(float), f.w; q = f.q; self.t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); z = v[:, 2]
        # Head, hands, feet, tail, the lower half of forearm and shank: they are neither filled nor do they make a hollow with what they come to lie on.
        far = w[:, [7, 11, 12, 16, 17, 21, 22, 26, 27, *range(30, 46), 47, 49]].sum(1)+w[:, [10, 15]].sum(1)*step((8.5-z)/2)+w[:, [20, 25]].sum(1)*step((8.5-z)/2)
        self.cut = far > .5; fore = w[:, 8:18].sum(1)+w[:, 46:50].sum(1)
        self.may = (1-step(far/.6))*f.free*step((25-v[:, 0])/6)*(1-step(fore/.3))          # the skin of the armpit hangs in its own way
        self.trunk = f.smooth((step((w[:, :6].sum(1)-.6)/.35)*f.free)[:, None], 6)[:, 0]
        self.none, *_ = self.filled(v); self.flat, _ = self.lumps(v)

    def filled(self, v):
        """How deep every point of the skin lies once the hollows are filled, less how deep it lies as it is; the field of the first, and how to read a field."""
        body = v[~self.cut]; low = body.min(0)-BALL-1; n = tuple(np.ceil((body.max(0)+BALL+1-low)/CELL).astype(int)); w = solid(v, self.t, low, n, CELL); b = w > 0
        i = np.argwhere(w == 1); b[tuple(i[self.cut[cKDTree(v).query(low+i*CELL)[1]]].T)] = False          # not where such a part lies within the body
        way = lambda x: N.distance_transform_edt(x).astype('f4')*CELL
        out, own = way(~b), way(b); deep = np.maximum(way(out < BALL)-BALL, own-.01); more = N.gaussian_filter(deep-own, SOFT); deep = N.gaussian_filter(np.where(out < BALL-.01, deep, -out), SOFT)
        read = lambda x, p: N.map_coordinates(x, ((p-low)/CELL).T, order=1, mode='nearest')
        return np.clip(read(more, v), 0, 9)*(1-step((read(own, v)-BURIED[0])/(BURIED[1]-BURIED[0]))), deep, read

    def lumps(self, v):
        """What stands out of the form of the trunk, or lies below it, and the way it faces."""
        n = self.f.smooth(mesh.normals(v, self.f.q)[0], EVEN); n = n/(np.linalg.norm(n, axis=1, keepdims=True)+1e-9); h = np.einsum('ij,ij->i', v-self.f.smooth(v, FORM), n)
        return h-self.f.smooth(h[:, None], LUMP)[:, 0], n

    def even(self, new):
        h, n = self.lumps(new); return new-((h-self.flat)*self.trunk)[:, None]*n

    def __call__(self, new, much=1.):
        """`much`: share of the hollows that is filled; an animal that lies curled up has none to be seen, and belly and thigh would only be pressed into each other."""
        f, new = self.f, self.even(self.even(np.asarray(new, float)))
        if much < .01:
            return new
        fill, deep, read = self.filled(new); fill = np.maximum(fill-self.none-SLIGHT, 0)*self.may*much; i = np.flatnonzero(fill > 0)
        goal = read(deep, new[i])-fill[i]; g = np.gradient(deep, CELL); share = step(fill/.25)*self.may*much
        for turn in range(TURNS):
            x = new[i]; way = np.stack([read(a, x) for a in g], 1); way /= np.maximum(np.linalg.norm(way, axis=1), .3)[:, None]
            new[i] = x-np.clip(read(deep, x)-goal, 0, MOST)[:, None]*way
            new += (f.smooth(new, 4)-new)*(share*(.8 if turn < TURNS-LAST else .4))[:, None]          # and it spreads evenly over what it now runs across
        return new
