"""The mouth in the skin. The skin is one surface, cut once along the line between the lips; the same points and faces serve the shut mouth and the open one.

`part` makes that cut. `Lips` holds a grid over the skin beside the cut, from the edge of each lip outwards, and says where the grid lies when the mouth is open: the drawn
line of the lip lies as far out as the fur, the bare skin of the shut mouth deeper, so the edges come out as the lips part, and the skin beside them follows.
"""
import hashlib
import numpy as np
from scipy.interpolate import interp1d
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.spatial import cKDTree
from shape import DRAWINGS, HERE, M, SIZE, Skin, back, own, step


def along(p):
    """How far round the lips a point lies, by its direction from the middle of the mouth: 0 in the corner, 1 in front."""
    global _WAY
    way = lambda q: np.arctan2(np.abs(q[:, 1]), q[:, 0]-9.)
    if _WAY is None:
        r = M.rim(); r = r[len(r)//2:]
        _WAY = np.maximum.accumulate(way(r)), np.minimum.accumulate(np.clip((r[:, 0]-M.CORNER[0])/(M.FRONT-M.CORNER[0]), 0, 1))
    return np.interp(way(p), *_WAY)


_WAY = None


def follow(p, angle, below=True, bone=True):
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
    shut = shut*(1-step(-up/1.3))*step((x-M.CORNER[0]+.5)/.5)
    edge = p-np.c_[0*up, 0*up, up]
    q = q+(M.follow(edge, angle, False)+np.c_[0*up, 0*up, up]-q)*shut[:, None]
    return _on_the_bone(p, q, angle, up) if bone else q


def _on_the_bone(p, q, angle, up):
    """Under the jaw the skin lies on the bone and turns with it as one piece, so that its pattern keeps its shape; towards the lip it goes along with the lip, the more the
    nearer. `q` is where the drawing puts the points, which stays for the lip, the corner and the cheek behind it."""
    x, y = p[:, 0], np.abs(p[:, 1])
    on = step(-up/.12)*step((x-7.8)/2.2)*(1-step((y-np.interp(x, M.A.JAW[:, 0], M.A.JAW[:, 3])-.45)/.6))
    i = np.flatnonzero(on > 0)
    if not len(i):
        return q
    rim = M.rim()
    if angle not in _LIP:
        if len(_LIP) > 400: _LIP.clear()
        _LIP[angle] = M.turn(follow(rim, angle, bone=False), -angle)-rim          # way of the lip over the bone
    d = np.linalg.norm(p[i][:, None]-rim[None], axis=2)
    s = d.min(1)
    w = np.exp(-(d-s[:, None])**2/(2*(.12+.35*s[:, None])**2)); w /= w.sum(1)[:, None]
    go = (w@_LIP[angle])*(1-step(s/REACH))[:, None]
    q = q.copy()
    q[i] += (M.turn(p[i]+go, angle)-q[i])*on[i][:, None]
    return q


_LIP = {}
REACH = 2.6                                             # so far (cm) from the lip its way is felt in the skin of the chin


PART = 1.3, .8                                          # in a mouth that just opens the gap grows from the corner to the front with this power of the way, and how fast that ends


def away(p):
    """Out of the mouth, level, at points of the lip."""
    o = np.c_[(p[:, 0]-p[:, 0].min())/2.6*1.2, p[:, 1]/1.6, 0*p[:, 0]]
    return o/(np.linalg.norm(o, axis=1)[:, None]+1e-9)


def taper(h, up):
    """The chin narrows below the lips: from the front the white fur of the upper lip hangs over it on both sides, as in every photograph."""
    k = .17*step((h[:, 0]-8.6)/2.4)*step((-up-.02)/.75)*(up < 5)
    return h*np.c_[1+0*k, 1-k, 1+0*k]


def across(g):
    """Normals of a grid of points."""
    n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
    n *= np.sign((n[0]*away(g[0])).sum())               # outwards
    return n/(np.linalg.norm(n, axis=2)[..., None]+1e-9)


ROWS = 13                                               # of the grid, from the edge of the lip to the skin that only follows the jaw or the skull
WIDE = dict(low=1.7, high=1.2)                          # how far (cm) it reaches over the skin
EXTRA = 26                                              # columns behind each corner, over which the way of the corner dies away
FADE = 1.5                                              # and within how many centimetres


class Lips:
    kept = {}

    def __new__(cls, skin=None):
        """There is one for all, for the shape of the skin does not change."""
        if 'it' not in cls.kept:
            cls.kept['it'] = super().__new__(cls)
        return cls.kept['it']

    def __init__(self, skin=None):
        if hasattr(self, 'rest'):
            return
        self.rim = M.rim(); self.n = n = len(self.rim)
        a0 = np.arctan2(M.CORNER[1]+.3, .6)
        self.a = np.linspace(-a0, a0, n)
        turn = self.a[1]-self.a[0]
        self.all = np.r_[-a0-turn*np.arange(EXTRA, 0, -1), self.a, a0+turn*np.arange(1, EXTRA+1)]
        text = b''.join((HERE/f).read_bytes() for f in ('lips.py', 'shape.py'))+b''.join((DRAWINGS/f).read_bytes() for f in ('panda.py', 'surface.py', 'mouth.py', 'lines.json'))
        path = HERE/'out'/f'lips_{hashlib.sha1(text).hexdigest()[:8]}.npz'
        if path.exists():
            d = np.load(path); self.line, rest = d['line'], {k: d[k] for k in WIDE}
        else:
            skin = skin or Skin()
            self.f = lambda h: skin(back(np.asarray(h, float)))/SIZE
            self.line = self._line(self.all)
            rest = {k: self._walk(k) for k in WIDE}
            path.parent.mkdir(exist_ok=True)
            for old in path.parent.glob('lips_*.npz'):
                old.unlink()
            np.savez(path, line=self.line, **rest)
        self.rest = rest                                # rows, columns, xyz: on the skin of the shut mouth
        self.tree = {k: cKDTree(g.reshape(-1, 3)) for k, g in self.rest.items()}
        self.slope = {k: (np.gradient(g, axis=0), np.gradient(g, axis=1)) for k, g in self.rest.items()}
        self.normal = {k: across(g) for k, g in self.rest.items()}
        far = np.linalg.norm(np.diff(self.line, axis=0), axis=1)
        far = np.r_[np.cumsum(far[:EXTRA][::-1])[::-1], np.zeros(n), np.cumsum(far[-EXTRA:])]
        self.fade = 1-step(far/FADE)
        self._ways, self._places = {}, {}

    def _line(self, a):
        """The line between the lips on the skin, by the direction from the middle of the mouth."""
        o = np.c_[np.full(len(a), M.CORNER[0]-.6), 0*a, M.lip_line()(np.abs(a))]
        d = np.c_[np.cos(a), np.sin(a), 0*a]
        r = np.linspace(1., 5.5, 60)
        s = np.stack([self.f(o+d*k) for k in r], 1) < 0
        i = s.shape[1]-1-np.argmax(s[:, ::-1], 1)       # the outermost place that is still inside
        lo, hi = r[i], r[np.minimum(i+1, len(r)-1)]
        for _ in range(18):
            m = (lo+hi)/2; inside = self.f(o+d*m[:, None]) < 0
            lo, hi = np.where(inside, m, lo), np.where(inside, hi, m)
        r = gaussian_filter1d(lo, 1.5, mode='nearest')
        return o+d*((r+r[::-1])/2)[:, None]

    def _walk(self, kind):
        """From that line over the skin, down or up, in upright planes through the middle of the mouth."""
        a, p = self.all, self.line*1.
        out_, up = np.c_[np.cos(a), np.sin(a), 0*a], np.array([[0, 0, 1.]])
        sign, fine = (-1 if kind == 'low' else 1), 4
        ds = WIDE[kind]/(ROWS-1)/fine

        def slope(p):
            e = .03
            g = np.c_[(self.f(p+e*out_)-self.f(p-e*out_))/2/e, (self.f(p+[0, 0, e])-self.f(p-[0, 0, e]))/2/e]
            return g/(np.linalg.norm(g, axis=1)[:, None]+1e-9)
        rows = [p]
        for k in range((ROWS-1)*fine):
            g = slope(p)
            t = np.c_[-g[:, 1], g[:, 0]]
            t *= (np.where((g[:, 0] > -.2), 1, -1)*sign)[:, None]            # outside on the right: up is to the left of the way out
            p = p+ds*(t[:, :1]*out_+t[:, 1:]*up)
            for _ in range(2):
                p = p-np.clip(self.f(p), -.1, .1)[:, None]*(g[:, :1]*out_+g[:, 1:]*up)
            if (k+1) % fine == 0:
                rows.append(p)
        g = np.array(rows)
        g[1:] = gaussian_filter1d(gaussian_filter1d(g, 2., axis=1, mode='nearest'), .7, axis=0, mode='nearest')[1:]
        g = (g+g[:, ::-1]*[1, -1, 1])/2
        if kind == 'low':
            g = np.array([taper(r, M.above(r)) for r in g])
        return g

    # ------------------------------------------------------------ the open mouth
    @staticmethod
    def parted(angle):
        """How far apart the lips are, 0 to 1 with a gap of four millimetres, at every point of the drawn line of the mouth."""
        rim = M.rim()
        gap = np.linalg.norm(follow(rim, angle, False)-follow(rim, angle), axis=1)
        return gaussian_filter1d(step((gap-.05)/.35), 2, mode='nearest')

    @staticmethod
    def out(angle):
        """How far the edges have come out from the skin of the shut mouth to the drawn lines of the lips."""
        return np.maximum(step(Lips.parted(angle)/.6), step((angle-6.)/8.))

    @staticmethod
    def drawn(angle):
        """The drawn lines of the upper and the lower lip, which meet in one corner."""
        rim = M.rim(); n = len(rim)
        U, L = follow(rim, angle, False), follow(rim, angle)
        end = 1-step(np.minimum(np.arange(n), np.arange(n)[::-1])/7)[:, None]
        return U+(L-U)*end/2, L+(U-L)*end/2

    def _lower(self, angle, A_, B_):
        """The skin from the edge of the lower lip to the chin, as rows from the lip down: it turns over the lip into a level shoulder, then falls to the jaw (see the
        sections of the lower lip on the expression sheet)."""
        L = self.drawn(angle)[1]
        half = np.abs(L[:, 1]).max()
        open_ = self.parted(angle)
        wide = (.05+.47*step((1-np.abs(L[:, 1])/half)/.42))*open_            # where the lips still touch, the skin runs straight on
        wide = wide*(1-.25*np.exp(-(L[:, 1]/.6)**2))     # in the middle the bare rim falls more steeply to the dark patch
        o_ = open_[:, None]
        o, down = away(L), M.turn(np.array([[0, 0, -1.]]), angle, np.zeros(3))
        far = np.linalg.norm(A_-L, axis=1)[:, None]
        way = B_-A_; way /= np.linalg.norm(way, axis=1)[:, None]+1e-9
        a = L+.03*o_*o+.02*down
        s = a+(.30*wide+.03*open_)[:, None]*o+(.10*wide+.02)[:, None]*down
        rows = [a, (a+s)/2-.02*down]
        for t in np.linspace(0, 1, 9):                  # one bend from the shoulder to the skin of the jaw
            h0, h1, h2, h3 = 2*t**3-3*t**2+1, t**3-2*t**2+t, 3*t**2-2*t**3, t**3-t**2
            rows.append(h0*s+h1*(.35+.55*o_)*far*(.45*o_*o+.89*down)+h2*A_+h3*.7*far*way)
        return np.array(rows+[(A_+B_)/2, B_])

    def _upper(self, angle, low, high):
        """The skin from the edge of the upper lip to the face, as rows from the lip up."""
        U = self.drawn(angle)[0]
        out = away(U)
        rows = [U+.02*out]
        for t in (.2, .45, .72, 1.):
            rows.append(U+(low-U)*t+out*(.02+.05*np.sin(np.pi*t))*(1-t))
        return np.array(rows+[(low+high)/2, high])

    def way(self, kind, angle):
        """How far each point of the grid moves beyond `follow` when the mouth is open by `angle`, and how its normal turns beyond it (six numbers)."""
        key = kind, round(float(angle), 4)
        if key not in self._ways:
            if len(self._ways) > 600: self._ways.clear()
            both = {k: self._way(k, angle) for k in WIDE}
            # Behind the corners the skin is whole: there both sides have to bring the line to the same place.
            edge = {k: (w+d)[0] for k, (w, d) in both.items()}
            shut = step(np.abs(np.arange(-EXTRA, self.n+EXTRA)-(self.n-1)/2)-(self.n-1)/2)[:, None]
            for k, (whole, d) in both.items():
                gap = ((edge['low']+edge['high'])/2-edge[k])*shut
                d = d+gap[None]*(1-step(np.arange(ROWS)/6))[:, None, None]
                self._ways[k, key[1]] = np.concatenate([d, across(whole+d)-across(whole)], 2)
        return self._ways[key]

    def _way(self, kind, angle):
        """Where `follow` puts the grid of one lip, and how far it moves beyond that."""
        g = self.rest[kind]
        whole = follow(g.reshape(-1, 3), angle, kind == 'low').reshape(g.shape)
        base = whole[:, EXTRA:EXTRA+self.n]
        at = ROWS-4                                 # the skin of the last rows only follows
        rows = (self._lower if kind == 'low' else self._upper)(angle, base[at], base[-1])
        rows = gaussian_filter1d(rows, 1.5, axis=1, mode='nearest')
        # The same shares of the way from the lip outwards as in the shut mouth, so that the pattern stretches evenly.
        s = np.r_[np.zeros((1, self.n)), np.cumsum(np.linalg.norm(np.diff(rows, axis=0), axis=2), 0)]
        to = np.linspace(0, 1, ROWS)
        new = np.stack([interp1d(s[:, j]/s[-1, j], rows[:, j], axis=0)(to) for j in range(self.n)], 1)
        new = gaussian_filter1d(new, .7, axis=0, mode='nearest')*np.r_[0, np.ones(ROWS-1)][:, None, None]+new*np.r_[1, np.zeros(ROWS-1)][:, None, None]
        d = (new-base)*self.out(angle)[None, :, None]
        d = np.concatenate([np.repeat(d[:, :1], EXTRA, 1), d, np.repeat(d[:, -1:], EXTRA, 1)], 1)*self.fade[None, :, None]
        return whole, d

    def skin(self, kind, angle):
        """That skin with the mouth open by `angle`: rows from the lip outwards, columns from the right corner to the left one."""
        g = self.rest[kind][:, EXTRA:EXTRA+self.n]
        return follow(g.reshape(-1, 3), angle, kind == 'low').reshape(g.shape)+self.way(kind, angle)[:, EXTRA:EXTRA+self.n, :3]

    def edges(self, angle):
        """The edges of the upper and the lower lip."""
        return self.skin('high', angle)[0], self.skin('low', angle)[0]

    def place(self, kind, p):
        """Which points of the skin lie near the grid, their row and column, and how far they stand off it."""
        key = kind, len(p), hash(p.tobytes())
        if key not in self._places:
            if len(self._places) > 60: self._places.clear()
            g = self.rest[kind]; T, S = self.slope[kind]
            gap, i = self.tree[kind].query(p, workers=8)
            near = np.flatnonzero(gap < 1.2)
            at = np.array(np.unravel_index(i[near], g.shape[:2]), float)
            some = lambda a: np.stack([map_coordinates(a[..., k], at, order=1, mode='nearest') for k in range(3)], 1)
            for _ in range(4):
                d, t, s = p[near]-some(g), some(T), some(S)
                tt, ss, ts = (t*t).sum(1), (s*s).sum(1), (t*s).sum(1)
                dt, ds = (d*t).sum(1), (d*s).sum(1)
                det = np.maximum(tt*ss-ts*ts, 1e-12)
                at[0] = np.clip(at[0]+np.clip((dt*ss-ds*ts)/det, -2, 2), 0, g.shape[0]-1)
                at[1] = np.clip(at[1]+np.clip((ds*tt-dt*ts)/det, -3, 3), 0, g.shape[1]-1)
            self._places[key] = near, at, ((p[near]-some(g))*some(self.normal[kind])).sum(1)
        return self._places[key]

    def __call__(self, p, angle, low):
        """Where points of the skin of the shut mouth go. `low` marks those below the cut."""
        fold, way = crease(p)
        p = p-fold
        q = np.where(low[:, None], follow(p, angle), follow(p, angle, False))
        for kind, on in (('low', low), ('high', ~low)):
            i = np.flatnonzero(on)
            if len(i):
                near, at, off = self.place(kind, p[i])
                d = np.stack([map_coordinates(a, at, order=3, mode='nearest') for a in np.moveaxis(self.way(kind, angle), 2, 0)], 1)
                q[i[near]] += d[:, :3]+(off*(1-step((np.abs(off)-.25)/.4))*(1-step((at[0]-ROWS+6)/5)))[:, None]*d[:, 3:]
        out = np.interp(np.abs(way), self.a[self.n//2:], self.out(angle)[self.n//2:])
        return q+fold*(1-out)[:, None]


def crease(h):
    """Both lips turn in a little towards the cut: the shadow there is the line of the shut mouth. Returns the way of points of the skin into it and their direction from the
    middle of the mouth. The way is level and towards that middle, so it changes neither the height above the line nor the direction, and the same call at the moved points undoes it."""
    d = h-[M.CORNER[0]-.6, 0, 0]
    way = np.arctan2(d[:, 1], d[:, 0])
    out = np.zeros_like(h)
    i = np.flatnonzero((np.abs(way) < 1.42) & (h[:, 2] < -6) & (h[:, 2] > -11) & (h[:, 0] > 9.5))
    deep = CREASE*np.exp(-(M.above(h[i])/.06)**2)*step((1.42-np.abs(way[i]))/.25)
    out[i] = -deep[:, None]*d[i]*[1, 1, 0]/np.linalg.norm(d[i, :2], axis=1)[:, None]
    return out, way


def part(v, q, lips):
    """Cuts the skin along the line between the lips: the points of the mesh nearest the line move onto it, and between the corners each becomes two, one for each lip."""
    from grid import relax
    h = own(v)
    way = np.arctan2(h[:, 1], h[:, 0]-(M.CORNER[0]-.6))
    end = lips.a[-1]
    near = (h[:, 0] > 8.) & (h[:, 2] > -11) & (h[:, 2] < -6) & (np.abs(way) < end+.25)
    up = np.full(len(v), 9.); up[near] = M.above(h[near])
    some = np.flatnonzero((np.abs(up[q]) < .6).all(1))
    f = q[some]
    low = up[f].mean(1) < 0
    edge = np.sort(np.stack([f, np.roll(f, -1, 1)], 2).reshape(-1, 2), 1)
    of = np.repeat(np.arange(len(f)), 4)
    key = edge[:, 0].astype('i8')*len(v)+edge[:, 1]
    order = np.argsort(key, kind='stable'); key, of, edge = key[order], of[order], edge[order]
    pair = np.flatnonzero(key[1:] == key[:-1])

    def between():
        e = edge[pair[low[of[pair]] != low[of[pair+1]]]]
        ids, n = np.unique(e, return_counts=True)
        return e, ids[n > 2]
    for _ in range(50):                                 # where two corners of the cut touch, one face changes sides
        e, twice = between()
        if not len(twice):
            break
        for p in twice:
            j = np.flatnonzero((f == p).any(1) & low)
            low[j[np.argmax(up[f[j]].mean(1))]] = False
    after = {}
    for a, b in e:
        after.setdefault(a, []).append(b); after.setdefault(b, []).append(a)
    start = min((p for p in after if len(after[p]) == 1), key=lambda p: way[p])
    chain, seen = [start], {start}
    while True:
        to = [p for p in after[chain[-1]] if p not in seen]
        if not to:
            break
        chain.append(to[0]); seen.add(to[0])
    chain = np.array(chain)
    t = gaussian_filter1d(way[chain], 3, mode='nearest')
    t = np.maximum.accumulate(t+1e-6*np.arange(len(t)))
    keep = np.flatnonzero(np.abs(t) <= end); keep = keep[1:-1]
    chain, t = chain[keep], t[keep]
    line = np.stack([np.interp(t, lips.all, lips.line[:, k]) for k in range(3)], 1)
    v = v.copy(); v[chain] = back(line)
    far = cKDTree(line).query(h, distance_upper_bound=.6)[0]
    hold = np.where(np.isfinite(far), step((np.minimum(far, .6)-.25)/.3), 1.); hold[chain] = 1
    v = relax(v, q, 10, hold)
    inner = chain[1:-1]                                 # the two ends stay whole: the corners
    twin = np.full(len(v), -1); twin[inner] = len(v)+np.arange(len(inner))
    q = q.copy()
    g = q[some[low]]; g = np.where(twin[g] >= 0, twin[g], g); q[some[low]] = g
    v = np.vstack([v, v[inner]])
    v[inner, 2] += HAIR; v[twin[inner], 2] -= HAIR
    h = own(v); near = np.flatnonzero(np.linalg.norm(h-[11.5, 0, -8.5], axis=1) < 4.5)
    v[near] = back(h[near]+crease(h[near])[0])
    # The height above the line tells the two lips apart from here on, so every point of the cut lies on its own side of it.
    for i, up in ((inner, HAIR), (twin[inner], -HAIR)):
        for _ in range(4):
            v[i, 2] += up-M.above(own(v[i]))
    return v, q


CREASE = .14                                            # depth (cm) of the crease between the shut lips
HAIR = .003                                             # half the width of the cut


def seam(v, q):
    """The points along the cut, those of the upper and those of the lower lip, from one corner to the other; at both ends the point of the corner itself, which is one."""
    h = own(v)
    some = np.flatnonzero((np.linalg.norm(h-[11.5, 0, -8.5], axis=1) < 4.5) & (h[:, 0] > 9.))
    pair = some[cKDTree(v[some]).query_pairs(3*HAIR, output_type='ndarray')]
    d = v[pair[:, 0]]-v[pair[:, 1]]
    pair = pair[(np.abs(d[:, :2]).max(1) < 1e-4) & (np.abs(d[:, 2]) > HAIR)]
    pair = np.where((v[pair[:, 0], 2] > v[pair[:, 1], 2])[:, None], pair, pair[:, ::-1])
    pair = pair[np.argsort(np.arctan2(h[pair[:, 0], 1], h[pair[:, 0], 0]-(M.CORNER[0]-.6)))]
    beside = lambda p: {int(k) for a, b in ((q[:, i], q[:, (i+1) % 4]) for i in range(4)) for k in np.r_[b[a == p], a[b == p]]}
    ends = [beside(a) & beside(b) for a, b in (pair[0], pair[-1])]
    ends = [min(e, key=lambda k: abs(h[k, 2]-h[p, 2])) for e, p in zip(ends, (pair[0, 0], pair[-1, 0]))]
    return np.vstack([[ends[0]]*2, pair, [ends[1]]*2])
