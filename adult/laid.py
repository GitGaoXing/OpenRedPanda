"""The bare skin laid over the bones (bones.py) and the muscles (anatomy.py). Called by rig.py for the lean skin only; the base of the fur follows that skin (`carried` in rig.py).

Wherever a bone or a muscle would stand out of the body in a pose, the skin next to it comes up over it, and round about it is drawn tight like a cloth. Flesh that lies within the body, also within
another part of it, as a thigh against the belly, moves nothing. It depends on the pose alone.
"""
import numpy as np
from scipy.spatial import cKDTree
import anatomy
import bones as B
import mesh
import poses as P

SKIN = .16                                              # cm, the skin itself with what binds it to the bone: the least there is over kneecap, elbow, shin and heel
GRID = .42                                              # how close the points of the flesh lie that are looked at
ASIDE = .3                                              # how much less a point lifts a piece of skin that lies off to the side
OTHER = 3.                                              # and one that lies farther below than the nearest, so that skin of another part takes over gradually
SLOW = .8                                               # share of the lift taken in one turn: taken at once, a small difference between two frames would grow
WIDE = 24, 20, 16, 14, 12, 10, 8, 7, 5, 4               # rounds of smoothing of the lift, turn by turn
CLOTH = 5                                               # from this turn on the skin is drawn tight where it was lifted,
TIGHT = 36, 36, 36, 20, 20                              # with so many rounds of smoothing: less towards the end, or the creases behind a raised arm pile up
LAST = .7                                               # share of what still stands out then that is taken almost without smoothing
SMOOTHS, PLEAT, DRAWN = 7, .4, 12                       # in how many of the last turns pleats are drawn out, what counts as one, and with how many rounds
# From these bones the skin runs straight to these stations of the muscles, looked at in the places ALONG the way.
WEB = (('ulna', 5, {'triceps, long head': (9, 13, 17), 'triceps, outer head': (9, 13, 17), 'triceps, inner heads': (9, 13, 17), 'flexor carpi ulnaris': (9, 13), 'extensor carpi ulnaris': (9, 13)}),
       ('patella', 7, {'vastus lateralis': (12, 17), 'vastus medialis': (12, 17), 'rectus femoris': (12, 17), 'tibialis cranialis': (7, 11), 'extensor of the toes': (9,), 'sartorius': (21,)}))
ALONG = .2, .4, .6, .8
# Muscles of neck and trunk are pressed flat where the body curls up, they do not stand out in lumps: what is more than GIVE cm outside counts for at most twice that.
SOFT, GIVE = ('splenius', 'semispinalis', 'longissimus', 'longissimus of the neck', 'iliocostalis', 'multifidus', 'scalenus', 'longus colli', 'sternomastoid', 'sternohyoid', 'brachiocephalicus', 'omotransversarius', 'trapezius, neck', 'trapezius, chest',
              'rhomboideus', 'serratus ventralis', 'latissimus', 'pectoralis superficialis', 'pectoralis profundus', 'rectus abdominis', 'oblique of the belly', 'iliopsoas', *anatomy.CORDS), .25
ARMPIT = (33., 2., 14.5), 5.2                           # middle and radius, at rest, of the skin of the armpit: it hangs in its own way too, or it is pressed into creases as the arm goes up
POINT, NEAR = (30.2, 4.5, 11.5), .8                    # but not the point of the elbow
THROAT = 41., 20.                                       # in front of and below this, at rest, the skin of the throat hangs in its own way: it folds under the jaw
BROAD = 16, 4.                                          # on the trunk, under fat, the skin rises over the end of a rib in a wide slope instead of a knob: rounds of smoothing, and how much more it is lifted for that
ENDS = 2                                                # turns at the end in which nothing is drawn tight any more
DEEP = 1.                                               # cm below the skin; flesh that lies deeper is not looked at in every turn
step = lambda t: np.clip(t, 0, 1)**2*(3-2*np.clip(t, 0, 1))


def thinned(p, h):
    """Indices of points that lie about h apart."""
    return np.unique(np.floor(p/h).astype(int), axis=0, return_index=True)[1]


class Hull:
    """Which points lie outside a closed skin that may run through itself: its winding number, reckoned from single faces near by and from patches farther off (Barill et al. 2018, doi 10.1145/3197517.3201337)."""
    def __init__(self, v, q, many=1024):
        self.t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); c = v[self.t].mean(1); part = [np.arange(len(c))]
        while len(part) < many:                          # patches stay the same in every pose
            part = [h for i in part for h in np.array_split(i[np.argsort(c[i, np.ptp(c[i], 0).argmax()])], 2)]
        n = min(map(len, part)); self.part = np.array([np.resize(i, max(map(len, part))) for i in part]); self.real = np.arange(self.part.shape[1])[None] < np.array(list(map(len, part)))[:, None]

    def set(self, v):
        x = v[self.t]; a = np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0])/2; c = x.mean(1); self.near = x.astype('f4')[self.part].transpose(0, 2, 3, 1); s = self.real[..., None]
        self.a = (a[self.part]*s).sum(1); w = np.linalg.norm(a, axis=1)[self.part]*self.real; self.c = (c[self.part]*w[..., None]).sum(1)/w.sum(1)[:, None]
        self.r = (np.linalg.norm(c[self.part]-self.c[:, None], axis=2)*self.real).max(1)+.3

    def outside(self, p):
        e = self.c[None]-p[:, None]; d = np.linalg.norm(e, axis=2)+1e-9; near = d < 1.7*self.r; w = np.where(near, 0, np.einsum('ijk,jk->ij', e, self.a)/d**3).sum(1)
        i, j = np.nonzero(near); p = p.astype('f4')
        for s in range(0, len(i), 3000):
            k, m = i[s:s+3000], j[s:s+3000]; (a, b, c), (d, e, f), (g, h, o) = ([self.near[m, x, y]-p[k, y, None] for y in range(3)] for x in range(3))
            l, r, t = np.sqrt(a*a+b*b+c*c), np.sqrt(d*d+e*e+f*f), np.sqrt(g*g+h*h+o*o)
            angle = np.arctan2(a*(e*o-f*h)+b*(f*g-d*o)+c*(d*h-e*g), l*r*t+(a*d+b*e+c*f)*t+(d*g+e*h+f*o)*l+(g*a+h*b+o*c)*r)
            w += np.bincount(k, 2*(angle*self.real[m]).sum(1), len(w))
        return w/(4*np.pi) < .5


class Laid:
    def __init__(self, flesh, v, q):
        """`flesh`: the coarse skin of rig.Flesh; `v`, `q`: the fine one at rest, which the muscles fill."""
        self.f = flesh; self.s = B.Skeleton(); self.m = anatomy.Muscles(self.s, (np.asarray(v, float), q)); rest = P.standing(); laid = self.s.lay(rest); x = self.m.lay(rest).reshape(-1, 3)
        # Head, fingers and toes have skins of their own; the tips of the last ribs give way in the wall of the belly.
        self.names = [k for k in laid if not k.startswith(('skull', 'mandible', 'hand, digit', 'hand, meta', 'foot, digit', 'foot, meta', 'cartilage 8', 'cartilage 9', 'cartilage 10', 'cartilage 11', 'cartilage 12')) and 'teeth' not in k]
        self.pick = [thinned(laid[k][0], GRID) for k in self.names]; strand = lambda j: j//(anatomy.STATIONS*anatomy.AROUND)
        self.ring = np.array([j for j in thinned(x, GRID) if self.m.names[strand(j)][0] not in ('temporalis', 'masseter')])
        self.soft = sum(map(len, self.pick))+np.flatnonzero([self.m.names[strand(j)][0] in SOFT for j in self.ring])
        # Which limb a piece of flesh belongs to, and which ones a piece of skin may come to lie on when it slides: the flank over the knee, but never the belly over a hand.
        fore, hind = ('scapula', 'humerus', 'ulna', 'radius', 'hand', 'blade', 'arm'), ('femur', 'patella', 'tibia', 'fibula', 'foot', 'thigh', 'shin')
        limb = lambda x, side: next((2*j+1+(side == 'R') for j, k in enumerate((fore, hind)) if x.startswith(k)), 0)
        of = [max((limb(a, n[2]) for a, *_ in x), default=0) for n, x in zip(self.m.names, self.m.at)]; of += [of[a] for a, *_ in self.m.pairs]
        self.whose = np.array([limb(k, k[-1]) for k, i in zip(self.names, self.pick) for _ in i]+[of[strand(j)] for j in self.ring])
        z = np.concatenate([laid[k][0][i] for k, i in zip(self.names, self.pick)]+[x[self.ring]])[:, 2]; low = np.where(self.whose < 3, P.FORE[2][2]+2.5, P.HIND[1][2]-1.5)
        self.whose = np.where((self.whose > 0) & (z < low), self.whose+4, self.whose)          # 5 to 8: elbow and forearm, shank; they are covered by nothing but the skin of their own leg
        # Skin and fascia run straight from the point of the elbow and from the kneecap to the muscles round about, or the bone would stand out of a bent leg like a thorn.
        self.web = []
        for bone, group, to in WEB:
            for j, side in enumerate('LR'):
                u = laid[f'{bone}.{side}'][0]; tip = np.flatnonzero(u[:, 2] > u[:, 2].max()-.35) if bone == 'ulna' else np.arange(len(u)); tip = tip[thinned(u[tip], .6)]
                ring = np.array([(k*anatomy.STATIONS+s)*anatomy.AROUND+a for k, n in enumerate(self.m.names) if n[2] == side for s in to.get(n[0], ()) for a in range(0, anatomy.AROUND, 3)])
                self.web.append((f'{bone}.{side}', np.tile(tip, len(ring)), np.repeat(ring, len(tip)))); self.whose = np.r_[self.whose, np.full(len(tip)*len(ring)*len(ALONG), group+j)]
        w, v = flesh.w, flesh.v.astype(float); far = w[:, [8+5*j+4 for j in range(4)]].sum(1); tail = w[:, 28:-4].sum(1)
        y = v*[1, 0, 1]+np.abs(v)*[0, 1, 0]; off = lambda at: np.linalg.norm(y-at, axis=1); pit = step((ARMPIT[1]-off(ARMPIT[0]))/2)*step((off(POINT)-NEAR)/2)
        self.place = step(flesh.free/.6)*(1-step(far/.5))*(1-step((tail-.3)/.5))*(1-step((v[:, 0]-THROAT[0])/3)*step((THROAT[1]-v[:, 2])/3))*(1-pit); self.i = np.flatnonzero(self.place > .05)
        legs = np.c_[0*tail, *(w[:, 8+5*j:13+5*j].sum(1)+(w[:, 46+2*j:48+2*j].sum(1) if j < 2 else 0) for j in range(4))][self.i]; mine = np.where(legs.max(1) > .5, legs.argmax(1), 0); left = v[self.i, 1] > 0
        self.may = [self.i[[g in (0, m) or (m == 0 and (g % 2 == 1) == s) for m, s in zip(mine, left)]] for g in range(5)]+[self.i[mine == g] for g in range(1, 5)]
        self.own = [self.i[mine == g] for g in (0, 1, 2, 3, 4, 1, 2, 3, 4)]; self.hull = Hull(v, flesh.q); self.wide = w[:, :7].sum(1) > .7

    def points(self, b):
        laid = self.s.lay(b); m = self.m.lay(b).reshape(-1, 3)
        return np.concatenate([laid[k][0][i] for k, i in zip(self.names, self.pick)]+[m[self.ring]]+[laid[k][0][i]*(1-t)+m[j]*t for k, i, j in self.web for t in ALONG])

    def up(self, new):
        """The way the form faces without its folds."""
        f = self.f; n = mesh.normals(f.smooth(new, 30), f.q)[0]; n = f.smooth(n, 8); return n/np.linalg.norm(n, axis=1, keepdims=True)

    def lack(self, new, n, p, hidden, deep):
        """How far every piece of skin must come up. `hidden`: flesh that was found to lie within the body though the nearest skin says otherwise, because it is that of a fold; it is found once. `deep`: flesh so far below the skin that it is not looked at in every turn."""
        out = np.zeros(len(new)); i = np.flatnonzero(~(deep | hidden)); far, k = cKDTree(new).query(p[i]); true = mesh.normals(new, self.f.q)[0]; h = np.einsum('ij,ij->i', p[i]-new[k], true[k])
        away = np.zeros(len(p)); away[i] = far; deep[i[h < -DEEP]] = True; a = i[h > .01]
        for g in range(9):                              # what the skin of its own part covers needs no further look
            b = a[self.whose[a] == g]
            if len(b):
                d, k = cKDTree(new[self.own[g]]).query(p[b]); k = self.own[g][k]; a = np.setdiff1d(a, b[np.einsum('ij,ij->i', p[b]-new[k], true[k]) < -.8*d])
        if len(a):
            self.hull.set(new); out_ = self.hull.outside(p[a]); hidden[a[~out_]] = True; a = a[out_]
        for g in range(9):
            b = a[self.whose[a] == g]
            if len(b):
                b, far = p[b], away[b]; skin = self.may[g]; d, k = cKDTree(new[skin]).query(b, k=24); k = skin[k]; h = np.einsum('ijk,ijk->ij', b[:, None]-new[k], n[k]); h = np.minimum(h, 2.5*far[:, None])          # what has just come out of a fold lifts little yet, or the skin would jump
                h = h+SKIN*np.clip(h/.1, 0, 1)-ASIDE*np.maximum(d**2-h**2, 0)-OTHER*np.maximum(d-d[:, :1]-.25, 0)
                np.maximum.at(out, k.ravel(), h.ravel())
        return np.clip(out, 0, 3.)*self.place

    def pressed(self, p, new):
        i = self.soft; d, k = cKDTree(new).query(p[i]); n = mesh.normals(new, self.f.q)[0]; o = np.flatnonzero((d > GIVE) & (np.einsum('ij,ij->i', p[i]-new[k], n[k]) > 0))
        if len(o):
            self.hull.set(new); o = o[self.hull.outside(p[i[o]])]; p[i[o]] += (new[k[o]]-p[i[o]])*(1-GIVE*(2-np.exp(1-d[o]/GIVE))/d[o])[:, None]
        return p

    def __call__(self, new, b):
        f, p, new = self.f, self.points(b), np.asarray(new, float).copy(); lift, hidden, deep = np.zeros(len(new)), np.zeros(len(p), bool), np.zeros(len(p), bool); p = self.pressed(p, new)
        for turn, wide in enumerate(WIDE):
            if turn >= CLOTH:                            # there it runs smoothly over what lies below instead of keeping the folds it had
                new += (f.smooth(new, TIGHT[turn-CLOTH])-new)*(step(f.smooth(np.minimum(lift, .6), 14)/.12)*self.place)[:, None]
            if turn >= len(WIDE)-SMOOTHS:                # and pleats, where the skin faces against the form as a whole, are drawn out
                pleat = np.einsum('ij,ij->i', mesh.normals(new, f.q)[0], self.up(new)) < PLEAT; new += (f.smooth(new, DRAWN)-new)*(step(f.smooth(pleat.astype(float), 6)*3)*self.place)[:, None]
            hidden &= turn != CLOTH+1; deep &= turn not in (CLOTH, CLOTH+1, CLOTH+3)            # the cloth may have bared something
            n = self.up(new); push = self.lack(new, n, p, hidden, deep); add = f.smooth(push, wide)*SLOW
            if turn >= CLOTH:
                add = np.maximum(add, f.smooth(push, 1)*LAST)
            lift += add; new += add[:, None]*n; new[:, 2] = np.maximum(new[:, 2], np.minimum(.02, new[:, 2]-add*n[:, 2]))
        self.last = p, hidden
        return new

    def covered(self, new):
        """What is still bare at the very end is a point of a bone, a few millimetres of it."""
        p, new = self.last[0], new.copy(); hidden = np.zeros(len(p), bool); deep = np.arange(len(p)) >= sum(map(len, self.pick))          # the bones alone
        for _ in range(ENDS):
            n = self.up(new); push = self.lack(new, n, p, hidden, deep); add = np.minimum(np.where(self.wide, self.f.smooth(push, BROAD[0])*BROAD[1], self.f.smooth(push, 1)*1.5), .3); new += add[:, None]*n; new[:, 2] = np.maximum(new[:, 2], np.minimum(.02, new[:, 2]-add*n[:, 2]))
        return new
