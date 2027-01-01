"""The skeleton: every bone as a solid of its own, laid on the bones of any pose.

    python bones.py out/bones.png [stand | CLIP@SECONDS ...]        pictures of the bones alone, from the side, three-quarter, front and top (Blender)

`audit_bones.py` measures in all motions whether they lie under the skin and stay together, and draws them through the skin without Blender.

Measured on the mounted skeleton of one adult Ailurus styani, looked at from all sides in the viewer of its page (https://sketchfab.com/3d-models/ab29aaccbfdc4160bbf77b312b0fd6f2);
only lengths, widths and places were read off, the solids are built here from tubes, plates and balls. Checked against Makungu et al. 2015 (foreleg, doi 10.4102/ojvr.v82i1.953; hind leg, doi 10.1111/ahe.12077)
and, for the number of bones, against Roberts & Gittleman 1984 and Lynch et al. 2019: 7 vertebrae of the neck, 14 of the chest with a pair of ribs each, 6 of the loin, 3 of the sacrum, up to 19 of the tail.

The body of this animal is not that of the skeleton: the trunk is shorter and the head larger (AGENTS.md, "Deliberate exaggerations"). The bones follow the body: see `SIZES`.
A bone is measured in its own axes. For the long bones these are: from the upper joint to the lower one, to the front, outwards, as in muscles.py."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from pathlib import Path
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator, splev, splprep
from scipy.spatial.transform import Rotation, Slerp
import digits
import mouth as M
import poses as P
import shape as S

HERE = Path(__file__).resolve().parent
A = P.A
SIDES = (1, 'L'), (-1, 'R')
unit = lambda v: np.asarray(v, float)/np.linalg.norm(v, axis=-1, keepdims=True)


# ---------------------------------------------------------------- solids: distance to a surface, below 0 inside
def ball(at, r, turn=np.eye(3)):
    at, r = np.asarray(at, float), np.broadcast_to(np.asarray(r, float), 3)

    def d(p):
        q = (p-at)@turn
        k = np.linalg.norm(q/r, axis=1)
        return k*(k-1)/(np.linalg.norm(q/r**2, axis=1)+1e-9)
    return d, at-r.max(), at+r.max()


def tube(path, r, flat=None, up=(0, 1., 0), n=40):
    """Round a smooth line through the points of `path`; `r` at every point, `flat` the half width along `up` where it differs."""
    path = np.asarray(path, float); r = np.broadcast_to(np.asarray(r, float), len(path)); w = r if flat is None else np.broadcast_to(np.asarray(flat, float), len(path))
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    t = np.linspace(0, s[-1], n)
    c = PchipInterpolator(s, path)(t) if len(path) < 4 else np.array(splev(t/s[-1], splprep(path.T, u=s/s[-1], s=0, k=3)[0])).T
    r_, w_ = PchipInterpolator(s, r)(t), PchipInterpolator(s, w)(t)
    a, b = c[:-1], c[1:]; e = b-a; ee = (e*e).sum(1)+1e-12
    u = np.asarray(up, float); go = unit(np.gradient(c, axis=0))
    if abs(go@unit(u)).max() > .97:
        u = np.array([0, 0, 1.]) if abs(go[0, 2]) < .7 else np.array([1., 0, 0])
    U = unit(u-go*(go@u)[:, None])
    big = max(r_.max(), w_.max())

    def d(p):
        out = np.empty(len(p))
        for k in range(0, len(p), 20000):
            q = p[k:k+20000]
            x = np.clip(np.einsum('nij,ij->ni', q[:, None]-a, e)/ee, 0, 1)
            v = q[:, None]-a-x[..., None]*e
            i = (v**2).sum(2).argmin(1); j = np.arange(len(q)); x = x[j, i]; v = v[j, i]
            R, W, m = r_[i]*(1-x)+r_[i+1]*x, w_[i]*(1-x)+w_[i+1]*x, U[i]
            h = (v*m).sum(1); g = np.sqrt(np.maximum((v**2).sum(1)-h*h, 0))
            f = np.sqrt((h/W)**2+(g/R)**2)
            out[k:k+20000] = f*(f-1)/(np.sqrt((h/W**2)**2+(g/R**2)**2)+1e-9)
        return out
    return d, c.min(0)-big, c.max(0)+big


def plate(edge, half, at=lambda u: 0*u[:, 0], frame=np.eye(3), origin=(0, 0, 0), rim=0.):
    """A flat piece: `edge` its outline in the first two axes of `frame`, `half` its half thickness, `at` how far its middle stands out along the third. `rim` thickens the edge."""
    edge = np.asarray(edge, float)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([edge, edge[:1]]), axis=0), axis=1))]
    q = np.vstack([edge, edge[:1]])
    e = np.array(splev(np.linspace(0, 1, 90, endpoint=False), splprep(q.T, u=s/s[-1], s=0, k=3, per=1)[0])).T
    f = np.roll(e, -1, 0); g = f-e; gg = (g*g).sum(1)+1e-12
    o = np.asarray(origin, float)

    def d(p):
        x = (p-o)@frame.T; u = x[:, :2]; out = np.full(len(u), 9.); ins = np.zeros(len(u), bool)
        for a, b, v, l in zip(e, f, g, gg):
            t = np.clip((u-a)@v/l, 0, 1); out = np.minimum(out, np.hypot(*(u-a-t[:, None]*v).T))
            c = (a[1] > u[:, 1]) != (b[1] > u[:, 1])
            ins ^= c & (u[:, 0] < (b[0]-a[0])*(u[:, 1]-a[1])/(b[1]-a[1]+1e-12)+a[0])
        flat = np.where(ins, -out, out)
        h = (half(u) if callable(half) else half)+rim*np.exp(-(out/.25)**2)
        w = np.abs(x[:, 2]-at(u))-h
        k = np.maximum(np.c_[flat+h, w], -9)
        return np.minimum(k.max(1), 0)+np.hypot(np.maximum(flat+h, 0), np.maximum(w, 0))-.0
    c = np.array([[x, y, z] for x in (e[:, 0].min(), e[:, 0].max()) for y in (e[:, 1].min(), e[:, 1].max()) for z in (-1.2, 1.2)])@frame+o
    return d, c.min(0), c.max(0)


def solid(parts, step_=.07, blend=.12, holes=()):
    """The skin of the smooth sum of some solids less others: points and four-cornered faces (a net with one point in every cell that the surface passes)."""
    lo, hi = np.min([p[1] for p in parts], 0)-2*step_, np.max([p[2] for p in parts], 0)+2*step_
    n = np.ceil((hi-lo)/step_).astype(int)+1
    G = np.stack(np.meshgrid(*[np.arange(k) for k in n], indexing='ij'), -1).reshape(-1, 3)*step_+lo
    F = np.full(len(G), 3.)
    for f, a, b in parts:
        i = np.flatnonzero(((G > a-3*blend) & (G < b+3*blend)).all(1)); x = f(G[i]); y = F[i]
        h = np.maximum(blend-abs(x-y), 0)/blend
        F[i] = np.minimum(x, y)-h*h*blend/4
    for f, a, b in holes:
        i = np.flatnonzero(((G > a-2*blend) & (G < b+2*blend)).all(1)); x = -f(G[i]); y = F[i]
        h = np.maximum(blend/2-abs(x-y), 0)/(blend/2)
        F[i] = np.maximum(x, y)+h*h*blend/8
    return net(F.reshape(n), lo, step_)


def net(F, lo, h):
    n = np.array(F.shape); In = F < 0; count = np.zeros(n-1); place = np.zeros((*(n-1), 3)); idx = np.indices(n).transpose(1, 2, 3, 0).astype(float)
    cut = []
    for ax in range(3):
        a = [slice(None)]*3; b = [slice(None)]*3; a[ax], b[ax] = slice(0, -1), slice(1, None)
        x = In[tuple(a)] != In[tuple(b)]; i = np.argwhere(x); fa, fb = F[tuple(a)][x], F[tuple(b)][x]
        p = i.astype(float); p[:, ax] += fa/(fa-fb); cut.append((i, In[tuple(a)][x]))
        o1, o2 = [k for k in range(3) if k != ax]
        for u in (0, 1):
            for w in (0, 1):
                j = i.copy(); j[:, o1] -= u; j[:, o2] -= w
                ok = ((j >= 0) & (j < n-1)).all(1)
                np.add.at(count, tuple(j[ok].T), 1); np.add.at(place, tuple(j[ok].T), p[ok])
    num = np.full(count.shape, -1); num[count > 0] = np.arange((count > 0).sum())
    v = place[count > 0]/count[count > 0][:, None]*h+lo
    q = []
    for ax, (i, inside) in enumerate(cut):
        o1, o2 = (ax+1) % 3, (ax+2) % 3; c = []
        for u, w in ((1, 1), (0, 1), (0, 0), (1, 0)):
            j = i.copy(); j[:, o1] -= u; j[:, o2] -= w; c.append(num[tuple(j.T)])
        f = np.stack(c, 1); q.append(np.where(inside[:, None], f, f[:, ::-1]))
    q = np.vstack(q)
    # Even out the steps of the grid, without shrinking: once towards the neighbours, once back.
    e = np.vstack([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]); m = np.bincount(e[:, 0], minlength=len(v))[:, None]
    for k in (.5, -.52, .5, -.52):
        s = np.stack([np.bincount(e[:, 0], v[e[:, 1], j], len(v)) for j in range(3)], 1); v = v+k*(s/m-v)
    return v, q


# ---------------------------------------------------------------- the bones, left side, in their own axes, cm as on the mounted skeleton
def scapula():
    """From the middle of the upper edge to the middle of the head of the humerus 6.9 cm; to the front, outwards; 5 cm wide. Its spine divides it into a round front and a larger hind part, whose upper corner reaches far back."""
    edge = [(-.05, -.5), (.02, .45), (.6, 1.05), (1.6, 1.5), (2.8, 1.95), (3.7, 2.0), (4.5, 1.5), (5.1, .95), (5.7, .8), (6.05, .55), (6.05, -.45), (5.6, -.65), (4.7, -1.15), (3.7, -1.85), (2.7, -2.5), (1.8, -3.0), (1.1, -3.05), (.4, -2.5), (.05, -1.5)]
    bow = lambda u: .20*np.exp(-((u[:, 1]-.1)/.9)**2)-.05*np.abs(u[:, 1])
    ridge = [(.1, .12), (1.4, .4), (2.8, .8), (4.2, 1.12), (5.4, 1.32), (6.2, 1.42), (6.3, 1.2), (5.6, .8), (4.7, .0), (.2, -.05)]
    stand = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
    return [plate(edge, lambda u: .085+.15*S.step((u[:, 0]-4.3)/1.4), bow, rim=.03), plate(ridge, .085, lambda u: .12+.0*u[:, 0], stand),
            tube([(5.2, -.1, .1), (5.9, 0, .02)], [.4, .5], [.35, .45], (0, 0, 1)), tube([(5.7, .6, .1), (6.1, 1.1, -.1)], [.24, .15]),      # neck with the socket, coracoid process
            tube([(5.5, -.1, 1.25), (6.2, .25, 1.45), (6.55, .55, 1.4)], [.13, .17, .11], [.1, .11, .07], (0, 0, 1))], dict(holes=[ball((6.95, 0, 0), .86)], blend=.2, step_=.06)


def humerus(L=10.15):
    """Round head behind, square greater tubercle in front and outside, a strong crest down the front, broad lower end with the larger knob inside and a thin crest outside."""
    wide = [(6.6, -.05), (7.6, -.55), (8.7, -.95), (9.5, -1.35), (9.95, -1.2), (10.1, -.6), (10.1, .5), (9.9, .98), (9.2, 1.02), (8.3, .82), (7.4, .45), (6.8, .25)]
    across = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
    return [ball((0, -.12, -.05), (.82, .86, .82)), tube([(-.25, .55, .4), (.5, .62, .45), (1.3, .35, .3)], [.42, .45, .25], [.4, .4, .25]), tube([(.05, .4, -.55), (.7, .3, -.4)], [.32, .22]),
            tube([(.2, 0, 0), (1.6, .06, .05), (3.4, .16, .08), (5.2, .12, .03), (7., -.06, 0), (8.6, -.12, 0), (9.6, 0, 0)], [.62, .55, .5, .43, .4, .38, .36], [.62, .47, .4, .37, .38, .5, .6], (0, 0, 1)),
            tube([(1., .55, .28), (2.4, .62, .22), (3.8, .5, .14), (5., .3, .05)], [.2, .2, .16, .1], [.14, .13, .12, .1], (0, 0, 1)),
            plate(wide, .17, lambda u: .1+0*u[:, 0], across), tube([(L, .05, -.62), (L, .05, -.1), (L-.02, .08, .62)], [.5, .38, .42]), ball((L-.35, -.12, -1.22), (.34, .3, .28))], \
        dict(holes=[ball((L-.62, -.5, -.05), (.42, .34, .36))], blend=.24, step_=.06)


def ulna(L=9.25):
    """Behind and inside at the elbow, outside at the wrist. A square olecranon stands 1.3 cm above the joint."""
    return [tube([(-1.35, -.74, -.1), (-.5, -.76, -.12), (.5, -.62, -.12), (2., -.52, -.05), (4., -.36, .05), (6., -.2, .2), (8., -.08, .4), (9.2, 0, .55)], [.46, .42, .48, .4, .33, .27, .22, .2], [.3, .25, .3, .24, .2, .18, .18, .2], (0, 0, 1)),
            tube([(-1.42, -1.0, -.1), (-1.42, -.5, -.1)], [.24, .24], [.28, .28], (0, 0, 1)), tube([(.62, -.45, -.3), (.6, .1, -.42)], [.22, .16]), tube([(-.55, -.55, -.1), (-.62, -.2, -.05)], [.24, .15]), ball((9.3, 0, .56), (.32, .24, .24))], \
        dict(holes=[tube([(0, .05, -1.), (0, .05, 1.)], [.54, .54])], blend=.18)


def radius(L=9.25):
    """In front and outside at the elbow, inside at the wrist; bowed to the front, twice as broad below as above."""
    return [tube([(.56, .12, .28), (.75, .1, .28)], [.36, .36], [.52, .5], (0, 0, 1)), tube([(.7, .1, .28), (1.4, .1, .24), (3., .26, .12), (5., .42, -.05), (7., .42, -.2), (8.4, .24, -.28), (9.1, .1, -.3)], [.26, .24, .25, .28, .32, .4, .42], [.32, .24, .27, .3, .36, .58, .66], (0, 0, 1)),
            ball((1.75, -.08, .1), (.3, .17, .18)), tube([(9.2, .1, -.85), (9.45, .1, -.88)], [.22, .15])], dict(blend=.18)


def femur(L=10.9):
    """The head stands inwards on a short neck; the straight round shaft lies outside the line between the joints above and on it below."""
    return [ball((0, 0, 0), .66), tube([(.05, 0, 0), (.35, -.05, .75), (.7, -.05, 1.2)], [.4, .36, .5], [.42, .45, .55]), tube([(-.1, -.15, 1.55), (.6, -.12, 1.5), (1.5, 0, 1.3)], [.5, .5, .42], [.36, .42, .4], (0, 0, 1)),
            tube([(.9, 0, 1.25), (2.5, .1, 1.12), (5., .15, .82), (7.5, .1, .45), (9.3, .02, .15), (10.2, 0, .02)], [.48, .43, .42, .44, .52, .56], [.55, .46, .45, .5, .72, .9], (0, 0, 1)), ball((1.9, -.3, .75), (.4, .22, .25)),
            tube([(9.3, .38, 0), (10.1, .46, 0), (10.8, .32, 0)], [.36, .38, .38], [.55, .66, .6], (0, 0, 1)), ball((10.55, -.28, -.55), (.68, .72, .42)), ball((10.55, -.28, .55), (.66, .72, .42))], \
        dict(holes=[ball((10.95, -.6, 0), (.55, .5, .22)), tube([(9.4, 1.16, 0), (10.4, 1.12, 0), (11.3, .85, 0)], [.26, .28, .24], [.3, .34, .3], (0, 0, 1))], blend=.26)


def patella():
    return [ball((0, 0, 0), (.5, .2, .38))], dict(blend=.1)


def tibia(L=11.):
    """Three-cornered above with a crest in front, round below; the knob of the inner ankle reaches below the joint."""
    return [tube([(.45, -.12, 0), (.75, -.1, 0)], [.62, .55], [1.0, .85], (0, 0, 1)), tube([(.6, .1, 0), (2., .16, -.02), (4., .1, -.08), (7., 0, -.1), (9.5, -.02, -.05), (10.4, 0, 0)], [.6, .52, .44, .37, .4, .45], [.75, .42, .36, .35, .45, .62], (0, 0, 1)),
            tube([(.75, .62, 0), (1.9, .55, .02), (3.4, .36, 0), (5., .2, 0)], [.24, .2, .16, .1], [.22, .15, .12, .1], (0, 0, 1)), tube([(10.3, 0, -.5), (11.0, 0, -.62)], [.32, .22], [.18, .14], (0, 0, 1))], \
        dict(holes=[tube([(11.0, 0, -.42), (11.0, 0, .5)], [.42, .42])], blend=.2)


def fibula(L=11.):
    return [tube([(.75, -.45, .95), (2., -.52, .95), (5., -.45, .85), (8.5, -.25, .72), (10.4, -.05, .72), (11.0, -.05, .72)], [.36, .19, .17, .18, .3, .24], [.2, .15, .15, .16, .22, .17], (0, 0, 1))], dict(blend=.1)


def pelvis():
    """From the hip joint: to the front, outwards, up, as the animal stands. Ilium steep, its wing turned a little outwards; ischium and pubis round the obturator foramen."""
    t = np.radians(SLOPE)
    f, g = np.array([np.cos(t), 0, np.sin(t)]), np.array([-np.sin(t), 0, np.cos(t)])              # up the ilium, and to its back
    at = lambda a, b, y: f*a+g*b+np.array([0, y, 0])
    wing = np.array([f, g*.95+np.array([0, .25, 0]), np.cross(f, g*.95+np.array([0, .25, 0]))]); wing = np.array([unit(w) for w in wing])
    edge = [(1.5, -.42), (2.4, -.6), (3.4, -.95), (4.6, -1.1), (5.7, -.95), (6.35, -.35), (6.45, .45), (6.0, 1.0), (5.0, 1.05), (3.9, .75), (2.7, .5), (1.5, .45)]
    return [plate(edge, .14, lambda u: -.32*S.step((u[:, 0]-2.2)/4.)*(1+.6*np.clip(-u[:, 1], -1, 1)), wing, at(0, 0, -1.35), rim=.09), tube([at(0, 0, -.55), at(1.2, .02, -1.1), at(2.6, 0, -1.4)], [.62, .42, .4], [.55, .3, .22]),
            tube([at(0, .15, -.6), at(-1.3, .42, -.55), at(-2.6, .3, -.25), at(-3.1, -.25, -.1)], [.5, .4, .42, .4], [.36, .26, .3, .34]),                                              # ischium to its tuber
            tube([at(-.1, -.4, -.7), at(-.45, -1.5, -1.7), at(-.7, -2.1, -2.9)], [.36, .28, .34], [.28, .22, .3]),                                                                        # pubis to the middle
            tube([at(-3.05, -.4, -.2), at(-2.9, -1.4, -1.3), at(-2.4, -2.0, -2.4), at(-1.5, -2.25, -3.05), at(-.7, -2.1, -3.0)], [.36, .27, .25, .27, .3], [.3, .22, .22, .24, .28])], \
        dict(holes=[ball((0, .1, 0), .7)], blend=.25)


def vertebra(kind, l, k=1.):
    """To the front, to the left, up, from the middle of the body. `l` its length, `k` its size across."""
    b = .5*l-.06; x = l/1.5
    body = [tube([(-b, 0, 0), (0, 0, 0), (b, 0, 0)], [.33, .27, .33], [.47, .36, .47])]
    ring = [tube([(-.32*l, s*.3, .28), (-.3*l, s*.36, .6), (-.3*l, s*.12, .95)], [.2*x, .2*x, .22*x], [.1]*3) for s in (1, -1)]+[tube([(.2*l, s*.34, .25), (.22*l, s*.38, .6), (.12*l, s*.12, .95)], [.24*x, .22*x, .25*x], [.1]*3) for s in (1, -1)]
    roof = [tube([(-.42*l, 0, .98), (.35*l, 0, .98)], [.1, .1], [.26, .26])]
    lie = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
    if kind == 'loin':
        spine = [(-.42*l, .95), (.36*l, .95), (.4*l, 1.45), (.38*l, 1.95), (.1*l, 2.08), (-.3*l, 2.0), (-.3*l, 1.5)]
        more = [tube([(.5*l, s*.36, .72), (.62*l, s*.4, 1.02)], [.2, .15]) for s in (1, -1)]+[tube([(-.42*l, s*.22, .9), (-.62*l, s*.24, .85)], [.16, .12]) for s in (1, -1)]
        more += [tube([(.12*l, s*.42, .0), (.42*l, s*.95, -.12), (.66*l, s*1.4, -.28)], [.09, .09, .06], [.3, .28, .12], (1, 0, 0)) for s in (1, -1)]
    elif kind == 'chest':
        spine = [(-.36*l, .95), (.3*l, .95), (.2*l, 1.4), (.06*l, 1.95), (-.2*l, 2.05), (-.46*l, 1.95), (-.42*l, 1.4)]
        more = [tube([(0, s*.36, .55), (0, s*.8, .72)], [.2, .17]) for s in (1, -1)]+[tube([(.4*l, s*.24, .88), (.55*l, s*.24, .88)], [.12, .09]) for s in (1, -1)]
    elif kind == 'neck':
        spine = [(-.3*l, .92), (.25*l, .92), (.12*l, 1.3), (-.12*l, 1.4), (-.28*l, 1.25)]
        more = [tube([(.1*l, s*.45, .1), (-.05*l, s*.85, -.1), (-.3*l, s*1.1, -.25)], [.15, .15, .1], [.26, .24, .15], (1, 0, 0)) for s in (1, -1)]+[tube([(.3*l, s*.42, .62), (.55*l, s*.45, .7)], [.18, .13]) for s in (1, -1)]+[tube([(-.3*l, s*.42, .68), (-.55*l, s*.45, .62)], [.18, .13]) for s in (1, -1)]
    parts = body+ring+roof+[plate(spine, .075, lambda u: 0*u[:, 0], lie, rim=.04)]+more
    return parts, dict(blend=.14)


def axis_():
    """Second vertebra of the neck: a tooth in front, a long blade above."""
    lie = np.array([[1., 0, 0], [0, 0, 1.], [0, -1., 0]])
    return [tube([(-.7, 0, 0), (0, 0, 0), (.6, 0, 0), (1.05, 0, .06)], [.33, .28, .3, .16], [.45, .36, .5, .16]), plate([(-1.05, 1.55), (-.8, .95), (.5, .9), (1.05, 1.2), (.95, 1.65), (.2, 1.75), (-.6, 1.85)], .09, lambda u: 0*u[:, 0], lie, rim=.05)] + \
        [tube([(0, s*.36, .25), (0, s*.42, .6), (0, s*.14, .95)], [.45, .42, .5], [.11]*3) for s in (1, -1)]+[tube([(-.2, s*.42, .1), (-.7, s*.75, -.05)], [.14, .1]) for s in (1, -1)]+[ball((.55, s*.45, .15), (.2, .32, .28)) for s in (1, -1)], dict(blend=.15)


def atlas():
    """First vertebra of the neck: a ring with broad wings."""
    return [tube([(0, .52*np.cos(a), .35+.52*np.sin(a)) for a in np.linspace(-np.pi, np.pi, 17)], .17)] + \
        [tube([(.02, s*.5, .3), (-.08, s*1., .2), (-.22, s*1.45, .02)], [.13, .11, .07], [.42, .5, .36], (1, 0, 0)) for s in (1, -1)]+[ball((.15, s*.42, .15), (.32, .24, .3)) for s in (1, -1)], dict(blend=.14)


def sacrum(l):
    """Three vertebrae grown together, narrowing to the tail; its wings carry the ilium."""
    return [tube([(.5*l, 0, 0), (0, 0, .02), (-.5*l, 0, 0)], [.36, .27, .25], [.55, .46, .36]), tube([(.4*l, 0, .75), (-.45*l, 0, .6)], [.2, .14], [.42, .28])] + \
        [tube([(.45*l, s*.4, .15), (.2*l, s*.95, .25), (-.1*l, s*.8, .2), (-.48*l, s*.6, .1)], [.3, .32, .2, .14], [.3, .3, .2, .16]) for s in (1, -1)]+[tube([(x*l, 0, .8), (x*l-.08, 0, 1.3-.25*k)], [.12, .09], [.07, .07]) for k, x in enumerate((.32, 0, -.32))], dict(blend=.2)


def caudal(k, l):
    """Vertebra k of the tail: the first short and winged like small ones of the loin, from the seventh on dumb-bells that grow thinner."""
    r = np.interp(k, (0, 4, 9, 17), (.33, .3, .25, .1)); w = np.interp(k, (0, 3, 6, 8), (.85, .7, .4, 0)); b = l/2-.05
    out = [tube([(-b, 0, 0), (-.25*l, 0, 0), (.25*l, 0, 0), (b, 0, 0)], [r, .62*r, .62*r, r], [1.15*r, .7*r, .7*r, 1.15*r])]
    if w > .2:
        out += [tube([(0, s*.25, 0), (-.12*l, s*w, -.05)], [.1, .07], [.24*l, .12*l], (1, 0, 0)) for s in (1, -1)]
    if k < 5:
        out += [tube([(-.3*l, 0, .42), (.3*l, 0, .42)], [.12, .12], [.16, .16]), tube([(0, 0, .45), (-.05, 0, .78-.08*k)], [.1, .07], [.2*l, .12*l], (1, 0, 0))]
    return out, dict(blend=.12, step_=.055)


# The skull in the measure of the head tables (panda.HEAD, before the head is made larger). Laid in by the joint of the jaw and the front teeth, as in mouth.py; that turns the mounted skull 27 degrees nose down and makes it .91 as large.
def sk(e, up, side=0.):
    """Along the mounted skull from the joint of the jaw to the front, up, sideways, cm."""
    c, s = np.cos(np.radians(27.5)), np.sin(np.radians(27.5))
    e, up, side = np.broadcast_arrays(np.asarray(e, float), up, side)
    return np.stack([M.JOINT[0]+.91*(c*e+s*up), .91*side, M.JOINT[2]+.91*(-s*e+c*up)], -1)


def skull():
    turn = np.array([sk(1, 0)-sk(0, 0), sk(0, 0, 1)-sk(0, 0), sk(0, 1)-sk(0, 0)]).T/.91
    egg = lambda e, up, r, side=0.: ball(sk(e, up, side), np.array(r)*.91, turn)
    out = [egg(-1.0, 1.75, (2.35, 1.95, 1.85)), egg(.7, 1.95, (2.6, 1.55, 1.65)), egg(-1.5, .45, (1.6, .95, .7)),                                                                                                                 # brain case
           tube(sk([-3.1, -2.6, -1.2, .3, 1.8], [2.0, 2.9, 3.62, 3.72, 3.3]), [.14, .2, .2, .2, .16], .12),                                                                                       # crest on the crown
           tube(sk([-3.1, -2.95, -2.2, -1.3], [2.1, 1.7, .6, -.1], [0, .9, 1.5, 1.6]), [.18, .2, .22, .2]), tube(sk([-3.1, -2.95, -2.2, -1.3], [2.1, 1.7, .6, -.1], [0, -.9, -1.5, -1.6]), [.18, .2, .22, .2]),
           egg(2.6, 1.9, (1.9, 1.15, 1.35)), tube(sk([2.6, 3.8, 5.2, 6.3], [1.7, 1.4, .7, .1]), [1.1, 1.2, 1.05, .72], [1.0, 1.15, 1.1, .8]), egg(6.35, -.25, (.85, .85, .55)), tube(sk([3., 4.6, 6.6], [.3, 0, -.45]), [.55, .55, .4], [1.5, 1.45, .85])]
    for s in (1, -1):
        out += [tube(sk([-.55, -.1, 1., 2.2, 3.2, 3.9, 4.1], [.35, .75, 1.35, 1.2, .85, .55, .15], s*np.array([2.1, 3.2, 4.0, 3.95, 3.3, 2.5, 2.0])), [.3, .34, .32, .32, .42, .5, .45], [.32, .22, .17, .17, .2, .26, .3]),      # cheek arch
                tube(sk([3.1, 2.95, 2.75], [2.5, 2.2, 1.85], s*np.array([1.1, 1.65, 1.9])), [.3, .24, .1]), tube(sk([2.75, 2.7], [1.0, 1.6], s*np.array([3.65, 3.45])), [.25, .08]),              # brow spine and its counterpart below
                egg(-.9, -.3, (.75, .5, .45), s*1.1), egg(-2.45, -.15, (.4, .3, .4), s*.55), gums(M.UPPER, 1, s), gums(M.UPPER, 1, s, 1.35, .74, 1.2)]                                                                                             # bulla, joint for the atlas
    holes = [egg(3.35, 1.3, (.9, .85, .85), s*1.85) for s in (1, -1)]+[egg(1.8, .9, (1.3, .6, 1.2), s*2.35) for s in (1, -1)]+[tube(sk([6.5, 7.6], [.75, .55]), [.5, .5], [.42, .42]), egg(-2.9, .05, (.7, .42, .4))]
    return out, dict(holes=holes, blend=.3, step_=.09)


def gums(rows, up, s, high=.62, narrow=.94, thick=1.):
    """The bone that holds a row of teeth."""
    p = np.array([(x-.12, s*y*narrow, float(M.bite(x))+up*high) for _, x, y, *_ in rows]); return tube(p[::-1], [.32*thick]*len(p), thick*np.interp(p[::-1, 0], (9, 12, 13.2), (.36, .3, .2)))


def teeth(rows, up):
    out = []
    for name, x, y, l, w, h in rows:
        z = float(M.bite(x)); r = np.array([l, w, .75*h])*(1.05 if name != 'C' else 1.)
        for s in (1, -1):
            if name == 'C':
                out.append(tube([(x, s*y, z+up*.7), (x+.05, s*y, z+up*.25), (x-.02, s*y, z-up*.42)], [.26, .22, .05], [.19, .17, .04]))
            else:
                out.append(ball((x, s*y, z+up*.3), r))
    return out


def upper_teeth():
    return teeth(M.UPPER, 1), dict(blend=.05, step_=.07)


def mandible():
    """Steep branch, high coronoid process, joint above the row of teeth; strongly bent lower edge."""
    out = []
    branch = [(.0, .15), (.55, 1.25), (1.0, 1.5), (1.5, 1.2), (1.75, .2), (2.2, -1.0), (2.1, -2.3), (1.2, -2.7), (.3, -2.0), (-.35, -1.6), (-.4, -1.35), (.2, -1.1), (.05, -.4), (-.2, -.1)]
    f = np.array([sk(1, 0)-sk(0, 0), sk(0, 1)-sk(0, 0), [0, 0, 0]])/.91
    for s in (1, -1):
        lean = f.copy(); lean[2] = [0, s, 0]
        o = sk(0, 0, 2.35*s)
        out += [plate(np.array(branch)*.91, .17, lambda u: 0*u[:, 0], lean, o), tube(sk([-.05, .0, .05], [0, 0, 0], s*np.array([1.9, 2.35, 2.9])), [.22, .26, .2]),
                tube(sk([1.4, 2.8, 4.4, 5.8, 6.5], [-2.0, -2.2, -2.0, -1.65, -1.35], s*np.array([2.25, 2.0, 1.55, 1.0, .3])), [.8, .72, .7, .68, .6], [.27, .32, .36, .4, .4]), gums(M.LOWER, -1, s)]
    return out+teeth(M.LOWER, -1), dict(blend=.18, step_=.08)


LOIN, CHEST, NECK = 6, 14, 7
SLOPE = 54                                              # degrees between ilium and ground in the standing animal; 59 in the mounted skeleton, whose tail hangs
# The middle line of the bodies of the vertebrae in the standing animal, from the front of the sacrum to the skull. It lies under the line of joints `poses.SPINE` by about a centimetre: a spinous process
# is 2 cm high, and the lean skin of the back leaves no room for it above that line.
COLUMN = np.array([(12.7, 24.35), (16., 25.45), (20., 25.95), (24., 25.75), (28.2, 25.05), (32., 24.0), (35.5, 22.75), (38.4, 21.6), (40.6, 20.75), (42.6, 20.65), (44.95, 21.75)])
SACRAL = np.array([(12.7, 24.35), (8.75, 23.25)])
TAIL = np.array([1.15, 1.15, 1.25, 1.4, 1.75, 2.3, 2.75, 3.0, 3.05, 3.0, 2.9, 2.75, 2.6, 2.4, 2.15, 1.9, 1.65, 1.45])     # lengths, cm; together 38.6
SIZES = dict(vertebrae=.93, ribs=.93)                    # across; along the back the bones have what is left between sacrum and skull, .85 of the mounted skeleton


def column():
    """Places, turns and lengths of the 27 vertebrae in front of the sacrum in the standing animal, from the last of the loin to the atlas."""
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(COLUMN, axis=0), axis=1))]
    f = [PchipInterpolator(s, COLUMN[:, j]) for j in (0, 1)]
    t = np.linspace(0, s[-1], 800); q = np.stack([g(t) for g in f], 1); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    want = np.r_[np.linspace(2.25, 2.2, LOIN), np.linspace(1.6, 1.28, CHEST), np.linspace(1.15, 1.25, NECK-2), 1.7, .75]
    end = np.interp(38.6, q[:, 0], t)                    # between chest and neck
    n = LOIN+CHEST
    want = np.r_[want[:n]/want[:n].sum()*end, want[n:]/want[n:].sum()*(t[-1]-end)]
    a = np.cumsum(want)-want/2; at = lambda x: np.stack([np.interp(x, t, q[:, j]) for j in (0, 1)], -1)
    d = unit(at(a+.4*want)-at(a-.4*want)); p = at(a)
    R = np.array([[[c, 0, -s_], [0, 1, 0], [s_, 0, c]] for c, s_ in d])
    return np.c_[p[:, 0], 0*a, p[:, 1]], R, want


# Ribs, left side, first to last: where they stand on the column in shares of its height over the breastbone. For each: how far the outermost point lies out, where the bony rib ends (behind its vertebra, below it as a share
# of the depth of the chest there, out), and how far in front of that its cartilage meets the breastbone; from the tenth on it leans on that of the rib before.
RIBS = [(1.6, .35, .62, 1.4, .3), (2.1, .4, .70, 1.9, .6), (2.5, .6, .76, 2.35, .9), (2.9, .85, .80, 2.75, 1.15), (3.35, 1.1, .82, 3.15, 1.4), (3.8, 1.35, .82, 3.55, 1.7), (4.15, 1.6, .81, 3.9, 2.0), (4.4, 1.85, .79, 4.1, 2.3), (4.5, 2.1, .78, 4.2, 2.6),
        (4.45, 2.35, .77, 4.15, None), (4.3, 2.55, .75, 4.0, None), (4.05, 2.7, .71, 3.75, None), (3.6, 2.7, .62, 3.35, None), (3.0, 2.3, .48, 2.8, None)]
STERNUM = np.array([(38.0, 17.0), (36.0, 16.25), (33.5, 15.6), (31.0, 15.25), (28.5, 15.15), (26.6, 15.3)])      # from the first rib to the last cartilage
FLOOR = np.array([(18., 15.9), (22., 15.5), (26.6, 15.2), (31., 15.2), (33.5, 15.6), (36., 16.25), (38., 17.)])    # height of the lower edge of the chest


def breast(t):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(STERNUM, axis=0), axis=1))]
    p = PchipInterpolator(s/s[-1], STERNUM)(np.clip(t, 0, 1))
    return np.stack([p[..., 0], 0*p[..., 0], p[..., 1]], -1)


@dataclass
class Bone:
    name: str
    v: np.ndarray                                       # in the standing animal
    q: np.ndarray
    key: tuple                                          # what carries it: see `Skeleton.frames`


def mirrored(v, q):
    return v*[1, -1, 1], q[:, ::-1]


def along(a, b, front=1.):
    """Axes of a long bone in the standing animal, as in muscles.along: down the bone, to the front, outwards (left side)."""
    d = unit(np.asarray(b, float)-a); y = np.array([0, 1., 0]); y = unit(y-d*(y@d)); f = np.cross(d, y)
    f = f*np.sign(f[0]) if abs(f[0]) > .2 else f*np.sign(f[2])
    return np.array([d, f*front, y])


def small(points, r, ends=1.):
    """A small long bone of hand or foot: thick at both ends."""
    p = np.asarray(points, float); c = [p[0], p[0]*.72+p[-1]*.28, p[0]*.3+p[-1]*.7, p[-1]]
    return solid([tube(c, [r*1.25*ends, r*.8, r*.75, r*1.2*ends], n=14)], max(.045, r*.3), .05)


def claw(tip, go, r):
    """The last bone with its horn sheath, strongly bent."""
    k = np.array([0, 0, 1.])
    return solid([tube([tip-go*.55+k*.12, tip+k*.2, tip+go*.5+k*.1, tip+go*.85-k*.35], [.2, .24, .16, .03], [.14, .12, .08, .025], np.cross(k, go), n=16)], .055, .05)


def knuckle(paw, k):
    """Where the metapodial of a digit ends and the toe begins, in the standing animal."""
    go, up = paw.claws[k][1], np.array([0, 0, 1.])
    return paw.a[k]-go*.15-up*.35 if paw.kind == 'fore' or k not in (0, 4) else paw.b[k]-go*(1.25 if k == 0 else 1.75)+up*.2


def middle(paw, k):
    """Where the last two bones of a digit bend against the first."""
    return paw.b[k]-paw.claws[k][1]*(.65 if k == 0 else .55)+np.array([0, 0, .38 if k == 0 else .32])


def foot(kind):
    """Bones of the left foot in the standing animal: name, solid, and which part of the foot carries it (0 the foot, 1 to 5 a digit)."""
    paw = S.Paw(kind); out = []; put = lambda name, vq, part=0, tip=0: out.append((name, *vq, part, tip))
    if kind == 'fore':
        w = np.asarray(P.FORE[3], float)
        egg = lambda name, d, r: put(name, solid([ball(w+d, r)], .055, .05))
        egg('scapholunate', (.35, -.35, -.1), (.42, .62, .33)); egg('triquetrum', (.38, .55, -.12), (.36, .36, .32)); put('accessory carpal', solid([tube([w+(-.1, .75, -.3), w+(-.8, 1.1, -.75)], [.24, .32], [.22, .28])], .055, .05))
        egg('trapezium', (.55, -.95, -.35), (.3, .28, .28)); egg('trapezoid', (.85, -.5, -.18), (.28, .27, .27)); egg('capitate', (.98, -.05, -.15), (.33, .26, .33)); egg('hamate', (.92, .45, -.2), (.36, .36, .33))
        put('false thumb', solid([tube([w+(.35, -1.2, -.5), w+(-.05, -1.6, -.95), w+(-.35, -1.65, -1.3)], [.27, .25, .16], [.2, .2, .13])], .055, .05))
        root = [w+(x, y, z) for x, y, z in ((.7, -1.25, -.5), (1.1, -.65, -.25), (1.2, -.1, -.2), (1.1, .4, -.25), (.75, .85, -.4))]; r = (.25, .22, .23, .23, .25)
    else:
        w = np.asarray(P.HIND[2], float)
        put('talus', solid([tube([w+(0, -.45, -.05), w+(0, .45, -.05)], [.42, .42]), tube([w+(.2, -.2, -.3), w+(1.0, -.45, -.65)], [.38, .36])], .06, .15))
        put('calcaneus', solid([tube([w+(-1.6, .2, -1.32), w+(-.9, .2, -1.05), w+(.1, .25, -.95), w+(1.1, .45, -1.25)], [.46, .34, .42, .32], [.34, .24, .42, .32])], .06, .1))
        egg = lambda name, d, r: put(name, solid([ball(w+d, r)], .055, .05))
        egg('navicular', (1.5, -.5, -.95), (.26, .5, .42)); egg('cuboid', (1.7, .45, -1.5), (.55, .4, .36)); egg('cuneiform 1', (1.5, -1.1, -1.35), (.36, .26, .33)); egg('cuneiform 2', (1.98, -.62, -1.15), (.28, .22, .3)); egg('cuneiform 3', (2.05, -.18, -1.2), (.38, .27, .33))
        root = [w+(x, y, z) for x, y, z in ((1.75, -1.3, -1.55), (2.2, -.7, -1.38), (2.3, -.2, -1.4), (2.2, .35, -1.65), (1.9, .85, -1.9))]; r = (.23, .2, .21, .21, .23)
    for k in range(5):
        tip, go = paw.b[k], paw.claws[k][1]
        up = np.array([0, 0, 1.]); head = knuckle(paw, k); mid = middle(paw, k); end = tip+go*.18+up*.05
        if k == 0 and kind == 'fore':                    # the innermost digit turns about the root of its metacarpal
            put('metapodial 1', small([root[0], tip-go*.75+up*.38], r[0]), 1); put('digit 1, 1', small([mid, end-go*.1], .19), 1, 1); put('digit 1, claw', claw(end+go*.3, go, r[0]), 1, 1); continue
        put(f'metapodial {k+1}', small([root[k], head], r[k]))
        if k:                                            # the first digit has two phalanges, the others three
            put(f'digit {k+1}, 1', small([head+go*.1, mid-go*.05], .2), k+1); put(f'digit {k+1}, 2', small([mid, end], .17), k+1, 1)
        else:
            put(f'digit {k+1}, 1', small([head+go*.1, end-go*.1], .19), k+1)
        put(f'digit {k+1}, claw', claw(end+go*.3, go, r[k]), k+1, 1)
    return out




def built():
    """All bones in the standing animal."""
    out = []

    def add(name, vq, key):
        v, q = np.asarray(vq[0], float), np.asarray(vq[1]); a, b, c, d = (v[q[:, i]] for i in range(4))
        out.append(Bone(name, v, q if np.einsum('ij,ij->', a+b+c+d, np.cross(c-a, d-b)) > 0 else q[:, ::-1], key))      # some bones are drawn in left-handed axes: all skins face outwards
    both = lambda name, vq, key: [add(f'{name}.{n}', vq if s == 1 else mirrored(*vq), (*key, n)) for s, n in SIDES]
    p, R, l = column()
    names = [f'L{k}' for k in range(LOIN, 0, -1)]+[f'T{k}' for k in range(CHEST, 0, -1)]+[f'C{k}' for k in range(NECK, 0, -1)]
    for i, name in enumerate(names):
        k = SIZES['vertebrae']
        if name in ('C1', 'C2'):
            v, q = solid((atlas() if name == 'C1' else axis_())[0], blend=.15); v = v*[l[i]/(.75 if name == 'C1' else 1.7), k, k]
        else:
            parts, how = vertebra(dict(L='loin', T='chest', C='neck')[name[0]], l[i]/k); v, q = solid(parts, **how); v = v*k
            if name[0] == 'T':                            # the spinous processes are highest in the front of the chest and lean backwards there
                n = int(name[1:]); up = np.clip(v[:, 2]-.9, 0, None); v[:, 0] -= up*np.interp(n, (1, 4, 10, 11), (.25, .6, .35, 0)); v[:, 2] += up*np.interp(n, (1, 3, 6, 14), (.05, .15, 0, -.05))
        add(name, (v@R[i].T+p[i], q), ('column', p[i]))
    a, b = (np.array([x, 0, z]) for x, z in SACRAL); d = unit(a-b); m = (a+b)/2
    v, q = solid(sacrum(np.linalg.norm(a-b))[0], blend=.2); T = np.array([d, [0, 1, 0], np.cross(d, [0, 1, 0])]); add('sacrum', (v@T+m, q), ('pelvis',))
    parts, how = pelvis(); v, q = solid(parts, **how); both('hip bone', (v+P.HIND[0], q), ('pelvis',))
    for name, bone, joints, front, key in (('scapula', scapula, P.FORE[:2], 16., 'blade'), ('humerus', humerus, P.FORE[1:3], 0, 'arm'), ('ulna', ulna, P.FORE[2:4], 0, 'ulna'), ('radius', radius, P.FORE[2:4], 0, 'radius'),
                                           ('femur', femur, P.HIND[:2], 0, 'thigh'), ('tibia', tibia, P.HIND[1:3], 0, 'shin'), ('fibula', fibula, P.HIND[1:3], 0, 'shin')):
        parts, how = bone(); v, q = solid(parts, **how); joints = np.array(joints, float); T = along(*joints)
        long = dict(scapula=6.9, humerus=10.15, ulna=9.25, radius=9.25, femur=10.9, tibia=11., fibula=11.)[name]
        k = np.linalg.norm(joints[1]-joints[0])/long
        if front:                                        # the blade lies on the ribs, which narrow to the front: its front edge is turned inwards
            c, s = np.cos(np.radians(front)), np.sin(np.radians(front)); v = v@np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        both(name, (v*[k, k, k]@T+joints[0], q), (key,))
    parts, how = patella(); v, q = solid(parts, **how); T = along(*np.array(P.HIND[1:3], float)); both('patella', (v@T, q), ('patella',))
    for kind, n in (('fore', 'hand'), ('hind', 'foot')):
        for name, v, q, part, tip in foot(kind):
            both(f'{n}, {name}', (v, q), (n, part, tip))
    parts, how = skull(); add('skull', (lambda v, q: (A.grown(v+A.HEAD), q))(*solid(parts, **how)), ('head',))
    parts, how = upper_teeth(); add('upper teeth', (lambda v, q: (A.grown(v+A.HEAD), q))(*solid(parts, **how)), ('head',))
    parts, how = mandible(); add('mandible', (lambda v, q: (A.grown(v+A.HEAD), q))(*solid(parts, **how)), ('jaw',))
    for k, x in enumerate(TAIL):
        parts, how = caudal(k, x); add(f'Ca{k+1}', solid(parts, **how), ('tail', k))
    return out


@lru_cache(None)
def bones():
    """`built`, kept in out/ until this file or the size table changes."""
    key = hashlib.sha256(b''.join(Path(f).read_bytes() for f in (__file__, A.__file__, S.__file__))).hexdigest()[:8]
    f = HERE/'out'/f'bones_{key}.npz'
    if not f.exists():
        b = built(); f.parent.mkdir(exist_ok=True)
        for old in f.parent.glob('bones_*.npz'):
            old.unlink()
        np.savez_compressed(f, names=np.array([x.name for x in b]), keys=np.array([repr(tuple(k.tolist() if isinstance(k, np.ndarray) else k for k in x.key)) for x in b]), **{f'v{i}': x.v.astype('f4') for i, x in enumerate(b)}, **{f'q{i}': x.q.astype('i4') for i, x in enumerate(b)})
    import ast
    z = np.load(f)
    return [Bone(str(n), z[f'v{i}'].astype(float), z[f'q{i}'], ast.literal_eval(str(k))) for i, (n, k) in enumerate(zip(z['names'], z['keys']))]


# ---------------------------------------------------------------- laid on a pose
def mat(R, old, new):
    return np.c_[R, np.asarray(new)-R@np.asarray(old)]


def put(m, v):
    return v@m[:, :3].T+m[:, 3]


def column_frames(b, at):
    """Where the vertebrae standing at `at` go: the turn between those of the nearest bones of the back, the place as the flesh there goes."""
    f = b.back+[b.head]; x = np.r_[P.MIDDLE, 46.2]
    R = Rotation.from_matrix([g.R for g in f]); near = np.clip(at[:, 0], x[0], x[-1])
    turn = Slerp(x, R)(near).as_matrix()
    i = np.clip(np.searchsorted(x, near)-1, 0, len(x)-2); t = (near-x[i])/(x[i+1]-x[i]); t = t*t*(3-2*t)
    new = np.array([(1-u)*f[j](p)+u*f[j+1](p) for p, j, u in zip(at, i, t)])
    return [mat(r, o, n) for r, o, n in zip(turn, at, new)]


def rib(k, V, C, base, depth):
    """The line of rib k (0 the first) of the left side: bone, then cartilage. V carries its vertebra, C the breastbone."""
    out, back, down, end, on = RIBS[k]
    p = base[k]; z = depth[k]
    q = np.array([(p[0]+.05, .45, p[2]+.15), (p[0]-.05, .95, p[2]+.62), (p[0]-.12*back-.1, out*.62, p[2]+.35), (p[0]-.42*back, out*.96, p[2]-.24*z), (p[0]-.75*back, out, p[2]-.5*z), (p[0]-back, end, p[2]-down*z)])
    return put(V, q)


def rib_at(k):
    """The line of the left rib k (0 the first) in the standing animal, 40 points from the back to the cartilage."""
    s = _standing(); return s.lines[k]


@lru_cache(None)
def _standing():
    s = Skeleton(); s.cage(P.standing(), keep=True); return s


class Skeleton:
    def __init__(self):
        self.bones = bones(); paw = S.Paw('hind'); self.knuckles = [knuckle(paw, k) for k in range(5)]; self.laid = np.clip([1-(P.BALL['hind'][0]-a[0])/(b[0]+.3-a[0]) for a, b in zip(self.knuckles, paw.b)], 0, 1); paw = S.Paw('fore'); self.middles = [middle(paw, k) for k in range(5)]
        self.at, self.R, self.long = column()
        n = LOIN
        self.base = self.at[n:n+CHEST][::-1]            # first to last vertebra of the chest
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(STERNUM, axis=0), axis=1))]; self.share = s/s[-1]
        self.depth = self.base[:, 2]-np.interp(self.base[:, 0]-np.array([r[1] for r in RIBS]), *FLOOR.T)

    def frames(self, b, jaw=0.):
        """Matrices (3, 4) for all keys of the bones."""
        out = {('pelvis', n): mat(b.pelvis.R, b.pelvis.old, b.pelvis.new) for _, n in SIDES}; out['pelvis',] = out['pelvis', 'L']
        out['head',] = mat(b.head.R, b.head.old, b.head.new)
        a = np.radians(jaw); c, s = np.cos(a), np.sin(a); J = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]); o = A.grown(M.JOINT+A.HEAD)
        h = out['head',]; out['jaw',] = np.c_[h[:, :3]@J, h[:, :3]@(o-J@o)+h[:, 3]]
        hands = digits.bones(b).reshape(2, digits.COUNT, 3, 4)
        for i, (side, n) in enumerate(SIDES):
            m = np.array([1, side, 1.]); g = b.legs['fore'+n]; F = g.frames; H = [p*m for p in P.FORE]
            out['blade', n], out['arm', n], out['hand', 0, 0, n] = (mat(f.R, f.old, f.new) for f in (F[0], F[1], F[3]))
            # The ulna only bends at the elbow; the radius turns round it with the hand, about the line from its own head to the lower end of the ulna.
            E, W = F[2].new, F[3].new
            # Its pin is that of the lower end of the humerus: taken from the plane of shoulder, elbow and wrist it would flip where the arm is straight.
            d, y = unit(W-E), F[1].R[:, 1]; y = unit(y-d*(y@d)); d0 = unit(H[3]-H[2]); y0 = np.array([0, 1., 0]); y0 = unit(y0-d0*(y0@d0)); R = np.array([d, y, np.cross(d, y)]).T@np.array([d0, y0, np.cross(d0, y0)])
            U = mat(R, H[2], E); out['ulna', n] = U
            head, low = H[2]+np.array([0, .28*side, -.3]), H[3]+np.array([0, .5*side, 0]); ax = unit(put(U, low[None])[0]-put(U, head[None])[0])
            turn = np.clip(P.spin(F[3].R@R.T, ax), -np.radians(130), np.radians(130)); Q = P.about(ax, turn); at = put(U, head[None])[0]
            out['radius', n] = np.c_[Q@U[:, :3], Q@(U[:, 3]-at)+at]
            for k in range(5):
                low, up = hands[i, 2*k], hands[i, 2*k+1]; at = self.middles[k]*m; out['hand', k+1, 0, n] = low      # the skin closes along one line, every finger in its own joint
                out['hand', k+1, 1, n] = np.c_[up[:, :3], put(low, at[None])[0]-up[:, :3]@at]
            g = b.legs['hind'+n]; F = g.frames
            out['thigh', n], out['shin', n], out['foot', 0, 0, n] = (mat(f.R, f.old, f.new) for f in F[1:4])
            bent = Rotation.from_matrix(F[3].R.T@g.toes.R).as_rotvec(); up = bent[1] < 0
            for k in range(5):                              # every toe bends at its own knuckle; as the heel lifts, those whose knuckles lie farther back leave the ground first
                at = self.knuckles[k]*m; R = F[3].R@Rotation.from_rotvec(bent*(self.laid[k] if up else 1)).as_matrix(); out['foot', k+1, 0, n] = out['foot', k+1, 1, n] = np.c_[R, put(out['foot', 0, 0, n], at[None])[0]-R@at]
            # The kneecap slides in the groove of the thigh bone: it turns with the thigh, and the tendon below it keeps its length to the crest of the shin.
            hip, kne, ank = (p*m for p in P.HIND[:3]); D = F[1].R; K = F[2].new
            d, f_ = (D@(x*m) for x in along(P.HIND[0], P.HIND[1])[:2]); s = F[2].R@(along(P.HIND[1], P.HIND[2])[0]*m)
            bend = np.arccos(np.clip(d@s, -1, 1)); a = np.clip(1.55-.45*bend, -.2, 1.5)                      # from the front of the groove down to its end
            place = K+np.interp(a, (0, 1.4), (.56, .957))*(np.sin(a)*f_+np.cos(a)*d); go = unit(np.cos(a)*f_-np.sin(a)*d); side_ = D@np.array([0, 1., 0])
            T0 = along(P.HIND[1], P.HIND[2])*m; T1 = np.array([-go, unit(np.sin(a)*f_+np.cos(a)*d), side_*side]); out['patella', n] = np.c_[T1.T@T0, place]
        return out

    def lay(self, b, jaw=0.):
        """All bones of a pose: name -> points; ribs, breastbone and tail are laid here, the others are carried."""
        m = self.frames(b, jaw); out = {}
        col = [x for x in self.bones if x.key[0] == 'column']
        for x, f in zip(col, column_frames(b, np.array([x.key[1] for x in col]))):
            out[x.name] = put(f, x.v), x.q
        tail = self.tail(b)
        for x in self.bones:
            if x.key[0] == 'tail':
                out[x.name] = put(tail[x.key[1]], x.v), x.q
            elif x.key[0] != 'column':
                out[x.name] = put(m[x.key], x.v), x.q
        return out | self.cage(b)

    def tail(self, b):
        """The bones of the tail in a row, the first behind the sacrum, from there onto the line of the tail."""
        s, line = b.way, b.tail_line; end = put(mat(b.pelvis.R, b.pelvis.old, b.pelvis.new), np.array([[SACRAL[1, 0]-.1, 0, SACRAL[1, 1]]]))[0]
        k = s < A.TAILBONES-1.; line = np.vstack([end, line[k][s[k] > .8]]); way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        want = TAIL/TAIL.sum()*way[-1]; at = np.r_[0, np.cumsum(want)]
        p = np.stack([np.interp(at, way, line[:, j]) for j in range(3)], 1); out = []; up = b.pelvis.R[:, 2]
        for a, c, l, w in zip(p, p[1:], TAIL, want):
            x = unit(a-c); y = unit(np.cross(up, x)); up = np.cross(x, y); out.append(np.c_[np.stack([x*w/l, y, up], 1), (a+c)/2])
        return out

    def cage(self, b, keep=False):
        n = LOIN; V = column_frames(b, self.at)[n:n+CHEST][::-1]; middle = column_frames(b, np.array([[33., 0, 20.]]))[0]; low = column_frames(b, np.array([[29., 0, 16.]]))[0]
        chest = np.c_[middle[:, :3], middle[:, 3]]
        out = {'sternum': None}; t = np.linspace(-.06, 1.1, 24); q = breast(t); q[t > 1] = breast(1.)+np.outer(t[t > 1]-1, (-10., 0, .6)); q[t < 0] = breast(0.)+np.outer(t[t < 0], (-10., 0, -2.5)); piece = .8+.35*np.cos(np.linspace(0, 7*2*np.pi, 24))
        out['sternum'] = ringed(put(chest, q), .22*piece, .3*piece, chest[:, 1])
        for side, name in SIDES:
            m = np.array([1, side, 1.]); before = None
            for k in range(CHEST):
                p = rib(k, np.c_[np.eye(3), np.zeros(3)], None, self.base, self.depth)*m; p = put(V[k], p)
                line = smooth(p, 40)
                if keep and side == 1:
                    self.lines = getattr(self, 'lines', []) + [line]
                w = np.interp(np.linspace(0, 1, 40), (0, .08, .2, .9, 1), (.2, .15, .13, .13, .17)); out[f'rib {k+1}.{name}'] = ringed(line, w, w*1.45, chest[:, 0], share=.0)
                last, go = line[-1], unit(line[-1]-line[-4])
                if k >= 12:
                    c = np.array([last, last+go*.35+chest[:, 0]*.1, last+go*.7+chest[:, 0]*.3])
                else:
                    on = RIBS[k][4]; on = None if on is None else np.interp(self.base[k][0]-RIBS[k][1]+on, STERNUM[::-1, 0], self.share[::-1]); to = put(chest, (breast(on)+[0, .25, .1])[None]*m)[0] if on is not None else before[len(before)*2//5]
                    dist = np.linalg.norm(to-last); c = np.array([last, last+go*.3*dist, .45*last+.55*to-.16*dist*chest[:, 2]*(1 if on is not None else .6)+chest[:, 1]*side*.12*dist, to])
                c = smooth(c, 24); before = c; w = np.interp(np.linspace(0, 1, 24), (0, .5, 1), (.16, .13, .11)); out[f'cartilage {k+1}.{name}'] = ringed(c, w, w*1.2, chest[:, 0])
        return out


def smooth(p, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return np.array(splev(np.linspace(0, 1, n), splprep(p.T, u=s/s[-1], s=0, k=min(3, len(p)-1))[0])).T


def ringed(line, r, w, up, m=10, share=0.):
    """A tube with closed ends round a line: half thickness r, half width w along `up`."""
    r, w = np.broadcast_to(r, len(line)).copy(), np.broadcast_to(w, len(line)).copy()
    d = unit(np.gradient(line, axis=0)); u = unit(up-d*(d@up)[:, None]); o = np.cross(d, u); t = np.linspace(0, 2*np.pi, m, endpoint=False)
    r[[0, -1]] *= .55; w[[0, -1]] *= .55
    v = (line[:, None]+u[:, None]*(np.cos(t)[None, :, None]*w[:, None, None])+o[:, None]*(np.sin(t)[None, :, None]*r[:, None, None])).reshape(-1, 3)
    i = np.arange(len(v)).reshape(len(line), m); q = np.stack([i[:-1], np.roll(i, -1, 1)[:-1], np.roll(i, -1, 1)[1:], i[1:]], -1).reshape(-1, 4)
    a, b = len(v), len(v)+1; j = np.arange(0, m, 2)
    cap = np.vstack([np.stack([np.full(len(j), a), i[0, (j+2) % m], i[0, j+1], i[0, j]], 1), np.stack([np.full(len(j), b), i[-1, j], i[-1, j+1], i[-1, (j+2) % m]], 1)])
    return np.vstack([v, line[:1], line[-1:]]), np.vstack([q, cap])


def joined(laid, only=None):
    """One net of many bones."""
    v, q, n = [], [], 0
    for name, (a, f) in laid.items():
        if only is None or only(name):
            v.append(a); q.append(f+n); n += len(a)
    return np.vstack(v), np.vstack(q)


def main():
    import clay
    import motion
    out, poses = sys.argv[1], sys.argv[2:] or ['stand']
    s = Skeleton(); items = []
    for p in poses:
        k, _, t = p.partition('@'); b, look = (motion.CLIPS[k].at(float(t)) if t else motion.STILLS[k]())[:2]
        items.append((*joined(s.lay(b, look.mouth)), dict(colour=(.86, .82, .72), rough=.45)))
    clay.render(items, out, ['side', 'three', 'front', 'top'], px=16, cols=2)


if __name__ == '__main__':
    main()
