"""The head as one closed surface that passes through the lines of the face. Sections, outlines and any turned view are cut from it, so they agree with each other.

The table gives a smooth egg (panda.SKULL and JAW). The lines of the face lie up to 9 mm under it: eye hollows, the step beside the snout, the front of the cheeks.
`skull()` moves the egg onto those lines and leaves the middle line, the outline from the front and the back of the head where they are.
Coordinates are counted from panda.HEAD, in centimetres."""
from functools import lru_cache
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import polygonize, unary_union
import panda as A

N = 144                                  # points round one section


def tube(table, step=.1):
    """Vertices (rows along x, columns round it) and outward normals of a tube of sections."""
    d = A.dense(table, step, smooth=False)
    x = np.unique(np.r_[d[:, 0], np.linspace(d[-1, 0]-.35, d[-1, 0], 12)])
    d = np.column_stack([np.interp(x, d[:, 0], d[:, i]) for i in range(d.shape[1])])
    a = np.linspace(0, 2*np.pi, N, endpoint=False)
    V = np.empty((len(d), N, 3))
    for i, (x, top, bottom, half, share, up, down) in enumerate(d):
        wide = bottom+(top-bottom)*share
        c, s = np.cos(a), np.sin(a)
        e = np.where(s >= 0, up, down)
        V[i, :, 0] = x
        V[i, :, 1] = half*np.sign(c)*abs(c)**(2/e)
        V[i, :, 2] = wide+np.where(s >= 0, top-wide, wide-bottom)*np.sign(s)*abs(s)**(2/e)
    return V


def marks():
    """Points the surface has to pass, left side. The brow bone is a line of its own: the white mark on it, `brow`, is only colour."""
    L = {k: A.LINES[k]-A.HEAD for k in ('browbone', 'cheek', 'muzzle', 'tear', 'eye')}
    L['muzzle'] = L['muzzle'][(L['muzzle'][:, 1] > .8) & (L['muzzle'][:, 2] > -8.0)]
    return L


# The corner of the forehead between brow and ear, from the far contour of Beiguo's head in two three-quarter frames; below z -1.4 it is .15 fuller, as the designer drew it.
TEMPLE = np.array([(7.83, 6.00, -0.67), (8.16, 5.83, -0.91), (8.06, 5.94, -1.15), (10.90, 3.77, -1.43), (8.29, 5.89, -1.63), (10.70, 4.21, -1.66), (8.11, 6.11, -2.10), (10.77, 4.46, -2.26), (8.00, 6.27, -2.58), (8.41, 6.05, -2.83), (10.95, 4.49, -2.91), (10.75, 4.75, -3.21)])
TEMPLE[TEMPLE[:, 2] < -1.4, 1] += .15
# The upper forehead between the ears, nearly flat from side to side. From behind (BV1Vj421R773) the crown rises between the inner ends of the
# ears by only 0.04 of their distance. This one gives 0.07, a round forehead 0.12. Beiguo's far contour (BV13CmXz6Em5, 1.5 s) sets the limit: a flatter one leaves that contour.
FOREHEAD = np.array([
    (6.5, 1, 3.05), (6.5, 2, 2.98), (6.5, 3, 2.81), (6.5, 4, 2.51),
    (7.0, 1, 2.99), (7.0, 2, 2.91), (7.0, 3, 2.75), (7.0, 4, 2.45),
    (7.5, 1, 2.90), (7.5, 2, 2.83), (7.5, 3, 2.68), (7.5, 4, 2.36),
    (8.0, 1, 2.79), (8.0, 2, 2.73), (8.0, 3, 2.60), (8.0, 4, 2.25),
    (8.5, 1, 2.63), (8.5, 2, 2.57), (8.5, 3, 2.41), (8.5, 4, 1.98),
    (9.0, 1, 2.46), (9.0, 2, 2.39), (9.0, 3, 2.20), (9.0, 4, 1.65),
    (9.5, 1, 2.25), (9.5, 2, 2.18), (9.5, 3, 1.90), (9.5, 4, 1.08),
    (10.0, 1, 2.03), (10.0, 2, 1.95), (10.0, 3, 1.54), (10.0, 4, 0.35),
    (10.5, 1, 1.77), (10.5, 2, 1.64), (10.5, 3, 1.04), (10.5, 4, -0.64),
    (11.0, 1, 1.46), (11.0, 2, 1.28), (11.0, 3, 0.38),
    (11.5, 1, 1.06), (11.5, 2, 0.69), (11.5, 3, -0.73),
    (12.0, 1, 0.55), (12.0, 2, -0.14),
])
# The lips beside and below the nose, where the long whiskers grow. Two frames from below show one unbroken line from the edge of the nose:
# straight at about 45 degrees first, then gently rounded. Only the pad itself, up to its wing, stands out from it.
WIDE = np.array([(14.62, .96), (14.5, .985), (14.37, 1.08), (14.25, 1.36), (14.1, 1.62), (13.95, 1.82), (13.8, 1.97), (13.65, 2.08), (13.5, 2.18), (13.2, 2.36), (12.9, 2.53)])
LIP = np.array([(x, y, z) for x, y in WIDE for z in (-6.95, -7.2, -7.45)]+[(x, y-.1, -7.85) for x, y in WIDE[3:]])
# The bridge of the nose between the eyes: broad and round from side to side, without a groove beside it, as in three-quarter frames of Beiguo and two other adults.
# Every height from the inner ends of the brows to the lower rim of the eyes gets an arch of this radius through the middle line, falling faster (BRIDGE_FALL) towards the eye; the rims of the eyes stay where they are.
BRIDGE, BRIDGE_FALL, BRIDGE_Z, BRIDGE_Y = 2.0, .06, np.arange(-5.0, -1.7, .4), (.35, .7, 1.0, 1.25)
CENTRE = np.array([7., 0, -4.2])        # the surface is a radius in every direction from here


@lru_cache(None)
def anchors():
    """What the surface is drawn through: name -> points."""
    V = tube(A.SKULL)
    x = V[:, :, 0]
    V_ = V[::4]
    egg = V_[:, ::6].reshape(-1, 3)
    out = {k: q for k, q in marks().items()}
    out['middle'] = np.vstack([V[::2, N//4], V[::2, 3*N//4]])
    out['back'] = egg[egg[:, 0] < np.where(egg[:, 2] < -4.5, 6.3, 7.7)]
    ring = out['eye'][::4]                                  # the eyeball: a shallow dome inside the rim
    c = ring.mean(0)
    n = np.array([c[0]-6., c[1], 0])/np.hypot(c[0]-6., c[1])
    out['eyeball'] = np.vstack([c+(ring-c)*k+n*.32*(1-k*k) for k in (0, .4, .75)])
    if len(TEMPLE):
        out['back'] = out['back'][(out['back'][:, 0] < 6.0) | (out['back'][:, 2] < -4.5)]
        out['temple'] = TEMPLE
    else:
        out['forehead'] = egg[(egg[:, 0] >= 7.7) & (egg[:, 2] > -.6)]
    out['snout'] = np.vstack([V[(x[:, 0] > 14.1)][:, ::12].reshape(-1, 3)])
    out['snout'] = out['snout'][~((out['snout'][:, 0] < 14.8) & (out['snout'][:, 2] < -6.6) & (abs(out['snout'][:, 1]) > .5))]
    out['lip'] = LIP
    out['crown'] = FOREHEAD
    ridge = V[:, N//4]
    ridge = ridge[(ridge[:, 0] > 9) & (np.diff(ridge[:, 2], append=-99) < 0)]
    front = np.interp(-BRIDGE_Z, -ridge[:, 2], ridge[:, 0])
    out['bridge'] = np.array([(x-y*y/2/BRIDGE-BRIDGE_FALL*y**4, y, z) for x, z in zip(front, BRIDGE_Z) for y in BRIDGE_Y])
    return out


def thin(q, d):
    return q[np.unique((q/d).round(), axis=0, return_index=True)[1]]


@lru_cache(None)
def skull():
    P, s, near = [], [], cKDTree(np.zeros((1, 3))+99)
    for k, q in anchors().items():
        q = np.vstack([thin(q, .22), thin(q, .22)*[1, -1, 1]])
        q = thin(q, .1)
        q = q[near.query(q)[0] > .09]                       # one point only where two lines share a border
        P.append(q)
        s.append(np.full(len(q), LOOSE.get(k, SMOOTH)))
        near = cKDTree(np.vstack(P))
    P, s = np.vstack(P), np.concatenate(s)
    d = P-CENTRE
    r = np.linalg.norm(d, axis=1)
    fit = RBFInterpolator(d/r[:, None]*8, r, kernel='thin_plate_spline', smoothing=s)
    t = np.linspace(np.pi, 0, 170)[:, None]                 # from the nape to the nose
    t = t+.25*np.sin(2*t)*0
    a = np.linspace(0, 2*np.pi, N, endpoint=False)[None]
    tilt = np.radians(-19)                                  # the grid is finest at the nose
    u = np.stack([np.cos(t)*np.ones_like(a), np.sin(t)*np.cos(a), np.sin(t)*np.sin(a)], 2)
    c, s = np.cos(tilt), np.sin(tilt)
    u = np.stack([c*u[..., 0]-s*u[..., 2], u[..., 1], s*u[..., 0]+c*u[..., 2]], 2)
    f = lambda q: fit(q.reshape(-1, 3)*8).reshape(q.shape[:2])
    R = (f(u)+f(u*[1, -1, 1]))/2
    return CENTRE+u*R[..., None], R


SMOOTH = .04
LOOSE = dict(temple=1.5, back=.15, eye=1.2, eyeball=1.2, browbone=.7, tear=.5, lip=.1, crown=.7, bridge=.1)            # these give way so that the surface stays fair


def jaw():
    return tube(A.JAW)


def faces(V):
    m = len(V)
    i = np.arange((m-1)*N).reshape(m-1, N)
    j = np.roll(i, -1, 1)
    t = np.vstack([np.c_[i.ravel(), j.ravel(), i.ravel()+N], np.c_[j.ravel(), j.ravel()+N, i.ravel()+N]])
    v = V.reshape(-1, 3)
    ends = np.vstack([V[0].mean(0), V[-1].mean(0)])
    a, b = np.arange(N), np.roll(np.arange(N), -1)
    cap = np.vstack([np.c_[b, a, np.full(N, len(v))], np.c_[a+(m-1)*N, b+(m-1)*N, np.full(N, len(v)+1)]])
    return np.vstack([v, ends]), np.vstack([t, cap])


@lru_cache(None)
def solids():
    return [faces(skull()[0]), faces(jaw())]


def cut(axis, at):
    """Section with the plane where coordinate `axis` equals `at`: a polygon in the other two coordinates."""
    out = []
    keep = [i for i in range(3) if i != axis]
    for v, t in solids():
        s = v[:, axis]-at+1e-7
        f = t[(np.sign(s[t]).min(1) < 0) & (np.sign(s[t]).max(1) > 0)]
        seg = []
        for a in f:
            p = []
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if s[a[i]]*s[a[j]] < 0:
                    u = s[a[i]]/(s[a[i]]-s[a[j]])
                    p.append(tuple((v[a[i]]+(v[a[j]]-v[a[i]])*u)[keep].round(6)))
            if len(p) == 2 and p[0] != p[1]:
                seg.append(LineString(p))
        if seg:
            out += [Polygon(g.exterior) for g in polygonize(unary_union(seg))]
    return unary_union(out) if out else Polygon()


def turned(yaw, pitch=0, roll=0):
    """Rows: to the right on the picture, up on the picture, towards the viewer. Yaw 0 looks at the face, 90 at the animal's left side with the nose to the left."""
    y, p, r = np.radians([yaw, pitch, roll])
    d = np.array([np.cos(y)*np.cos(p), np.sin(y)*np.cos(p), np.sin(p)])
    u = np.array([-np.sin(y), np.cos(y), 0])
    w = np.cross(d, u)
    return np.array([np.cos(r)*u+np.sin(r)*w, np.cos(r)*w-np.sin(r)*u, d])


def look(R, box=(-9, 9, -11, 6), h=.04, more=()):
    """Depth picture: for each cell the nearest point of the head and which solid it is on (-1 none)."""
    x0, x1, y0, y1 = box
    W, H = int((x1-x0)/h), int((y1-y0)/h)
    D, S = np.full((H, W), -1e9), np.full((H, W), -1)
    for k, (v, t) in enumerate(list(solids())+list(more)):
        q = v@R.T
        g = np.c_[(q[:, 0]-x0)/h-.5, (q[:, 1]-y0)/h-.5, q[:, 2]]
        a, b, c = g[t[:, 0]], g[t[:, 1]], g[t[:, 2]]
        area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1])-(b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
        for a_, b_, c_, s in zip(a, b, c, area):
            if abs(s) < 1e-9:
                continue
            i0, i1 = int(np.ceil(max(min(a_[0], b_[0], c_[0]), 0))), int(np.floor(min(max(a_[0], b_[0], c_[0]), W-1)))
            j0, j1 = int(np.ceil(max(min(a_[1], b_[1], c_[1]), 0))), int(np.floor(min(max(a_[1], b_[1], c_[1]), H-1)))
            if i1 < i0 or j1 < j0:
                continue
            X, Y = np.meshgrid(np.arange(i0, i1+1), np.arange(j0, j1+1))
            u = ((b_[0]-X)*(c_[1]-Y)-(b_[1]-Y)*(c_[0]-X))/s
            w = ((c_[0]-X)*(a_[1]-Y)-(c_[1]-Y)*(a_[0]-X))/s
            z = u*a_[2]+w*b_[2]+(1-u-w)*c_[2]
            m = (u >= -1e-6) & (w >= -1e-6) & (u+w <= 1+1e-6) & (z > D[j0:j1+1, i0:i1+1])
            D[j0:j1+1, i0:i1+1][m] = z[m]
            S[j0:j1+1, i0:i1+1][m] = k
    X, Y = np.meshgrid(x0+(np.arange(W)+.5)*h, y0+(np.arange(H)+.5)*h)
    P = np.dstack([X, Y, D])@R
    P[S < 0] = np.nan
    return X, Y, P, S


if __name__ == '__main__':
    V, _ = skull()
    v, t = faces(V)
    c = v[t].mean(1)
    tree = cKDTree(np.vstack([v, c, (v[t[:, 0]]+v[t[:, 1]])/2]))
    for k, q in anchors().items():
        b = tree.query(q)[0]*10
        print(f'{k:9s} distance to the surface, mm: mean {b.mean():.1f} max {b.max():.1f}')
