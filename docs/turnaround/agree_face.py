"""Checks the expression sheet: closed mouth equals the closed head, the views agree, no tooth runs into another. Usage: agree_face.py"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from shapely.geometry import MultiPoint
import panda as A
import earmove
earmove.place()                                 # the drawings show the ears at rest
import surface as U
import mouth as M

MM = 10*A.SIZE
R = dict(front=np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float), side=np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], float))
H = .025


def shape(solids, view):
    box = (-9, 9, -14.5, 4) if view == 'front' else (2, 18, -14.5, 4)
    _, K, P, _, _ = M.look(solids, R[view], box, H)
    return K, P


ok = True
head = {str(i): (v, v, t) for i, (v, t) in enumerate(U.solids())}
shut = M.build(0)
for view in R:
    a, b = shape(head, view)[0] >= 0, shape(shut, view)[0] >= 0
    off = max(distance_transform_edt(~q)[p].max() for p, q in ((a, b), (b, a)))*H*MM           # how far either outline stands off the other
    ok &= off < 1
    print(f'closed, {view}: outline stands off the head by at most {off:.2f} mm')
for angle in (M.HALF, M.FULL):
    s = M.build(angle)
    low = {}
    for view in R:
        K, P = shape(s, view)
        front = np.isfinite(P[..., 0]) & (P[..., 0] > 8.5) & (abs(P[..., 1]) < 2)
        low[view] = np.nanmin(np.where(front, P[..., 2], np.nan))
    low['section'] = (lambda q: q[q[:, 0] > 8.5, 1].min())(M.middle(angle)['under'])
    d = np.ptp(list(low.values()))*MM
    ok &= d < 2
    print(f'{angle} degrees: lowest point of the chin', {k: round(float(v), 2) for k, v in low.items()}, f'spread {d:.1f} mm')
worst = 0
for z in np.linspace(-8.9, -5.0, 100):               # cuts through both rows, closed
    cut = {}
    for k, (v, _, t) in shut.items():
        if k[:2] in ('up', 'lo') and k not in ('upper', 'lower'):
            e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
            a, b = v[e[:, 0]], v[e[:, 1]]
            m = (a[:, 2]-z)*(b[:, 2]-z) < 0
            if m.sum() > 2:
                u = ((z-a[m, 2])/(b[m, 2]-a[m, 2]))[:, None]
                cut[k] = MultiPoint((a[m]+(b[m]-a[m])*u)[:, :2]).convex_hull
    for i in cut:
        for j in cut:
            if i[:2] == 'up' and j[:2] == 'lo':
                x = cut[i].intersection(cut[j])
                if x.area > 0:
                    d = np.sqrt(x.area)*MM
                    worst = max(worst, d)
ok &= worst < 1
print(f'teeth of both rows, closed: overlap {worst:.1f} mm')
c = 2*np.array([dict((n, q) for n, *q in row)['C'][1]+(0 if row is M.UPPER else .07) for row in (M.UPPER, M.LOWER)])*A.SIZE
print('tips of the corner teeth apart, cm: upper %.2f, lower %.2f' % tuple(c))
mid = lambda a: M.turn(np.array([[M.FRONT, 0, -8.35]]), a)[0]-M.JOINT
long = [float(np.linalg.norm(mid(a))*A.SIZE) for a in (0, M.HALF, M.FULL)]
print('joint to the front of the lower lip, cm:', np.round(long, 2))
import face as F
from shapely.geometry import Polygon
cheek = Polygon(F.L['cheek'][:, 1:])
v = M.skin()[0]
on = np.array([F.has(cheek, abs(v[:, 1]), v[:, 2])])[0] & (v[:, 0] > 8.4)
d = np.linalg.norm(M.follow(v[on], M.FULL, False)-v[on], axis=1).max()*MM
ok &= d < 3
print(f'white of the cheek moves by at most {d:.1f} mm in the yawn')
for shut_ in (.5, 1):                               # both views of the eye show the same heights
    a, b = [np.r_[F.lids(w, shut_)[0], F.lids(w, shut_)[1]] for w in ('front', 'side')]
    d = max(abs(a[:, 1].min()-b[:, 1].min()), abs(a[:, 1].max()-b[:, 1].max()))*MM
    ok &= d < 1
    print(f'eye closed by {shut_}: heights front and side differ by {d:.1f} mm')
import rear
rim = np.vstack([v for v, _ in rear.ears()[:3]])
for _, a in F.EARS:                                 # the ear drawn from the front view, moved, against its solids seen from the side
    q = F.gone(1, a)(rim)
    e = np.vstack([F.L['ear_band'], F.L['ear_tuft']]); e = F.gone(1, a)(np.c_[F.ear_depth(1)(e[:, 1], e[:, 2]), e[:, 1:]])
    gap = max((np.linalg.norm(q[:, [0, 2]]-p, axis=1).min() for p in e[:, [0, 2]]))*MM
    ok &= gap < 2
    print(f'ear at {a}: its lines lie within {gap:.1f} mm of the solid, seen from the side')
print('pass' if ok else 'FAIL')
