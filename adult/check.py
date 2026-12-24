"""Compare the outline of a mesh with the drawings, view by view. `gaps(v, q)` returns signed distances in centimetres: positive where the mesh is too large."""
import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt
import shapely
from shapely.ops import unary_union
from shape import A
import sheet as D

H = .05


def mask(v, q, view, lo, shape):
    i, j, _ = A.VIEWS[view]
    p = v[:, [i, j]]
    m = np.zeros(shape, bool)
    c = p[q]
    for a in np.linspace(.1, .9, 5):
        for b in np.linspace(.1, .9, 5):
            s = c[:, 0]*(1-a)*(1-b)+c[:, 1]*a*(1-b)+c[:, 2]*a*b+c[:, 3]*(1-a)*b
            k = ((s-lo)/H).astype(int)
            m[np.clip(k[:, 0], 0, shape[0]-1), np.clip(k[:, 1], 0, shape[1]-1)] = True
    return binary_closing(m, iterations=2)


def drawn(view, ears=False):
    s = D.shapes(view)
    g = [s['body'], s['head']]
    if ears:
        g += [v for k, v in s.items() if k.startswith('ear')]
    return unary_union(g)


def gaps(v, q, views=('side', 'front', 'top'), ears=False):
    out = {}
    for view in views:
        g = drawn(view, ears)
        x0, y0, x1, y1 = g.bounds
        lo, n = np.array([x0-3, y0-3]), (int((x1-x0+6)/H), int((y1-y0+6)/H))
        m = mask(v, q, view, lo, n)
        d = (distance_transform_edt(m)-distance_transform_edt(~m))*H
        g = max(getattr(g, 'geoms', [g]), key=lambda k: k.area)
        s = np.arange(0, g.exterior.length, .2)
        p = shapely.get_coordinates(shapely.line_interpolate_point(g.exterior, s))
        k = ((p-lo)/H).astype(int)
        e = d[np.clip(k[:, 0], 0, n[0]-1), np.clip(k[:, 1], 0, n[1]-1)]
        out[view] = p, e
    return out


def report(v, q, **k):
    for view, (p, e) in gaps(v, q, **k).items():
        a = np.abs(e)
        i = np.argsort(-a)
        far = []
        for j in i:
            if len(far) == 6 or a[j] < .15:
                break
            if all(np.linalg.norm(p[j]-p[f]) > 3 for f in far):
                far.append(j)
        print(f'{view:6} mean {a.mean()*10:.1f} mm, 95% under {np.quantile(a, .95)*10:.1f}, worst '+'  '.join(f'({p[j][0]:.0f},{p[j][1]:.0f}) {e[j]*10:+.1f}' for j in far))
