"""Draws the sections of the head from surface.py. Usage: sections.py   writes 4-head-sections.svg/png beside itself."""
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import nearest_points, unary_union
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()
import surface as U
from sheet import BUILD, GUIDE, INK, SOFT, BONE, PALE, Sheet, each

ACROSS = [('A', 14.6, '鼻头'), ('B', 13.2, '嘴套中段'), ('C', 12.35, '眼睛'), ('D', 10.5, '白脸颊中间'), ('E', 8.3, '耳根'), ('F', 5.5, '头最宽处')]
LEVEL = [('1', -3.0, '白眉'), ('2', -4.55, '眼睛'), ('3', -7.2, '鼻头和嘴套')]
LONG = [('M', 0.0, '正中'), ('P', 2.1, '瞳孔')]
COLOURS = dict(browbone='#d08a1d', eye='#c0392b', tear='#8a5a34', cheek='#3f8f4f', muzzle='#3d7fc0', nose='#6b4a9a')


def known():
    """Points that were read off a drawing or a picture. What lies further than 6 mm from all of them is filled in by the surface."""
    a = U.anchors()
    q = [a[k] for k in ('browbone', 'cheek', 'muzzle', 'tear', 'eye', 'middle', 'temple')]
    V, J = U.tube(A.SKULL), U.jaw()
    v = V.reshape(-1, 3)
    for z in np.linspace(-8.4, A.SKULL[:, 1].max()-.2, 90):                    # outline from the front
        k = np.nonzero(abs(v[:, 2]-z) < .1)[0]
        q.append(v[k[v[k, 1].argmax()]][None])
    q += [A.LINES['nose']-A.HEAD, A.LINES['mouth']-A.HEAD, J[::6, ::9].reshape(-1, 3)]
    q = np.vstack(q)
    return cKDTree(np.vstack([q, q*[1, -1, 1]]))


def section(s, axis, at, tree, colour=INK, width=3, fill=PALE, dots=True):
    """Draws one cut in the present view. Firm where measured, dashed where filled in."""
    g = U.cut(axis, at)
    if fill:
        s.fill(g, fill, .55)
    keep = [i for i in range(3) if i != axis]
    for h in each(g):
        line = LineString(h.exterior.coords)
        n = max(int(line.length/.05), 8)
        p = np.array([line.interpolate(k/n, normalized=True).coords[0] for k in range(n+1)])
        q = np.empty((n+1, 3))
        q[:, axis], q[:, keep] = at, p
        ok = tree.query(q)[0] < .6
        for k in range(1, n):                               # no scraps shorter than 3 mm
            if ok[k] != ok[k-1] and (ok[k:k+6] != ok[k]).any():
                ok[k] = ok[k-1]
        i = 0
        while i < n:
            j = i
            while j < n and ok[j] == ok[i]:
                j += 1
            s.line(p[i:j+1], colour, width if ok[i] else width*.75, '' if ok[i] else '9 7')
            i = j
    if dots:
        for k, c in COLOURS.items():
            r = A.LINES[k]-A.HEAD
            r = np.vstack([r, r[:1]])
            d = r[:, axis]-at
            i = np.nonzero(d[:-1]*d[1:] < 0)[0]
            hit = r[i]+(r[i+1]-r[i])*(d[i]/(d[i]-d[i+1]))[:, None]
            for m in ((1,) if axis == 1 else (1, -1)):
                for a in hit*[1, m, 1]:
                    if k == 'muzzle' and (axis == 1 and at < .1 or a[2] < -8.3):     # there the line runs over the bridge or under the chin
                        continue
                    a = a[keep]
                    if k == 'nose':                         # its depth is that of the profile
                        a = np.array(nearest_points(g.boundary, Point(a))[0].coords[0])
                    s.dot(a, 5.5, c)
    return g


def plain(axis, at):
    """The same cut through the egg of the size table, without the relief of the face."""
    real = U.solids
    U.solids = lambda: [U.faces(U.tube(A.SKULL)), U.faces(U.jaw())]
    try:
        return U.cut(axis, at)
    finally:
        U.solids = real


def grid(s, x0, x1, y0, y1):
    for v in np.arange(np.ceil(x0*A.SIZE), x1*A.SIZE+.01):       # centimetres of the animal; the cuts are drawn in the measure of the head
        u = v/A.SIZE
        s.line([(u, y0), (u, y1)], GUIDE, 1.5 if v == 0 else .7, opacity=1 if v % 5 == 0 else .45)
    for v in np.arange(np.ceil(y0*A.SIZE), y1*A.SIZE+.01):
        u = v/A.SIZE
        s.line([(x0, u), (x1, u)], GUIDE, 1.5 if v == 0 else .7, opacity=1 if v % 5 == 0 else .45)


def place(s, x, y, sign=1):
    s.name, s.at, s.sign = 'cut', (x, y), sign


def key(s, y, x_front, x_side, k=30):
    """Small front and side views with the places of the cuts."""
    old, s.k = s.k, k
    for view, at in (('front', x_front), ('side', x_side)):
        s.name, s.at, s.sign = view, (at, y), A.VIEWS[view][2]
        both = (1, -1) if view == 'front' else (1,)
        o = A.HEAD[[A.VIEWS[view][0], 2]]

        def off(g):
            return unary_union([Polygon(np.array(h.exterior.coords)-o) for h in each(g)])
        for m in both:
            s.line(off(A.white(view, m)), SOFT, 1.2)
        g = off(A.head(view))
        s.fill(g, PALE, .6)
        s.line(g, INK, 2.2)
        for m in both:
            for n in ('cheek', 'tear', 'brow', 'eye'):
                s.line(Polygon(A.flat(A.LINES[n], view, m)-o), SOFT, 1.1)
        for n in (('muzzle', 'nose') if view == 'front' else ()):
            s.line(Polygon(A.flat(A.LINES[n], view)-o), SOFT, 1.1)
        lo, hi = (-8.4, 8.4) if view == 'front' else (-2.8, 16.2)
        for n, z, _ in LEVEL:
            s.line([(lo, z), (hi, z)], BONE, 1.8, '10 5')
            a, b = s.px((lo if view == 'front' else hi, z))[0]
            s.text(a-12, b+8, n, 24, BONE, 'end', True)
        for n, v, _ in (LONG if view == 'front' else ACROSS):
            s.line([(v, -10.2), (v, 4.4)], BUILD, 1.8, '10 5')
            a, b = s.px((v, 4.4))[0]
            s.text(a, b-10, n, 24, BUILD, 'middle', True)
    s.k = old


def page(stem='4-head-sections'):
    s = Sheet(3000, 4240, 46)
    tree = known()
    s.text(60, 66, '头部剖面', 36, bold=True)
    s.text(60, 106, '所有剖面都从同一张头部曲面上切下来，量到毛的外沿，不含耳朵。方格 1 厘米，粗线是头部原点。', 23, SOFT)
    key(s, 400, 400, 1290)
    s.text(400, 770, '正面：水平切 1–3，纵切 M、P', 24, anchor='middle', bold=True)
    s.text(1090, 770, '侧面：横切 A–F，水平切 1–3', 24, anchor='middle', bold=True)
    x = 1690
    s.text(x, 210, '看图', 27, bold=True)
    for i, (dash, w, c, n) in enumerate((('', 3, INK, '实线：有依据，6 毫米以内有五官线、外轮廓或照片量到的点'), ('9 7', 2.3, INK, '虚线：推算，没有直接依据，由曲面平滑补上'), ('', 1.6, '#b79f86', '棕色细线：尺寸表直接连成的蛋形，没有五官起伏'))):
        s.raw(x, 258+i*46, x+70, 258+i*46, c, w, dash)
        s.text(x+90, 266+i*46, n, 24)
    for i, (k, n) in enumerate((('browbone', '眉骨'), ('eye', '眼睛开口'), ('tear', '泪痕边线'), ('cheek', '白脸颊边线'), ('muzzle', '白嘴套边线'), ('nose', '鼻头边线'))):
        a, b = x+(i % 3)*300, 420+(i//3)*46
        s.out.append(f'<circle cx="{a+12}" cy="{b-8}" r="7" fill="{COLOURS[k]}"/>')
        s.text(a+34, b, n, 24)
    s.text(x, 520, '圆点：五官线穿过这一刀的位置。', 24)

    s.text(60, 880, '横切：从正前方看', 30, bold=True)
    for i, (n, at, name) in enumerate(ACROSS):
        place(s, 520+(i % 3)*980, 1150+(i//3)*760)
        grid(s, -8, 8, -10, 4)
        s.line(plain(0, at), '#b79f86', 1.6)
        a, b, c, d = section(s, 0, at, tree).bounds
        u, v = s.px((-8, 4))[0]
        s.text(u, v-16, f'{n}　{name}', 26, BUILD, bold=True)
        s.text(u+16*s.k, v-16, f'鼻尖后 {(A.TIP-A.HEAD[0]-at)*A.SIZE:.1f}　宽 {(c-a)*A.SIZE:.1f}　高 {(d-b)*A.SIZE:.1f}', 23, SOFT, 'end')

    s.text(60, 2440, '水平切：从上往下看，鼻子朝左', 30, bold=True)
    for i, (n, at, name) in enumerate(LEVEL):
        place(s, 860+i*980, 2920, -1)
        grid(s, -3, 16, -8, 8)
        s.line(plain(2, at), '#b79f86', 1.6)
        a, b, c, d = section(s, 2, at, tree).bounds
        u, v = s.px((16, 8))[0]
        s.text(u, v-16, f'{n}　{name}', 26, BONE, bold=True)
        s.text(u+19*s.k, v-16, f'离地 {A.grown(A.HEAD+[0, 0, at])[2]:.1f}　宽 {(d-b)*A.SIZE:.1f}', 23, SOFT, 'end')

    s.text(60, 3420, '纵切：从左侧看，鼻子朝左', 30, bold=True)
    for i, (n, at, name) in enumerate(LONG):
        place(s, 860+i*980, 3700, -1)
        grid(s, -3, 16, -10, 4)
        if at:
            s.line(plain(1, at), '#b79f86', 1.6)
        section(s, 1, at+1e-3, tree)
        u, v = s.px((16, 4))[0]
        s.text(u, v-16, f'{n}　{name}', 26, BUILD, bold=True)
        s.text(u+19*s.k, v-16, f'离中线 {at*A.SIZE:.1f}', 23, SOFT, 'end')
    # contour lines of the face: a check only, computed from the surface
    place(s, 2480, 3700)
    grid(s, -8, 8, -10, 4)
    for v in np.arange(5.5, (A.TIP-A.HEAD[0])*A.SIZE, .5):
        s.line(U.cut(0, v/A.SIZE), INK if (v*2) % 2 else SOFT, 1.0 if (v*2) % 2 else 2.0)
    for k in COLOURS:
        for m in ((1, -1) if k not in ('muzzle', 'nose') else (1,)):
            s.line(Polygon((A.LINES[k]-A.HEAD)[:, 1:]*[m, 1]), COLOURS[k], 1.8, '6 5')
    u, v = s.px((-8, 4))[0]
    s.text(u, v-16, '等高线（检查用）', 26, bold=True)
    s.text(u+16*s.k, v-16, '每条相差 0.5 厘米，粗线 1 厘米', 23, SOFT, 'end')
    s.save(stem)


if __name__ == '__main__':
    page()
