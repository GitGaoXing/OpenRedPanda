"""The body under the fur: skin table, its volume, and two sheets. Usage: skin.py   writes 12-coat and 13-body-sections beside itself.

The outline of every other sheet is the outer edge of the fur. Here the skin is that outline moved inwards by a depth of fur that changes along the animal.
Three things hold the depth down to a narrow range: the bones of the size table must lie inside the skin, the ribcage of the mounted skeleton is 9.5 cm wide,
and the volume of the skin has to weigh what an adult weighs (3.7 to 6.2 kg, animaldiversity.org; nine captive adults 3.7 to 6.0, mean 4.65, Makungu 2015).
The flank is no deeper in fur than the back: with 4 cm there the waist was 8.5 cm wide and 13 cm deep, and the animal looked starved from the front.
The lower hind leg follows the soft-tissue edge on the radiographs of the same paper, scaled by the length of the tibia. The thickness of the bare tail was measured on photographs of red pandas that had lost its hair.
The rest of the skin was not measured on any animal."""
import numpy as np
from scipy.interpolate import PchipInterpolator
import shapely
import shapely.affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union
import panda as A
import sheet as S
from sheet import BONE, DARK, GUIDE, INK, RUST, SOFT, Sheet, each

SKIN, SKINLINE = '#f3d9cf', '#a8574a'
# Depth of the fur from the skin to the outer edge, cm. Trunk: place along x, on the back, on the flank, on the belly.
TRUNK = np.array([(-8.2, 0.7, 1.1, 0.3), (-4.5, 2.5, 2.7, 2.3), (-1, 2.4, 2.8, 2.2), (3, 1.9, 2.4, 3.3), (8, 1.5, 2.3, 4.), (15, 1.7, 2.4, 4.2), (21.89, 2.1, 2.4, 4.2), (28.51, 2.4, 2.5, 4.3), (34, 2.8, 2.8, 4.1), (39.8, 3.5, 3.6, 4.7), (44.6, 2.9, 2.8, 3.4), (47.2, 1, 0.4, 0.6)])
# Head, x from HEAD: crown or bridge of the nose, cheek, throat or chin.
HEAD = np.array([(-2.2, .4, .3, .4), (0, 1.4, 2.2, 2.2), (4, 1.6, 2.8, 2.2), (7.6, 1.3, 2.6, 1.6), (10, .8, 1.6, 1.0), (12.3, .4, .7, .6), (13.8, .15, .4, .4), (15.16, .02, .05, .1)])
JAW = np.array([(5.6, 0, .5, .6), (10, 0, .6, .7), (13.62, 0, .3, .3)])
# Legs, height above the ground: in front, behind, on the sides. The hair is short in front of the knee and the shin, long behind them.
FORE = np.array([(0, .35, .35, .4), (2.5, .9, .9, 1.1), (6, 1.3, 1.1, 1.4), (10, 2.3, 1.1, 1.7), (15, 3.1, 2.5, 2.3), (21.5, 2.7, 2.5, 2.3)])
HIND = np.array([(0, .35, .35, .4), (2.5, .8, .7, 1.15), (4.4, .9, .75, 1.4), (6, .85, 1.7, 1.45), (8.5, .4, 3.4, 1.6), (10.5, .35, 3.7, 1.7), (15, 1.8, 3.6, 1.9), (22, 2.2, 2.7, 1.9)])
FOOT = (.55, .55, .35)                      # over the toes, at the sides, wool of the sole
# Tail, way along it. Its bare cord is 1.5 to 1.8 cm thick from a quarter of its length to the middle, measured on photographs of two red pandas that had lost the hair there (see README.md). Towards the rump, where the bellies of its muscles lie,
# it grows thicker as in other carnivores; that part was not measured.
TAIL = np.array([(0, 1.9), (3, 2.95), (6, 3.55), (10, 3.87), (14, 4.), (18, 4.07), (25, 4.19), (31, 4.16), (34.9, 3.61), (37.2, 2.47), (38.4, 0.74)])


GROW, BASE = np.r_[np.full(4, A.SIZE), 1, 1, 1], A.grown(A.HEAD)       # the head tables in the measure of the animal


def depth(table, x):
    return PchipInterpolator(table[:, 0], table[:, 1:], extrapolate=False)(np.clip(x, table[0, 0], table[-1, 0]))


def tube(table, fur, smooth):
    """The rows of a tube of the size table with the fur taken off."""
    d = A.dense(table, smooth=smooth)
    t = depth(fur, d[:, 0])
    q = d.copy()
    q[:, 1] -= t[:, 0]; q[:, 2] += t[:, 2]; q[:, 3] -= t[:, 1]
    return d, q[(q[:, 1]-q[:, 2] > .2) & (q[:, 3] > .1)]


def limb(table, fur):
    d = A.dense(table)
    t = depth(fur, d[:, 0])
    q = d.copy()
    q[:, 1] += (t[:, 1]-t[:, 0])/2; q[:, 2] -= (t[:, 0]+t[:, 1])/2; q[:, 4] -= t[:, 2]
    return d, q


def foot(table):
    d = A.dense(table)
    q = d.copy()
    q[:, 1] -= FOOT[0]; q[:, 3] -= FOOT[1]
    return d, q[(q[:, 1] > .7) & (q[:, 3] > .3) & (q[:, 0] > d[0, 0]+.9) & (q[:, 0] < d[-1, 0]-.35)]


def solids():
    """Name -> the size table and the skin, as rows."""
    out = dict(trunk=tube(A.TRUNK, TRUNK, True), head=tube(A.SKULL*GROW, HEAD*A.SIZE, False), jaw=tube(A.JAW*GROW, JAW*A.SIZE, False))
    d, q = out['trunk']
    out['trunk'] = d, q[q[:, 0] > A.RUMP-3.4]              # behind this the skin of the tail takes over
    for n, leg, fur, f in (('fore', A.FORE, FORE, A.FOREFOOT), ('hind', A.HIND, HIND, A.HINDFOOT)):
        out[n], out[n+'foot'] = limb(leg, fur), foot(f)
    s, p = A.axis()
    r = PchipInterpolator(*A.TAIL.T)(s)
    k = s < A.TAILBONES                               # the last hairs reach further than the bones
    out['tail'] = (p, r), (p[k], np.maximum(r-depth(TAIL, s)[:, 0], .35)[k])
    # The rump narrows into the thin cord of the tail over 7 cm, without a step.
    q = out['trunk'][1]; cord, thin = out['tail'][1]; c = np.interp(-q[:, 0], -cord[:, 0], cord[:, 2]); t = np.interp(-q[:, 0], -cord[:, 0], thin); w = np.clip((4-q[:, 0])/7, 0, 1); w = (w*w*(3-2*w))[:, None]
    q[:, 1:4] += (np.stack([c+t, c-t, t], 1)-q[:, 1:4])*w
    return out


ALL = solids()
row = lambda d, x: np.array([np.interp(x, d[:, 0], d[:, i]) for i in range(d.shape[1])])


def across(name, x, skin):
    """Cut of trunk or head across x: polygon in (y, z), or nothing."""
    d, o = ALL[name][skin], (0, 0) if name == 'trunk' else (BASE[0], BASE[2])
    if not d[0, 0] <= x-o[0] <= d[-1, 0]:
        return Polygon()
    _, t, b, h, *r = row(d, x-o[0])
    return Polygon(A.ring(h, t+o[1], b+o[1], *r)).buffer(0)


def round_cut(name, z, skin):
    """Level cut of a leg: polygon in (x, y)."""
    _, x, a, y, b = row(ALL[name][skin], z)
    t = np.linspace(0, 2*np.pi, 80, endpoint=False)
    return Polygon(np.c_[x+a*np.cos(t), y+b*np.sin(t)])


def volume(skin, h=.25):
    """Litres inside the outer edge (0) or the skin (1), every place counted once. The tail stands alone from 2 cm behind the rump."""
    X, Y, Z = np.arange(-6, 58, h), np.arange(0, 10, h), np.arange(0, 31.5, h)
    full = np.zeros((len(X), len(Y), len(Z)), bool)
    gy, gz = np.meshgrid(Y, Z, indexing='ij')
    for i, x in enumerate(X):
        for n in ('trunk', 'head', 'jaw'):
            g = across(n, x, skin) if not (n == 'trunk' and x < A.RUMP-1.4) else Polygon()
            if not g.is_empty:
                full[i] |= shapely.contains_xy(g, gy, gz)
    gx, gy = np.meshgrid(X, Y, indexing='ij')
    for k, z in enumerate(Z):
        for n in ('fore', 'hind'):
            if z <= ALL[n][skin][-1, 0]:
                _, x, a, y, b = row(ALL[n][skin], z)
                full[:, :, k] |= ((gx-x)/a)**2+((gy-y)/b)**2 < 1
            f = ALL[n+'foot'][skin]
            g = [box(p[0]-h/2, p[2]-p[3], p[0]+h/2, p[2]+p[3]) for p in f[::2] if FOOT[2]*skin < z < p[1]]
            if g:
                full[:, :, k] |= shapely.contains_xy(unary_union(g).buffer(.15), gx, gy)
    p, r = ALL['tail'][skin]
    return (2*full.sum()*h**3+(np.pi*r**2*np.linalg.norm(np.gradient(p, axis=0), axis=1))[p[:, 0] < A.RUMP-1.4].sum())/1000


def inside():
    """How far the joints of the size table lie under the skin, cm; negative means outside."""
    out = {}
    for n, x, y, z in [('spine', *p) for p in A.SPINE[:-1]]+[(limb_+' '+k, *p) for limb_, q in A.JOINTS.items() for k, p in q]:
        best = -9
        g = across('trunk', x, 1)
        p = Point(y, z)
        best = max(best, g.exterior.distance(p)*(1 if g.contains(p) else -1)) if not g.is_empty else best
        for l in ('fore', 'hind'):
            if n.startswith(l) and z <= ALL[l][1][-1, 0]:
                g, p = round_cut(l, z, 1), Point(x, y)
                best = max(best, g.exterior.distance(p)*(1 if g.contains(p) else -1))
        if n.endswith(('toes', 'ball')):
            best = min(z-FOOT[2], row(ALL[n[:4]+'foot'][1], x)[1]-z)
        out[f'{n} {x:.0f}'] = best
    return out


def legs_across(x, skin):
    """What a cut across x meets of the left legs: polygons in (y, z)."""
    out = []
    for n in ('fore', 'hind'):
        d = ALL[n][skin]
        d = d[d[:, 0] > (1.5 if skin else 1.0)]
        k = 1-((x-d[:, 1])/d[:, 2])**2
        d, k = d[k > 0], np.sqrt(k[k > 0])
        if len(d) > 2:
            out.append(Polygon(np.r_[np.c_[d[:, 3]+d[:, 4]*k, d[:, 0]], np.c_[d[:, 3]-d[:, 4]*k, d[:, 0]][::-1]]).buffer(0))
        f = ALL[n+'foot'][skin]
        if f[0, 0] < x < min(f[-1, 0], 41):
            _, top, y, w = row(f, x)
            out.append(Polygon(A.ring(w, top, FOOT[2]*skin, .35, 2.4, 4)+[y, 0]).buffer(0))
    return unary_union(out) if out else Polygon()


def whole(x, skin):
    g, l = across('trunk', x, skin), legs_across(x, skin)
    g = unary_union([g, l, shapely.affinity.scale(l, -1, 1, origin=(0, 0))]).buffer(1.2).buffer(-2.1).buffer(.9)
    return g.intersection(shapely.affinity.scale(g, -1, 1, origin=(0, 0)))        # rounding the corners can leave a knob on one side


def lengthwise(view, skin):
    """Skin or outer edge seen from the side, the front or above."""
    i, j, _ = A.VIEWS[view]
    parts = []
    for n, o in (('trunk', (0, 0, 0)), ('head', BASE), ('jaw', BASE)):
        d = ALL[n][skin]
        x, t, b, h = d.T[:4]
        if view == 'side':
            parts.append(Polygon(np.r_[np.c_[x+o[0], t+o[2]], np.c_[x+o[0], b+o[2]][::-1]]))
        elif view == 'top':
            parts.append(Polygon(np.r_[np.c_[x+o[0], h], np.c_[x+o[0], -h][::-1]]))
        else:
            parts += [Polygon(A.ring(r[3], r[1]+o[2], r[2]+o[2], *r[4:])) for r in d[::4]]
    parts = [unary_union([q.buffer(0) for q in parts]).buffer(2.5).buffer(-2.5)]
    lo = FOOT[2]*skin
    for n in ('fore', 'hind'):
        d, f = ALL[n][skin], ALL[n+'foot'][skin]
        d = d[d[:, 0] > (1. if skin else 0)]
        for m in ((1,) if view == 'side' else (1, -1)):
            if view == 'side':
                parts += [Polygon(np.r_[np.c_[d[:, 1]+d[:, 2], d[:, 0]], np.c_[d[:, 1]-d[:, 2], d[:, 0]][::-1]]), Polygon(np.r_[f[:, :2], [(f[-1, 0], lo), (f[0, 0], lo)]])]
            elif view == 'front':
                parts.append(Polygon(np.r_[np.c_[m*(d[:, 3]+d[:, 4]), d[:, 0]], np.c_[m*(d[:, 3]-d[:, 4]), d[:, 0]][::-1]]))
                for r in f[::4]:
                    parts.append(Polygon(A.ring(r[3], r[1], lo, .35, 2.4, 4)+[m*r[2], 0]))
            else:
                parts.append(Polygon(np.r_[np.c_[f[:, 0], m*(f[:, 2]+f[:, 3])], np.c_[f[:, 0], m*(f[:, 2]-f[:, 3])][::-1]]))
                t = np.linspace(0, 2*np.pi, 40)
                parts += [Polygon(np.c_[r[1]+r[2]*np.cos(t), m*(r[3]+r[4]*np.sin(t))]) for r in d[::6]]
    p, r = ALL['tail'][skin]
    if view != 'front':
        parts.append(unary_union([Point(q[i], q[j]).buffer(k) for q, k in zip(p, r)]))
    g = unary_union([q.buffer(0) for q in parts])
    return g.buffer(.5).buffer(-1).buffer(.5)


ROWS = [  # place, depth of the fur, length of the hair, where it comes from
    ('后背', row(TRUNK, 21.9)[1], '4.7–5.6', '毛长有文献；厚度由脊柱和体重夹出来'),
    ('肩背', row(TRUNK, 34)[1], '约 5', '厚度估；毛长照后背'),
    ('后颈', row(TRUNK, 39.8)[1], '约 5', '估；伸长脖子时贴下去'),
    ('体侧', row(TRUNK, 21.9)[2], '约 5', '胸廓宽 9.5（骨架）加肌肉、脂肪，剩下是毛'),
    ('肚子', row(TRUNK, 21.9)[3], '5–6', '体重反推；毛往下垂，几乎和毛长一样厚'),
    ('胸口、喉咙', row(TRUNK, 39.8)[3], '约 5', '估'),
    ('臀部上面', row(TRUNK, 8)[1], '约 4', '脊柱贴着皮，毛不能更厚'),
    ('大腿、大臂外侧', row(HIND, 15)[3], '3–4', '估；肘尖约 1.1，膝盖前面只有约 0.2'),
    ('小腿、小臂', row(HIND, 6)[3], '约 2', '小腿照 X 光片，后面更厚；小臂照小腿估'),
    ('脚背', FOOT[0], '约 1', '估；脚底短绒厚约 0.4'),
    ('尾巴', row(TAIL, 20)[1], '4–5', '尾骨和薄肌肉；照三张没毛的尾巴量'),
    ('头顶', row(HEAD, 4)[1]*A.SIZE, '约 2.5', '估；头骨上只有薄肉'),
    ('脸颊', row(HEAD, 5)[2]*A.SIZE, '约 4', '颧骨宽 8.1（两个头骨）加薄肉'),
    ('嘴套、鼻梁', row(HEAD, 13)[1]*A.SIZE, '0.5 以下', '照片里毛很短')]


def skeleton(s, view):
    s.line(S.curve(A.flat(A.SPINE, view)), BONE, 2.6)
    s.line(A.flat(ALL['tail'][1][0], view), BONE, 2.6)
    for m in ((1,) if view == 'side' else (1, -1)):
        for limb in A.JOINTS.values():
            q = A.flat([c for _, c in limb], view, m)
            s.line(q, BONE, 2.6)
            for c in q:
                s.dot(c, 4.5)


def coat(stem='12-coat'):
    s = Sheet(3900, 1960, 24)
    s.text(60, 66, '皮肤和毛的厚度', 36, bold=True)
    s.text(60, 106, '黑线是毛的外沿，和其他图是同一条；红褐色线是皮肤，是推算的。毛层厚从皮肤量到毛的外沿，单位厘米。建模时先做皮肤，再长毛。', 23, SOFT)
    for view, x, y, n in (('side', 1980, 1010, '侧面'), ('front', 330, 1010, '正面'), ('top', 1980, 1500, '顶面')):
        s.view(view, x, y)
        p = S.shapes(view)
        outer = unary_union([p['body'], p['head']])
        inner = lengthwise(view, 1)
        inner = unary_union([inner, inner.buffer(2.5).buffer(-2.5).intersection(box(-99, 14, 99, 99)) if view == 'front' else inner.buffer(1.5).buffer(-1.5) if view == 'top' else inner]).buffer(-.25).buffer(.5).buffer(-.25).intersection(outer)
        s.fill(outer, RUST, .75)
        s.fill(inner, SKIN)
        s.line(inner, SKINLINE, 2.6)
        s.line(outer, INK, 2.6)
        skeleton(s, view)
        if view != 'top':
            s.raw(x-(1330 if view == 'side' else 260), y, x+(930 if view == 'side' else 260), y, INK, 2, '')
        s.text(x-(500 if view != 'front' else 0), y+(56 if view != 'top' else 290), n, 27, anchor='middle', bold=True)
    s.view('side', 1980, 1010)
    blue = '#1f6fb0'
    d, q = ALL['trunk']
    for x, i, off in ((8, 1, .8), (21.9, 1, .8), (34, 1, .8), (20.2, 2, -1.7), (26.9, 2, -1.7)):        # depths that the side view shows
        a, b = row(d, x)[i], row(q, x)[i]
        s.line([(x, a), (x, b)], blue, 5)
        u, v = s.px((x, a+off))[0]
        s.text(u, v, f'{abs(a-b):.1f}', 24, blue, 'middle', True)
    way, line = A.axis()
    k = np.argmin(abs(way-22))
    c, ro, ri, t = line[k][[0, 2]], ALL['tail'][0][1][k], ALL['tail'][1][1][k], np.array([-.28, .96])
    s.line([c+t*ri, c+t*ro], blue, 5)
    u, v = s.px(c+t*(ro+.7))[0]
    s.text(u, v, f'{ro-ri:.1f}', 24, blue, 'middle', True)
    x, y = 2990, 220
    s.text(x, y, '各处的毛', 27, bold=True)
    for u, w in ((235, '毛层厚'), (350, '毛长'), (470, '依据')):
        s.text(x+u, y, w, 20, SOFT)
    for i, (n, f, l, why) in enumerate(ROWS):
        yy = y+48+i*46
        s.text(x, yy, n, 22)
        s.text(x+290, yy, f'{float(f):.1f}', 22, anchor='end', bold=True)
        s.text(x+350, yy, l, 20)
        s.text(x+470, yy, why, 19, SOFT)
        s.raw(x, yy+14, 3860, yy+14, '#ddd5ca', 1, '')
    out, ins = volume(0), volume(1)
    yy = y+48+len(ROWS)*46+36
    s.text(x, yy, '怎么定出来的', 27, bold=True)
    for w in (f'外形里面一共约 {out:.0f} 升，成年小熊猫只有 3.7–6.2 公斤（9 只实测平均 4.65），',
              '所以外形的一大半是毛和毛里的空气。',
              f'图上皮肤里面 {ins:.1f} 升，约合 {ins-.3:.1f} 公斤（扣掉肺里的空气约 0.3 升）；',
              '头、尾和肚子有意夸张，约占 0.9 升，折成真实比例约 5.7 公斤，在成年的上半段。',
              '',
              '小腿和踝：照成年小熊猫的 X 光片，按胫骨长 11.0 缩放。',
              '踝宽约 2.6；小腿下段前后厚约 3.4；膝前的皮肤离关节中心约 1.3。',
              '图上膝和小腿的骨线按这些定位：膝关节离外沿 1.5，其中毛约 0.2。',
              '',
              '其他各处的厚度和毛长是估计，误差约 0.5–1 厘米。',
              '毛长比毛层厚大，因为毛是斜着倒伏的。',
              '',
              '毛长：英文维基百科 Red panda；体重：Animal Diversity Web、Makungu 等 2015；',
              'X 光片：Makungu 等 2015（后腿）；胸廓和颧骨：Sketchfab 上的成年骨架。'):
        yy += 38
        s.text(x, yy, w, 21, SOFT)
    s.save(stem)


CUTS = [('a', 42, '脖子'), ('b', 35.8, '肩'), ('c', 28, '胸'), ('d', 20.2, '腰'), ('e', 7.4, '胯'), ('f', 0, '尾根')]
LEVELS = [(17, ('大臂', '大腿')), (10.5, ('肘', '膝')), (6, ('小臂', '小腿')), (4.4, ('腕上', '踝'))]
TAILCUTS = [(8, '前段'), (22, '中段'), (35, '尾段')]
VIOLET = '#6b4a9a'


def grid(s, x0, x1, y0, y1):
    for v in np.arange(np.ceil(x0), x1+.01):
        s.line([(v, y0), (v, y1)], GUIDE, 1.5 if v == 0 else .7, opacity=1 if v % 5 == 0 else .45)
    for v in np.arange(np.ceil(y0), y1+.01):
        s.line([(x0, v), (x1, v)], GUIDE, 1.5 if v == 0 else .7, opacity=1 if v % 5 == 0 else .45)


def draw(s, outer, inner, fur=RUST, border=None):
    """One cut: fur in its colours, skin, both edges."""
    s.fill(outer, fur)
    if border is not None:
        s.fill(outer.intersection(box(-99, -9, 99, border)), DARK, .85)
    s.fill(inner, SKIN)
    s.line(inner, SKINLINE, 2.4)
    s.line(outer, INK, 2.8)


def size(g):
    b = g.bounds
    return f'{b[2]-b[0]:.1f} × {b[3]-b[1]:.1f}'


def sections(stem='13-body-sections'):
    k = 24
    s = Sheet(3560, 2780, k)
    s.text(60, 66, '身体剖面', 36, bold=True)
    s.text(60, 106, '黑线是毛的外沿，红褐色线是皮肤，红点是骨头。方格 1 厘米，粗线 5 厘米。外沿来自尺寸表，和五视图一致；皮肤是推算的，见“皮肤和毛的厚度”。', 23, SOFT)
    s.k = 17
    s.view('side', 1500, 740)
    p = S.shapes('side')
    outer = unary_union([p['body'], p['head']])
    s.fill(outer, RUST, .6)
    s.line(outer, INK, 2.4)
    s.line(lengthwise('side', 1).intersection(outer), SKINLINE, 1.8)
    for n, x, _ in CUTS:
        s.line([(x, -.8 if n in 'be' else 8), (x, 32.3)], S.BUILD, 1.8, '10 5')
        u, v = s.px((x, 33))[0]
        s.text(u, v, n, 24, S.BUILD, 'middle', True)
    for i, (z, _) in enumerate(LEVELS):
        for a, b in ((28, 45), (0, 18)):
            s.line([(a, z), (b, z)], BONE, 1.6, '10 5')
            u, v = s.px((b+.5, z))[0]
            s.text(u, v+8, str(i+1), 22, BONE, 'end', True)
    way, line = A.axis()
    for i, (w, _) in enumerate(TAILCUTS):
        c, t = line[np.argmin(abs(way-w))][[0, 2]], np.array([-.3, .95])
        s.line([c-t*5, c+t*5], VIOLET, 1.8, '10 5')
        u, v = s.px(c+t*5.8)[0]
        s.text(u, v, 'xyz'[i], 24, VIOLET, 'middle', True)
    x, y = 2560, 230
    s.text(x, y, '看图', 27, bold=True)
    for i, q in enumerate(('躯干 a–f：从正前方看。标的是躯干的宽 × 高。', '腿 1–4：水平切，从上往下看，鼻子朝左。标的是左右宽 × 前后长。', '尾巴 x–z：垂直于尾巴切，是圆的。标的是直径。', '每处先写毛的外沿，再写皮肤。', '', '肩和胯的剖面里带着左右两条腿；腿是弯的，竖着切皮肤会断开，粗细看 1–4。', '灰色是黑毛，浅橙色是红棕毛，躯干上的分界和侧面图是同一条线。', '腿和躯干相接处的小折角是拼接留下的，建模时抹平。')):
        s.text(x, y+44+i*36, q, 21, SOFT)
    s.k = k
    s.text(60, 850, '躯干：横切', 30, bold=True)
    border = S.curve(S.BORDER, 120)[::-1]
    for i, (n, x, name) in enumerate(CUTS):
        cx, cy = 320+i*580, 1690
        s.view('front', cx, cy)
        grid(s, -11, 11, 0, 32)
        a, c = whole(x, 0), whole(x, 1)
        if n == 'f':                                    # here the tail already lies in the rump, and the fur is red all round
            j = np.argmin(abs(line[:, 0]-x))
            a = unary_union([a, Point(0, line[j, 2]).buffer(ALL['tail'][0][1][j]*1.06)]).buffer(1).buffer(-1)
        draw(s, a, c, RUST, None if n == 'f' else np.interp(x, border[:, 0], border[:, 1]))
        s.dot((0, np.interp(x, A.SPINE[:, 0], A.SPINE[:, 2]) if x > A.ROOT[0] else np.interp(-x, -line[:, 0], line[:, 2])), 7)
        s.text(cx-264, cy-790, f'{n}　{name}', 25, S.BUILD, bold=True)
        s.text(cx-264, cy+38, f'毛外沿 {size(across("trunk", x, 0) if n != "f" else a)}　皮肤 {size(across("trunk", x, 1))}', 20, SOFT)
    s.text(60, 1830, '腿：水平切（左腿）', 30, bold=True)
    turned = lambda g: f'{g.bounds[3]-g.bounds[1]:.1f} × {g.bounds[2]-g.bounds[0]:.1f}'
    for r, (n, word) in enumerate((('fore', '前腿'), ('hind', '后腿'))):
        for i, (z, names) in enumerate(LEVELS):
            a, b = round_cut(n, z, 0), round_cut(n, z, 1)
            a, b = [shapely.affinity.scale(g, 1, -1, origin=(0, 0)) for g in (a, b)]       # seen from above with the nose to the left, the left side of the animal is at the bottom
            c = np.array(a.centroid.coords[0])
            cx, cy = 260+i*450, 2090+r*430
            s.view('top', cx, cy)
            grid(s, -8, 8, -6, 6)
            draw(s, *[shapely.affinity.translate(g, -c[0], -c[1]) for g in (a, b)], '#998b82')
            over = [x for x in np.arange(-8, 8, .1) if np.interp(x+c[0], border[:, 0], border[:, 1]) < z]
            if over:                                    # above the border of the flank the outer side is red
                g = shapely.affinity.translate(a, -c[0], -c[1])
                ring = g.difference(shapely.affinity.translate(b, -c[0], -c[1]))
                s.fill(ring.intersection(box(min(over), -9, max(over), 0)), RUST)
            chain = np.array([q for _, q in A.JOINTS[n]])
            hit = [p+(q-p)*(z-p[2])/(q[2]-p[2]) for p, q in zip(chain, chain[1:]) if min(p[2], q[2]) <= z <= max(p[2], q[2])]
            for h in hit[-1:]:
                s.dot(h[:2]*[1, -1]-c, 6)
            s.text(cx-192, cy-160, f'{i+1}　{word} · {names[r]}', 22, BONE, bold=True)
            s.text(cx-192, cy+180, f'毛外沿 {turned(a)}　皮肤 {turned(b)}', 18, SOFT)
    s.text(2020, 1830, '尾巴：垂直切', 30, bold=True)
    for i, (w, name) in enumerate(TAILCUTS):
        j = np.argmin(abs(way-w))
        ro, ri = ALL['tail'][0][1][j], ALL['tail'][1][1][j]
        cx, cy = 2170+i*430, 2090
        s.view('front', cx, cy)
        grid(s, -6, 6, -6, 6)
        draw(s, Point(0, 0).buffer(ro), Point(0, 0).buffer(ri), '#998b82' if w > 34 else RUST)
        s.dot((0, 0), 5)
        s.text(cx-144, cy-160, f'{"xyz"[i]}　{name}', 22, VIOLET, bold=True)
        s.text(cx-144, cy+180, f'毛外沿 {2*ro:.1f}　皮肤 {2*ri:.1f}', 18, SOFT)
    s.save(stem)


if __name__ == '__main__':
    print('litres: outer edge %.1f, skin %.2f; the joint nearest the skin lies %.1f cm under it' % (volume(0), volume(1), min(inside().values())))
    coat()
    sections()
