"""Draws the head from the front left, 45 degrees, out of surface.py and panda.py. Usage: oblique.py   writes 5-head-oblique.svg/png beside itself.

Colours are looked up point by point on the surface, so every mark lies where the four views and the sections have it.
Eyes and ears are the drawings of the front view, turned with their own depth."""
import base64
import io
from contextlib import contextmanager
import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator, splev, splprep
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()
import surface as U
import sheet as S
from sheet import BLACK, DARK, GUIDE, INK, PALE, RUST, SOFT, WHITE, Sheet, curve, cut, each, edge

YAW = 45
STEP = .03
R = U.turned(YAW)
L = {k: v-A.HEAD for k, v in A.LINES.items() if np.asarray(v).ndim == 2 and v.shape[1] == 3}


class Turned(Sheet):
    """A sheet in centimetres of the turned picture. While `depth` is set, points are given as in the front view (y, height above ground) and turned on the way."""
    depth = None
    count = 0

    def px(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        if self.depth is not None:
            y, z = p[:, 0], p[:, 1]-A.HEAD[2]
            p = (np.c_[self.depth(y, z), y, z]@R.T)[:, :2]
        return super().px(p)

    @contextmanager
    def front(self, depth):
        self.depth = depth
        yield
        self.depth = None

    @contextmanager
    def inside(self, shape):
        Turned.count += 1
        n = f'c{Turned.count}'
        d = ''.join(self.path(g.exterior.coords, True)+''.join(self.path(r.coords, True) for r in g.interiors) for g in each(shape) if g.geom_type == 'Polygon')
        self.out.append(f'<clipPath id="{n}"><path d="{d}" clip-rule="evenodd"/></clipPath><g clip-path="url(#{n})">')
        yield
        self.out.append('</g>')


def trunk():
    """Neck and shoulders as a mesh, in coordinates of the head."""
    d = A.dense(A.TRUNK, .5)
    d = d[d[:, 0] > 24]
    t = np.linspace(0, 2*np.pi, U.N, endpoint=False)
    V = np.empty((len(d), U.N, 3))
    for i, (x, top, bottom, half, *r) in enumerate(d):
        q = A.ring(half, top, bottom, *r)
        c = q.mean(0)
        a = np.arctan2(q[:, 1]-c[1], q[:, 0]-c[0])
        k = np.argsort(a)
        rad = np.interp((t+np.pi) % (2*np.pi)-np.pi, a[k], np.hypot(*(q-c).T)[k], period=2*np.pi)
        V[i] = A.shrunk(np.c_[np.full(U.N, x), c[0]+rad*np.cos(t), c[1]+rad*np.sin(t)])-A.HEAD
    return U.faces(V)


def region(mask, x0, y0, h, fair=.05):
    """Outline of a set of cells, with the steps smoothed away."""
    rows = []
    for j in np.nonzero(mask.any(1))[0]:
        m = np.r_[0, mask[j].astype(int), 0]
        a, b = np.nonzero(np.diff(m) == 1)[0], np.nonzero(np.diff(m) == -1)[0]
        rows += [box(x0+i*h, y0+j*h, x0+k*h, y0+(j+1)*h) for i, k in zip(a, b)]
    g = unary_union(rows).buffer(fair).buffer(-2*fair).buffer(fair)
    return fairer(g)


def fairer(g):
    out = []
    for h in each(g):
        if h.geom_type != 'Polygon' or h.area < .004:
            continue
        rings = []
        for r in (h.exterior, *h.interiors):
            n = max(int(r.length/.06), 12)
            q = np.array([r.interpolate(i/n, normalized=True).coords[0] for i in range(n)])
            from scipy.ndimage import gaussian_filter1d
            rings.append(gaussian_filter1d(q, 1.3, axis=0, mode='wrap'))
        out.append(Polygon(rings[0], [r for r in rings[1:] if Polygon(r).area > .004]).buffer(0))
    return unary_union(out)


def has(points, a, b, grow=0.):
    g = points if hasattr(points, 'geom_type') else Polygon(points)
    g = g.buffer(grow)
    ok = np.isfinite(a) & np.isfinite(b)
    return ok & shapely.contains_xy(g, np.where(ok, a, 1e3), np.where(ok, b, 1e3))


def ear_depth(side):
    """The ear and the hair below it are nearly one sheet: its place along the head for each point of the front view."""
    q = np.vstack([L['ear_band'], L['ear_tuft'], L['ear_front'][::2]])
    B = lambda y, z: np.c_[np.ones(np.size(y)), y, z, y*y, y*z, z*z]
    w, *_ = np.linalg.lstsq(B(q[:, 1], q[:, 2]), q[:, 0], rcond=None)
    print('ear: distance of its lines from one sheet, mm: mean %.1f max %.1f' % (abs(B(q[:, 1], q[:, 2])@w-q[:, 0]).mean()*10, abs(B(q[:, 1], q[:, 2])@w-q[:, 0]).max()*10))
    return lambda y, z: B(np.clip(y*side, 3, 9), np.clip(z, -3.6, 4))@w


def bulk(side):
    """Silhouette of the thick white rim and of the tuft, which are round, not flat."""
    out = []
    for key, width in (('ear_band', A.BAND), ('ear_tuft', A.TUFT)):
        p = (L[key]*[1, side, 1])@R.T
        r = PchipInterpolator(*width.T)(np.linspace(0, 1, len(p)))*.92
        c = [Point(q[:2]).buffer(k) for q, k in zip(p, r)]
        out += [unary_union(k).convex_hull for k in zip(c, c[1:])]
    return unary_union(out)


def clay(size=.02):
    """The bare surface, evenly lit from the upper left."""
    X, Y, P, _ = U.look(R, box=(-13.5, 10.5, -10.5, 4.5), h=size)
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    lit = np.clip(n@(R.T@np.array([-.45, .62, .64])), 0, 1)
    soft = np.clip(n@(R.T@np.array([.7, .1, .7])), 0, 1)
    v = .30+.62*lit+.12*soft
    a = np.isfinite(v)
    rgb = np.clip(np.nan_to_num(v)[..., None]*np.array([236, 222, 206]), 0, 255)
    im = Image.fromarray(np.dstack([rgb, a*255.]).astype('uint8')[::-1], 'RGBA')
    im = im.resize((im.width//2, im.height//2), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, 'PNG')
    return im.size, base64.b64encode(b.getvalue()).decode()


def head(s, x, y):
    x0, x1, y0, y1 = -14.5, 13., -13.5, 5.5
    X, Y, P, K = U.look(R, box=(x0, x1, y0, y1), h=STEP, more=[trunk()])
    depth = P@R[2]
    a, b, c = P[..., 0], P[..., 1], P[..., 2]
    on = K >= 0
    skull, jaw, body = K == 0, K == 1, K == 2
    face = (skull | jaw) & (a > 7.5)
    reg = lambda m, fair=.05: region(m, x0, y0, STEP, fair)
    side_shape = lambda q: np.asarray(q)[:, [0, 2]]
    w = 1.7
    s.name, s.at, s.sign = 'oblique', (x, y), 1

    # body: rust above, near black below the border of the side and front views
    whole = reg(body, .1)
    s.fill(whole, RUST, .75)
    small = lambda q, i: A.PIVOT[[i, 2]]+(q-A.PIVOT[[i, 2]])/A.SIZE-[A.HEAD[i], A.HEAD[2]]
    B, yoke = small(curve(S.BORDER, 120), 0), small(curve(S.YOKE, 90), 1)
    line = np.interp(a, B[::-1, 0], B[::-1, 1])
    line = np.where(a > B[0, 0], np.interp(b, yoke[:, 0], yoke[:, 1]), line)
    s.fill(reg(body & (c < line), .1), DARK)
    s.line(cut(edge(whole), box(x0+.2, y0+.3, x1-.2, y1)), SOFT, 1.6)
    s.hair(cut(edge(whole), box(x0+.2, -8, x1-.2, y1)), lambda q: (np.sign(q[0])*.5+.3, -.8), .8, .2, .3, SOFT, 1.0, whole)

    # far ear: the crown hides its foot
    for k in (-1, 1):
        if k > 0:
            break
        with s.front(ear_depth(k)):
            S.ear(s, 'front', k, None, True)

    # head
    whole = reg(skull | jaw)
    s.fill(whole, PALE)
    nape = S.curve(S.NAPE[:, [0, 2]], 80)-A.HEAD[[0, 2]]
    front = Polygon(np.r_[nape, [(20, -12.8), (20, 9)]]).buffer(0)
    behind = (skull | jaw) & ~has(front, a, c)
    s.fill(reg(behind & (c >= line)).buffer(-.03), '#fffdf8')
    s.fill(reg(behind & (c >= line)), RUST, .75)               # as pale as the body beside it
    under, chest = reg(behind & (c < line)).buffer(.05), reg(body & (c < line), .1)
    q = np.vstack([np.array(g.exterior.coords) for g in each(chest)])
    q = q[q[:, 0] < q[:, 0].min()+.55*np.ptp(q[:, 0])]
    q = q[q[:, 1].argmax()]                         # where the border of the body reaches the head it goes on under the cheek, without a hump
    under = under.intersection(Polygon([q+[.3, .1], q, q+[-1.5, -.95], q+[-4, -2.3], q+[-14, -6], q+[-14, -16], q+[.3, -16]]))
    s.fill(unary_union([under, chest]).buffer(.35).buffer(-.85).buffer(.5).union(under.buffer(-.15).buffer(.15).intersection(box(-20, -20, 20, -7))).union(chest.buffer(-.1)).intersection(unary_union([whole, chest.buffer(.03)])), DARK)      # one piece: no pale specks under the jaw
    g = reg(behind)
    s.hair(cut(edge(g), whole.buffer(-.15)), lambda _: (.8, -.6), 1.0, .4, .24, SOFT, 1.2)
    g = reg(skull & (b > 4.1+2.4*np.clip((7.6-a)/5, 0, 1)**1.6) & has(curve(side_shape(np.r_[L['ear_black'], L['ear_black'][:1]]), 120), a, c))
    s.fill(g, BLACK, .92)
    s.hair(cut(edge(g), whole.buffer(-.1)), lambda _: (.8, -.6), .8, .35, .2, BLACK, 1.5)

    # marks
    mz = S.ahead('side', 'muzzle', A.head('side'))
    mz = unary_union([Polygon(np.array(h.exterior.coords)-A.HEAD[[0, 2]]) for h in each(mz)])
    lips = Polygon(L['muzzle'][:, 1:]).buffer(0)
    white = face & ((skull & has(lips, b, c) & (a > 11)) | (has(mz, a, c) & (c < -7.4)))
    g = reg(white, .08)
    s.fill(g, WHITE)
    s.line(cut(edge(g), whole.buffer(-.06)), SOFT, w)
    for k in (1, -1):
        here = face & (b*k > 0)
        for n, colour, o in (('tear', '#c98a5c', .75), ('cheek', WHITE, 1), ('brow', WHITE, 1), ('fawn', S.FAWN, 1), ('lid', S.LID, 1)):
            q = Polygon(L[n][:, 1:]).buffer(0)
            m = here & skull & has(q, b*k, c)
            if n == 'cheek':                                # round below, no tail running back under the head
                m &= has(Polygon(side_shape(L[n])).buffer(.2), a, c)
            g = unary_union([h for h in each(reg(m & ~white if n in ('tear', 'cheek') else m)) if h.area > (.05 if n in ('tear', 'cheek') else .015)])
            if n == 'fawn' and g.area < .06:                # only a speck beside the far brow
                continue
            g = unary_union([Polygon(h.exterior) for h in each(g) if h.geom_type == 'Polygon'])
            if g.is_empty:
                continue
            s.fill(g, colour, o)
            for tone, q in S.mixed() if n == 'fawn' else ():
                s.line(LineString((((q-A.HEAD)*[1, k, 1])@R.T)[:, :2]).intersection(g.buffer(.12)), tone, w*1.1)
            s.line(unary_union([h for h in each(cut(edge(g), whole.buffer(-.07))) if h.length > .4]), SOFT, w*.9)
    # where a nearer part hides a farther one
    d = np.where(on & ~body, depth, np.nan)
    jump = np.zeros_like(on)
    e = d[:, :-1]-d[:, 1:]
    jump[:, :-1] |= e > .6
    jump[:, 1:] |= -e > .6
    e = d[:-1]-d[1:]
    jump[:-1] |= e > .6
    jump[1:] |= -e > .6
    hidden = region(jump & face & (Y < -4), x0, y0, STEP, .02)
    s.fill(unary_union([g for g in each(hidden) if g.length > 1.2]), INK)

    grid_y, grid_x = Y[:, 0], X[0]
    near = RegularGridInterpolator((grid_y, grid_x), np.where(np.isfinite(depth), depth, -99), bounds_error=False, fill_value=-99, method='nearest')

    def seen(q, slack=.22):
        """Pieces of a line in space that nothing hides."""
        q = np.asarray(q, float)@R.T
        ok = q[:, 2] > near(q[:, [1, 0]])-slack
        i, out = 0, []
        while i < len(q):
            j = i
            while j < len(q) and ok[j] == ok[i]:
                j += 1
            if ok[i] and j-i > 2:
                out.append(q[i:j, :2])
            i = j
        return out

    for k in (1, -1):
        for r in seen(curve(L['crease']*[1, k, 1], 20), .3):
            s.line(r, SOFT, w)

    # eyes, from the front view with the depth of the surface
    fx, fy, Q, _ = U.look(U.turned(0), box=(-4.5, 4.5, -9, -2.5), h=.06)
    f = RegularGridInterpolator((fy[:, 0], fx[0]), np.nan_to_num(Q[..., 0], nan=12), bounds_error=False, fill_value=None)
    for k in (1, -1):
        m = face & (b*k > 0) & has(L['eye'][:, 1:], b*k, c, .42)
        with s.inside(box(x0, y0, x1, y1) if k > 0 else reg(m, .02).buffer(.03)):
            e = L['eye']*[1, k, 1]                              # the opening lies in a plane, slightly domed
            pl, *_ = np.linalg.lstsq(np.c_[np.ones(len(e)), e[:, 1:]], e[:, 0], rcond=None)
            o = e.mean(0)
            with s.front(lambda u, v: pl[0]+pl[1]*u+pl[2]*v+.12*np.clip(1-((u-o[1])**2+(v-o[2])**2)/.3, 0, 1)):
                S.eye(s, 'front', k)

    # nose, mouth
    pad = [Polygon(np.array(h.exterior.coords)-A.HEAD[[0, 2]]) for h in each(S.ahead('side', 'nose', A.head('side')))]
    m = face & (a > 14.2) & (has(unary_union(pad), a, c) & (abs(b) < .99) | has(L['nose'][:, 1:], b, c))
    g = reg(m, .1).buffer(-.4).buffer(.6).buffer(-.2)
    s.fill(g, '#2a2523')
    s.line(g, INK, w)
    dark = []
    for k in (1, -1):                                       # bare rim of the lower lip
        up, low = (seen(curve(L[n]*[1, k, 1], 40), .8 if k > 0 else .6) for n in ('mouth', 'underlip'))
        if up and low:
            dark.append(Polygon(np.r_[up[0], low[-1][::-1]]).buffer(0).intersection(whole))
    import mouth as M
    d = -M.above(np.nan_to_num(np.stack([a, b, c], -1).reshape(-1, 3), nan=-99)).reshape(a.shape)
    for w_, h_, o in S.PATCH:                   # black fur below its middle
        g = reg(face & (a > 11.9) & (d > 0) & (d < h_*(1-(abs(b)/w_)**2)), .05)
        dark.append(g)
    dark = unary_union(dark).buffer(.04).buffer(-.04).difference(reg(face & (d < 0), .02))
    s.fill(unary_union([g for g in each(dark) if g.area > .03]), S.LIP, S.RIM)
    for k in (1, -1):
        q = np.array(splev(np.linspace(0, 1, 40), splprep(A.NOSTRIL.T, s=0)[0])).T*[1, k, 1, 1]
        flat = q[:, :3]@R[:2].T
        for p in seen(q[:, :3], .35):                       # the hole, and the light on the edge above it
            dots = [Point(o).buffer(q[np.linalg.norm(flat-o, axis=1).argmin(), 3]) for o in p]
            s.fill(unary_union([unary_union(d).convex_hull for d in zip(dots, dots[1:])]), '#0a0807')
        for p in seen(q[12:, :3]+[0, 0, .13], .35):
            s.line(p, '#8b7f79', w)
        for r in seen(curve(L['mouth']*[1, k, 1]), .8 if k > 0 else .6):
            s.line(r, INK, w*1.5)
        for r in seen(curve(L['underlip']*[1, k, 1], 30), .8 if k > 0 else .3):
            s.line(r, SOFT, w*.8)
    z = np.linspace(-7.95, -8.3, 12)                        # the groove below the nose
    q = np.c_[np.interp(z, [-8.3, -7.98], [13.6, 14.3]), 0*z, z]@R.T
    s.line(q[:, :2], INK, w*1.4)

    # outline and hair
    ears = unary_union([bulk(1)])
    rim = cut(edge(whole), None, unary_union([ears.buffer(-.1), reg(body, .1).buffer(.06)]))
    rim = unary_union([g for g in each(rim) if g.length > .5])
    s.line(rim, INK, 2.6)
    s.hair(cut(rim, None, box(-12, -10, -3.2, -4.8)), lambda q: (.9 if q[0] > -2 else -.3 if q[1] < -2 else .7, .5 if q[1] > 1.5 else -.8), .8, .26, .26, INK, 1.2, whole)

    # near ear
    with s.front(ear_depth(1)):
        S.ear(s, 'front', 1, None, True)
    return whole


def page(stem='5-head-oblique'):
    s = Turned(2900, 1500, 64)
    s.text(60, 66, '头部斜前方视图', 36, bold=True)
    s.text(60, 106, f'从动物的左前方平视，转 {YAW} 度。花纹从头部曲面上逐点取色，跟五视图、剖面是同一套数据；高度跟正面、侧面一一对应。', 23, SOFT)
    x, y = 1060, 600
    z = lambda k, f: f(L[k][:, 2])
    levels = [('耳尖', A.band('front', 1).bounds[3]-A.HEAD[2], 22), ('头顶', A.SKULL[:, 1].max(), -2), ('白眉上端', z('brow', np.max), 8), ('眼睛', L['pupil'][0, 2], 8), ('鼻头', z('nose', np.mean), 8), ('嘴缝', L['mouth'][0, 2], 8), ('下巴', A.CHIN, 14)]
    for n, v, d in levels:
        s.raw(170, y-v*64, 1840, y-v*64)
        s.text(60, y-v*64+d, n, 23, SOFT)
    head(s, x, y)
    a, b = y+9.9*64, y+13.4*64
    s.out.append(f'<linearGradient id="fade5" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fdfcf9" stop-opacity="0"/><stop offset=".8" stop-color="#fdfcf9"/></linearGradient><rect x="60" y="{a:.0f}" width="1830" height="{b-a+20:.0f}" fill="url(#fade5)"/>')
    s.out.append(f'<linearGradient id="fade6" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#fdfcf9" stop-opacity="0"/><stop offset=".85" stop-color="#fdfcf9"/></linearGradient><rect x="1330" y="150" width="640" height="1330" fill="url(#fade6)"/>')
    s.text(700, 1455, f'左前方 {YAW} 度', 28, anchor='middle', bold=True)
    (w, h), data = clay()
    k = 1130/w
    s.out.append(f'<image x="1840" y="330" width="{w*k:.0f}" height="{h*k:.0f}" href="data:image/png;base64,{data}"/>')
    s.text(2330, 330+h*k+60, '同一角度的素面体块（不含耳朵）', 26, anchor='middle', bold=True)
    s.text(2330, 330+h*k+98, '只看起伏：眉骨、眼窝、嘴套、脸颊', 23, SOFT, 'middle')
    s.save(stem)


if __name__ == '__main__':
    page()
