"""Draws the head from behind, from behind and above, and from the left rear, out of surface.py and panda.py. Usage: rear.py   writes 6-head-rear.svg/png beside itself.

Head, ears and hair tufts are solids here, so what hides what comes from their depth. The neck is left out: it would hide the ears."""
import base64
import io
import numpy as np
import shapely
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()
import surface as U
from sheet import BLACK, BORDER, DARK, INK, NAPE, PALE, RUST, SOFT, WHITE, Sheet, curve, cut, each, edge, wisps
from oblique import has, region

L = {k: v-A.HEAD for k, v in A.LINES.items() if np.asarray(v).ndim == 2 and v.shape[1] == 3}
STEP = .03
# yaw, pitch, name, middle of the picture
VIEWS = [(180, 0, '正后方', (0, -2.4)), (180, 35, '后上方 35 度', (0, .4)), (135, 15, '左后方，高 15 度', (-3.6, -1.2))]
HALF = (10.6, 8.6)


def grid(V):
    m, n = V.shape[:2]
    i = (np.arange(m-1)[:, None]*n+np.arange(n-1)).ravel()
    return V.reshape(-1, 3), np.vstack([np.c_[i, i+1, i+n], np.c_[i+1, i+n+1, i+n]])


def sweep(p, r, flat):
    """A round strip along a line, thinner across the ear than along it."""
    d = np.gradient(p, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    u = np.cross(d, [1., 0, 0])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    w = np.cross(d, u)
    rings = np.stack([p+r[:, None]*(np.cos(k)*u+flat*np.sin(k)*w) for k in np.linspace(0, 2*np.pi, 21)], 1)
    cap = np.stack([p[0]+np.sqrt(1-s*s)*(rings[0]-p[0])-d[0]*r[0]*s for s in (1, .85, .5)])
    return grid(np.concatenate([cap, rings]))


def lock():
    """The white tuft under the ear: a flat brush with the outline it has from the front, as deep as the traced middle line says."""
    g = max(each(wisps('front', 1)), key=lambda q: q.area)
    z = np.linspace(g.bounds[3]-.01, g.bounds[1]+.01, 70)
    rows = [g.intersection(LineString([(-99, k), (99, k)])).bounds for k in z]
    a, b = gaussian_filter(np.array([(r[0], r[2]) for r in rows]).T, (0, 2.2))             # the single strands of the front view are hair, not form
    x, z = np.interp(-(z-A.HEAD[2]), -L['ear_tuft'][:, 2], L['ear_tuft'][:, 0]), z-A.HEAD[2]
    s = np.linspace(-1, 1, 15)
    thick = np.minimum((b-a)/2, .32)[:, None]*np.sqrt(1-s*s)
    side = lambda k: np.stack([x[:, None]+k*thick, (a+b)[:, None]/2+(b-a)[:, None]/2*s, np.repeat(z[:, None], len(s), 1)], -1)
    return grid(np.concatenate([side(1), side(-1)[:, ::-1]], 1))


def ears():
    """Rim, tuft and black back of both ears: left first."""
    p, root = L['ear_band'], L['ear_root']
    t = np.linspace(0, 1, 14)[:, None, None]
    rim = sweep(p, PchipInterpolator(*A.BAND.T)(np.linspace(0, 1, len(p)))*.95, .7)
    k, m = np.linalg.norm(p-L['ear_tip'][0], axis=1).argmin(), len(p)//6         # the upper outer corner
    u = np.linspace(0, 1, 24)[:, None]
    a, c = p[max(k-m, 0)], p[min(k+m, len(p)-1)]
    corner = sweep(a*(1-u)*(1-2*u)+(L['ear_tip'][0]-[0, 0, .17])*4*u*(1-u)+c*u*(2*u-1), .5+.14*np.sin(np.pi*u[:, 0]), .7)
    rim = np.vstack([rim[0], corner[0]]), np.vstack([rim[1], corner[1]+len(rim[0])])
    tuft = lock()
    back = grid(p+(root-p)*t+1.5*t*(1-t)*[0, 0, 1])
    return [(v*[1, k, 1], f) for k in (1, -1) for v, f in (rim, tuft, back)]


def black(P):
    """Where the fur of the head behind the ear is black."""
    a, b, c = P[..., 0], abs(P[..., 1]), P[..., 2]
    ok = np.isfinite(a)
    g = Polygon(curve(np.r_[L['ear_black'], L['ear_black'][:1]][:, [0, 2]], 120)).buffer(0)
    return ok & (b > 4.1+2.4*np.clip((7.6-np.nan_to_num(a))/5, 0, 1)**1.6) & shapely.contains_xy(g, np.where(ok, a, 99), np.where(ok, c, 99))


def behind(P):
    """The back of the head behind the line on the nape, and what of it lies under the black border of the flank."""
    a, c = P[..., 0], P[..., 2]
    small = lambda q: A.PIVOT[[0, 2]]+(q-A.PIVOT[[0, 2]])/A.SIZE-A.HEAD[[0, 2]]
    B, nape = small(curve(BORDER, 120)), curve(NAPE[:, [0, 2]], 80)-A.HEAD[[0, 2]]
    m = np.isfinite(a) & ~has(Polygon(np.r_[nape, [(20, -12.8), (20, 9)]]).buffer(0), a, c)
    return m, m & (np.nan_to_num(c) < np.interp(np.nan_to_num(a), B[::-1, 0], B[::-1, 1]))


def clay(P, K, R):
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n *= np.sign(n@R[2])[..., None]
    for solid in np.unique(K[K >= 0]):              # evens out the grid of the mesh, most of all where it runs together at the nape
        m = ((K == solid) & np.isfinite(n[..., 0])).astype(float)
        r = 14 if solid < 2 else 3
        f = np.dstack([gaussian_filter(np.nan_to_num(n[..., i])*m, r) for i in range(3)])/np.maximum(gaussian_filter(m, r), 1e-6)[..., None]
        n[m > 0] = f[m > 0]
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    v = .30+.62*np.clip(n@(R.T@np.array([-.45, .62, .64])), 0, 1)+.12*np.clip(n@(R.T@np.array([.7, .1, .7])), 0, 1)
    on = (K >= 0) & np.isfinite(v)
    rgb = np.clip(np.nan_to_num(v)[..., None]*np.array([236, 222, 206]), 0, 255)
    im = Image.fromarray(np.dstack([rgb, on*255.]).astype('uint8')[::-1], 'RGBA')
    b = io.BytesIO()
    im.resize((im.width*2//3, im.height*2//3), Image.LANCZOS).save(b, 'PNG')
    return base64.b64encode(b.getvalue()).decode()


def picture(s, yaw, pitch, mid, x, y):
    BOX = (mid[0]-HALF[0], mid[0]+HALF[0], mid[1]-HALF[1]-3*(mid[1] == 0), mid[1]+HALF[1])
    R = U.turned(yaw, pitch)
    X, Y, P, K = U.look(R, box=BOX, h=STEP, more=ears())
    D = np.where(K >= 0, P@R[2], -99)
    reg = lambda m, fair=.05: region(m, BOX[0], BOX[2], STEP, fair)
    lie = lambda v: lambda _: tuple(R[:2]@np.array(v, float))
    skull = (K == 0) | (K == 1)
    s.name, s.at, s.sign = 'rear', (x-mid[0]*s.k, y+mid[1]*s.k), 1
    whole, white = reg(K >= 0), reg(np.isin(K, (2, 3, 5, 6)), .03)
    dark = reg(np.isin(K, (4, 7)) | (skull & black(P)), .06)
    s.fill(reg(skull, .04).buffer(.05), PALE)
    back, low = behind(P)
    s.fill(reg(skull & back, .04).buffer(.05), RUST)
    s.fill(reg(skull & low, .04).buffer(.05), DARK)
    for g in (back, low):
        s.hair(cut(edge(reg(skull & g, .04)), whole.buffer(-.15), dark.buffer(.05)), lie([-1, 0, -.5]) if yaw != 180 else lambda q: (.35*np.sign(q[0]), -.9), .8, .35, .2, SOFT, 1.2, reg(skull & ~g, .04))      # what is nearer the face lies on top
    s.fill(dark, BLACK)
    for k in (1, -1):                               # the brown fur of the crown lies over the inner edge of the black
        side = box(-20, -20, 0, 20) if (R[0]@[0, k, 0]) < 0 else box(0, -20, 20, 20)
        rim = cut(edge(dark), whole.buffer(-.1).intersection(side) if yaw == 180 else whole.buffer(-.1), white.buffer(.06))
        if yaw != 180 and k < 0:
            continue
        s.hair(rim, lie([-1, .35*k, -.45]), .75, .3, .17, '#b98a63', 1.2, whole.difference(dark))
        s.hair(rim, lie([-1, .35*k, -.45]), .6, .3, .3, BLACK, 1.2)
    s.fill(white, WHITE)
    s.line(edge(white), INK, 1.5)
    s.hair(edge(white), lie([-.5, 0, .9]), .24, .5, .07, INK, 1.0)

    def seen(q, slack=.25):
        q = np.asarray(q, float)@R.T
        i, j = ((q[:, 1]-BOX[2])/STEP).astype(int), ((q[:, 0]-BOX[0])/STEP).astype(int)
        ok, i, out = q[:, 2] > D[i, j]-slack, 0, []
        while i < len(q):
            j = i
            while j < len(q) and ok[j] == ok[i]:
                j += 1
            if ok[i] and j-i > 3:
                out.append(q[i:j, :2])
            i = j
        return out
    for k in (1, -1):
        for q in seen(L['ear_root']*[1, k, 1]):
            s.line(LineString(q).difference(white.buffer(.05)), '#d9cfc5', 1.6, '9 7')
        for t in s.rng.uniform(.06, .94, 150):      # short hairs on the slope, from the rim to the root
            n, u = int(t*59), s.rng.uniform(.12, .8)
            a, b = L['ear_band'][n]*[1, k, 1], L['ear_root'][n]*[1, k, 1]
            q = np.array([a+(b-a)*v+[0, 0, 1.5*v*(1-v)] for v in np.linspace(u, u+.17, 6)])
            for h in seen(q, .15):
                if dark.buffer(-.05).difference(white.buffer(.05)).contains(LineString(h)):
                    s.line(h, '#6f6560' if t*100 % 3 > 1 else '#a59b94', 1.1)
    out = unary_union([g for g in each(cut(edge(whole), None, white.buffer(.03))) if g.length > 1.2])
    s.line(out, INK, 2.4)
    s.hair(cut(out, box(-20, -7.5, 20, 20)), lie([-1, 0, -.5]) if yaw != 180 else lambda q: (np.sign(q[0])*.9, .35 if q[1] > 1 else -.9), .8, .26, .26, INK, 1.2, whole)
    return clay(P, K, R)


def page(stem='6-head-rear'):
    k, xs = 58, (760, 1990, 3220)
    s = Sheet(3900, 2360, k)
    s.text(60, 66, '头部背面', 36, bold=True)
    s.text(60, 106, '没有画脖子和身体，不然会挡住后脑。上排带花纹，下排是同一角度的素面体块。耳背从白边往后斜着落到头上，跟耳后黑毛是一片黑；浅虚线是毛斜着落到头上的位置；皮肤上的耳根更靠前，紧跟在白边后面。', 23, SOFT)
    y = 700
    for v, n in ((A.band('front', 1).bounds[3]-A.HEAD[2], '耳尖'), (A.SKULL[:, 1].max(), '头顶')):
        at = y+(VIEWS[0][3][1]-v)*k
        s.raw(130, at, 1330, at); s.text(60, at+(-2 if n == '头顶' else 20), n, 23, SOFT)
    for x, (yaw, pitch, name, mid) in zip(xs, VIEWS):
        data = picture(s, yaw, pitch, mid, x, y)
        s.text(x, 1290, name, 28, anchor='middle', bold=True)
        s.out.append(f'<image x="{x-HALF[0]*k:.0f}" y="{1800-HALF[1]*k:.0f}" width="{2*HALF[0]*k:.0f}" height="{2*HALF[1]*k:.0f}" href="data:image/png;base64,{data}"/>')
    s.save(stem)


if __name__ == '__main__':
    page()
