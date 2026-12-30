"""The coat of the game version as two pictures, baked from the hairs of the films: every one of them is laid down on the picture of unwrap.py, and at every pixel the outermost hairs are seen.

    pictures()      colour with the height of the hair over the skin (alpha), and how the light falls on the hairs: how much comes down to them (red), how they slant against the fur around (blue)

They are kept in out/ until something changes that they are made from. Growing and laying down some 2.6 million hairs takes about three minutes and 12 GB. match.npz brings the colours, as web/pelt.js
lights them, to those of the high quality stills; match.py measures it. It need not be made anew for a new colour of the coat, only for a new way of lighting.
"""
import hashlib
import inspect
import multiprocessing
import multiprocessing.pool
import time
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
import animal
import cards
import film
import mesh
import paint
import unwrap

N, W = unwrap.WIDE, 2*unwrap.WIDE                       # the hairs are laid down twice as fine
MATCH = mesh.HERE/'match.npz'
LUM = np.array([.21, .72, .07], 'f')
HAIRS = dict(guard=(1., 8), lone=(1., 8), middle=(1., 6), under=(.5, 5))      # share of the hairs that is laid down, points along each
GROWN = 24.                                             # pixels per centimetre the hair is grown for
REACH = 1.6                                             # white in alpha stands for so many depths of the coat
DARK, WITHIN = .35, 1.6                                 # what lies below other hairs is darker, and gets less light
RUN = 5                                                 # pixels: colour runs on so far along the hair
STRIP = 7                                               # pixels beside a cut of the map in which hairs are missing
BLACK = np.array([.024, .019, .018], 'f')               # the end of the tail
small = lambda a: a.reshape(len(a)//2, 2, a.shape[1]//2, 2).mean((1, 3))
light = lambda c: np.maximum(c@LUM, 1e-6)
paleness = lambda c: 1-c.min(-1)/np.maximum(c.max(-1), 1e-4)            # 0 for white, black and grey


def ramp(a, lo, wide):
    return np.clip((a-lo)/wide, 0, 1)


def lay(hairs, v, q, n):
    """For every pixel the hair that reaches highest there: pixel, colour, height over the skin, way on the picture."""
    place, near, r = paint.Place(v, q), cKDTree(v), np.random.default_rng(3)
    parts = []
    for name, (share, many) in HAIRS.items():
        p, _, c = hairs[name][:3]; i = np.flatnonzero(r.random(len(p)) < share); j = np.linspace(0, p.shape[1]-1, many).round().astype(int)
        p, c = p[i][:, j], c[i][:, j]; flat = p.reshape(-1, 3)
        uv, on = (np.concatenate(a) for a in zip(*(place(a) for a in np.array_split(flat, max(1, len(flat)//400000)))))
        high = ((flat-on)*n[near.query(on, workers=8)[1]]).sum(1).reshape(len(p), many).astype('f')
        uv = (np.c_[1-uv[:, 1], uv[:, 0]]*W).reshape(len(p), many, 2).astype('f')
        a, b = np.s_[:, :-1], np.s_[:, 1:]
        ok = np.linalg.norm(uv[b]-uv[a], axis=2) < np.linalg.norm(p[b]-p[a], axis=2)*190+4                # not across a cut of the map
        parts.append([x[ok].astype('f') for x in (uv[a], uv[b], high[a], high[b], c[a], c[b])])
    A, B, low, high, ca, cb = (np.concatenate(x) for x in zip(*parts)); del parts
    many = np.maximum(np.ceil(np.abs(B-A).max(1)).astype(int), 1); start = np.r_[0, np.cumsum(many, dtype='i8')]
    top = np.zeros(W*W, 'u8')                           # height in the upper bits, number of the place on a hair in the lower 40
    cuts = np.r_[np.unique(np.searchsorted(start, np.arange(0, start[-1], 4000000))), len(many)]
    for x, y in zip(cuts[:-1], cuts[1:]):
        m = many[x:y]; g = np.repeat(np.arange(x, y), m); f = ((np.arange(m.sum())-np.repeat(start[x:y]-start[x], m)+.5)/np.repeat(m, m)).astype('f')
        u = (A[g]+(B[g]-A[g])*f[:, None]).astype(int).clip(0, W-1); h = low[g]+(high[g]-low[g])*f
        np.maximum.at(top, u[:, 0]*W+u[:, 1], (np.clip((h+.5)*20000, 0, 2**18-1).astype('u8') << np.uint64(40)) | np.arange(start[x], start[x]+len(g)).astype('u8'))
    i = np.flatnonzero(top); k = (top[i] & np.uint64(2**40-1)).astype('i8'); g = np.searchsorted(start, k, 'right')-1; f = ((k-start[g]+.5)/many[g]).astype('f')
    return i, ca[g]*(1-f[:, None])+cb[g]*f[:, None], low[g]*(1-f)+high[g]*f, B[g]-A[g]


def below(i, high):
    """How deep a hair lies below those around it, centimetres."""
    h, on = np.zeros((2, W*W), 'f'); h[i] = high; on[i] = 1; h, on = h.reshape(W, W), on.reshape(W, W); y, x = np.divmod(i, W)
    return sum(.5*np.clip((gaussian_filter(h, g)/np.maximum(gaussian_filter(on, g), 1e-3))[y, x]-high, 0, 1) for g in (3, 9))


def _row(part):
    y0, y1 = part; a, near, good = _run; yy, xx = np.mgrid[y0:y1, :N].astype('f'); s, w = np.zeros_like(a[y0:y1]), np.zeros((y1-y0, N, 1), 'f')
    for k in range(-RUN, RUN+1):
        i, j = ((z+k*d[y0:y1]+.5).astype('i4').clip(0, N-1) for z, d in ((yy, -near[..., 1]), (xx, near[..., 0]))); g = good[i, j][..., None]*np.float32(1-abs(k)/(RUN+1)); s += a[i, j]*g; w += g
    return np.where(w > .01, s/np.maximum(w, 1e-4), a[y0:y1]).astype('f')


def run(a, near, good):
    """Only the highest bit of each hair was kept: colour runs on along the hair, or the tips show as dots."""
    global _run
    _run = a.astype('f'), near, good.astype('f'); cut = np.linspace(0, N, 17).astype(int)
    fork = 'fork' in multiprocessing.get_all_start_methods()                # Windows has none: threads share the pictures there
    with multiprocessing.get_context('fork').Pool(4) if fork else multiprocessing.pool.ThreadPool(4) as pool:
        return np.concatenate(pool.map(_row, list(zip(cut[:-1], cut[1:]))))


def matched(c, tail):
    """Brings the colours to those of the stills. White fur is only made brighter or darker; a white hair where the still shows brown is not reddened, which would be pink, but takes the colour of the brown ones around it."""
    G = np.load(MATCH)['much'].astype('f'); G = np.dstack([np.asarray(Image.fromarray(G[..., k]).resize((N, N), Image.BICUBIC)) for k in range(3)])
    y = c@LUM; g = G@LUM; plain = ramp(y, .18, .2)*np.clip((.55-paleness(c))/.2, 0, 1)*(1-tail)
    brown = (1-plain)*ramp(c[..., 0]/np.maximum(c[..., 2], 1e-4), 2., 1.)*ramp(y, .02, .03)+1e-6
    near = np.dstack([gaussian_filter(c[..., k]*brown, 9.)/gaussian_filter(brown, 9.) for k in range(3)])*np.clip(G, .8, 1.4)
    to = .75*(plain*ramp(G[..., 0]/G[..., 2], 1.25, .6)*np.clip((1.02-g)/.25, 0, 1))[..., None]; w = plain[..., None]
    c = c*(G*(1-w)+np.clip(g, .8, 1.15)[..., None]*w); c = c*(1-to)+near*to
    return c*np.minimum(1, .93/np.maximum(c.max(2, keepdims=True), 1e-6))


def join(c, comes, on, strip, near, s, atlas):
    """Along the cuts of the map: a cut goes through the fur, but each side was reckoned with its own hairs only. The strip is filled along the hairs, and both sides are brought to the mean of the fur around them in space."""
    y, x = np.nonzero(strip); to = near[y, x]; sum_ = np.zeros((len(y), 5), 'f'); good = on & ~strip
    for k in range(-34, 35):
        i, j = (y-k*to[:, 1]+.5).astype('i4').clip(0, N-1), (x+k*to[:, 0]+.5).astype('i4').clip(0, N-1)
        sum_ += np.c_[np.log(np.maximum(c[i, j], 1e-5)), comes[i, j], np.ones(len(i), 'f')]*(good[i, j]*np.float32(np.exp(-abs(k)/7)))[:, None]
    ok = sum_[:, 4] > 1e-4; a = sum_[ok]/sum_[ok][:, 4:]; y, x = y[ok], x[ok]; c[y, x], comes[y, x] = np.exp(a[:, :3]), a[:, 3]; strip[y, x] = False
    pix, face, st = atlas; some = (pix % 4 == 0).all(1); py, px = pix[some].T; at = paint.spread(np.c_[s.v, .35*s.n], s.q, face[some], st[some])
    far = distance_transform_edt(on); all_ = np.dstack([np.log(np.maximum(c, 1e-5)), comes])*on[..., None]
    mean = lambda g, least: np.dstack([gaussian_filter(all_[..., k].astype('f'), g)/np.maximum(gaussian_filter(on.astype('f'), g), least) for k in range(4)])[py, px]
    own, here = mean(24., 1e-3), mean(2., 1e-2); q = far[py, px] < 110
    d, i = cKDTree(at).query(at[q], k=220, distance_upper_bound=.75, workers=4); g = np.where(np.isfinite(d), np.exp(-.5*(np.minimum(d, 9)/.26)**2), 0)
    middle = np.stack([(np.append(here[:, k], 0)[i]*g).sum(1) for k in range(4)], 1)/np.maximum(g.sum(1), 1e-9)[:, None]
    off = np.zeros((N//4, N//4, 5), 'f'); off[py[q]//4, px[q]//4] = np.c_[middle-own[q], np.ones(q.sum())]
    big = [np.asarray(Image.fromarray(gaussian_filter(off[..., k], 1.5)).resize((N, N), Image.BILINEAR)) for k in range(5)]; fade = np.clip(1-far/90, 0, 1)**1.3*on
    off = np.dstack([b/np.maximum(big[4], 1e-3)*fade for b in big[:4]])
    white = (ramp(c@LUM, .12, .12)*np.clip((.6-paleness(c))/.2, 0, 1))[..., None]; tint = off[..., :3]; tint = tint*(1-white)+white*tint.mean(2, keepdims=True)
    return c*np.exp(np.clip(tint, -1, 1)), np.clip(comes+off[..., 3], .02, 1.6), strip


def bake(say=lambda *_: None):
    x = film.Actor(GROWN); say('hairs grown')
    _, coat, s, _ = animal.dress(mesh.PLAIN); n = mesh.normals(s.v, s.q)[0]
    i, c, high, way = lay(x.hairs, s.v, s.q, n); share = x.share; del x; say('laid down')
    deep = below(i, high); y, x = (a//2 for a in np.divmod(i, W)); atlas = pix, face, st = paint.atlas()
    on = np.zeros((N, N), bool); on[tuple(pix.T)] = True; F = np.zeros((N, N, 8), 'f'); of = np.c_[s.v[:, 0], s.length, coat.ear, s.n[:, 2], paint.furred(coat), coat.depth, cards.ringed(s, coat), coat.deep]
    for a in range(0, len(pix), 800000):
        k = slice(a, a+800000); F[tuple(pix[k].T)] = paint.spread(of, s.q, face[k], st[k])
    along, _, ear, up, furred, depth, tail, inner = np.moveaxis(F, -1, 0)
    ok = on[y, x] & (furred[y, x] > .4); y, x, c, high, way, deep = (a[ok] for a in (y, x, c, high, way, deep)); f = F[y, x]
    c = cards.warm(cards.pale(np.maximum(c*share**.2, 1e-4)), np.clip(f[:, 6], 0, 1)); c = cards.expose(cards.shaded(c, f[:, 1], (cards.headed(f[:, 0])*np.clip(1.2-20*f[:, 2], 0, 1)).astype('f'), f[:, 3])); say('coloured')
    # From the fine pixels to those of the picture.
    k = y*N+x; many = np.bincount(k, minlength=N*N).reshape(N, N).astype('f'); m = many > 0
    mean = lambda v: (np.bincount(k, v, minlength=N*N)/np.maximum(many.ravel(), 1)).astype('f').reshape(N, N)
    S = np.dstack([mean(c[:, j]*np.exp(-DARK*deep)) for j in range(3)]); H = mean(high)
    way = np.c_[way[:, 1], -way[:, 0]]; way = way/np.maximum(np.linalg.norm(way, axis=1), 1e-3)[:, None]
    near = np.dstack([gaussian_filter(mean(way[:, j]), 14.) for j in (0, 1)]); near = near/np.maximum(np.linalg.norm(near, axis=2), 1e-4)[..., None]; to = near[y, x]
    slant = mean(way[:, 0]*to[:, 1]-way[:, 1]*to[:, 0]); comes = mean(np.exp(-WITHIN*deep))
    comes = np.where(m, .8*comes/np.maximum(gaussian_filter(comes*m, 40.)/np.maximum(gaussian_filter(m.astype('f'), 40.), 1e-3), .2), 1.)
    strip = on & (distance_transform_edt(on) <= STRIP); a = run(np.dstack([np.log(np.maximum(S, 1e-5)), comes]), near, m & ~strip); S, comes = np.exp(a[..., :3]), a[..., 3]; say('run on')
    # Light goes from hair to hair: a dark one beside pale ones is not as dark as it is alone. In black fur the hairs differ little: there more of it is kept than there is.
    L = np.dstack([gaussian_filter(S[..., j]*m, 5.) for j in range(3)])/np.maximum(gaussian_filter(m.astype('f'), 5.), 1e-3)[..., None]; e = (.2-1.1*np.clip((.035-L@LUM)/.02, 0, 1))[..., None]
    S = np.where(m[..., None], np.maximum(S, 1e-5)**(1-e)*np.maximum(L, 1e-5)**e, 0)
    plain = cards.coat_picture(); w = (np.clip((many-.5)/1.5, 0, 1)*ramp(furred, .5, .3))[..., None]; c = matched(plain*(1-w)+S*w, 1-ramp(along, 15, 6)); high = np.where(m, (H-inner)/(REACH*np.maximum(depth, .03)), 0)*on
    paw = (along < cards.HEAD) & (tail < .02) & ((up < -.45) | (F[..., 1] < .7)); c = np.where(paw[..., None], c/np.maximum(light(c)/light(plain)/2.2, 1)[..., None], c)          # soles and toes keep the colour they had
    end = (np.clip((along[on].min()+6.3-along)/3.4, 0, 1)*on)[..., None]; y = (c@LUM)[..., None]; c = c*(1-end)+end*BLACK*np.clip(y/np.maximum(gaussian_filter(y[..., 0], 6)[..., None], 1e-4), .75, 1.35)
    c, comes, strip = join(c, comes, on, strip, near, s, atlas); say('joined')
    i = tuple(distance_transform_edt(~(on & ~strip), return_distances=False, return_indices=True))           # carried on beyond the edges of the pieces
    byte = lambda *a: np.dstack(a).round().clip(0, 255).astype('u1')
    return byte(paint.srgb(c[i]), 255*high[i]), byte(255*small(np.where(m, comes, .8)[i]), np.zeros((N//2, N//2)), 127.5+127.5*small(np.where(m, slant, 0)[i]))


def pictures(say=lambda *_: None):
    text = cards.sources()+b''.join((mesh.HERE/f).read_bytes() for f in ('animal.py', 'baked.py', 'match.npz'))+inspect.getsource(film.Actor.__init__).encode()
    key = hashlib.sha1(text).hexdigest()[:8]; kept = [mesh.KEPT/f'{name}_{key}.png' for name in ('pelt', 'lit')]
    if not all(k.exists() for k in kept):
        made = bake(say)
        for name in ('pelt', 'lit'):
            for old in mesh.KEPT.glob(f'{name}_????????.png'):
                old.unlink()
        for a, k in zip(made, kept):
            Image.fromarray(a).save(k, compress_level=1)
    return [np.asarray(Image.open(k)) for k in kept]


if __name__ == '__main__':
    t0 = time.time(); pictures(lambda *a: print(*a, round(time.time()-t0, 1), 's', flush=True)); print('done', round(time.time()-t0, 1), 's')
