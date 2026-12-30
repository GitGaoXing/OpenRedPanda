"""Fur for a game: strips of a few triangles with a transparent picture of a tuft on them (fur cards), laid along the ways of the hair, and single hairs where cards are too coarse.

Made here: the picture of the tufts, the picture of the coat (the pattern with wisps and hairs drawn in), how much hair lies around every place, and the cards and hairs of every level of detail.
Skin and cards take their colour from the one picture of the coat, so rings and borders of the face are where they are on the skin. Light and shade are not in the colours: web/pelt.js works them out
from the way of the hair and from how much hair lies around. For engines without such a material COLOR_0 holds the colour with an even shade. Nothing is drawn by hand: a change in coat.py, fur.py or
the painted layer comes through.
"""
import hashlib
import inspect
import io
from dataclasses import dataclass, replace
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial import cKDTree
import fur
import mesh
import paint
from shape import back, unit

WIDE, HIGH, FINER = 256, 512, 3                         # pixels of one tuft; how much finer it is drawn
ROWS, COLS = 4, 8
BODY, LOOSE, CROWN, SOFT = range(ROWS)                  # rows of the picture; in CROWN the first four are dense and the others loose
SOFTS = 3                                               # tufts in the row SOFT; after them come the fringe of the ear and the three pictures of the lock below it, and its last place is all hair, for the whiskers
BANDS = 5                                               # pieces of the fringe, one above the other in one place
TONE = np.array([2.6, 2.6, 2.6, 1.3])                   # brightness of a hair against the mean of its tuft that is white in the picture, for each row
# Kinds of tufts: hairs, wisps they are drawn together to and how much, spread of the wisps and of their ends, hairs that go their own way, length, thickness in pixels, unevenness, paler tips.
DENSE = dict(n=468, wisps=110, pull=.44, spread=(.006, .0165), lean=.065, stray=.10, length=(.42, .85), thick=1.125, tone=.40, tip=.45)
THIN = dict(n=117, wisps=34, pull=.44, spread=(.006, .015), lean=.09, stray=.12, length=(.50, .95), thick=1.125, tone=.37, tip=.57)
DENSE_HEAD = dict(n=324, wisps=78, pull=.42, spread=(.0075, .0195), lean=.060, stray=.10, length=(.42, .85), thick=1.4, tone=.38, tip=.42)
THIN_HEAD = dict(n=85, wisps=26, pull=.43, spread=(.0075, .018), lean=.085, stray=.12, length=(.50, .90), thick=1.4, tone=.35, tip=.51)
WHITE = dict(n=297, wisps=56, pull=.44, spread=(.009, .0225), lean=.055, stray=.05, length=(.42, .80), thick=1.44, tone=.16, tip=.09)
# Light that has gone round among many hairs of one colour comes out brighter and more orange than from one of them. Read off the high quality stills, for red and golden fur and for the tail.
GAIN = dict(gold=(.30, .232, .38), red=(.84, 1.68, 1.85), tail=(1.18, 1.84, 2.4))
RINGS = np.array([(.28, .093, .053), (.69, .34, .172)], 'f')      # the dark and the pale rings, as they come out in the high quality stills
BROW = np.array([(.23, .10, .047), (.66, .58, .51)], 'f')         # brown and white hairs side by side at the borders of the white of the face
OPEN = 1.5
SHADE = (-.2, .2, .8), (.50, .58, 1.05)                  # brightness of brown fur on the head by how far it looks up, as measured in the stills
STOUT = .45                                             # how much wider hairs are when only some of them are drawn: this power of the share left out
HEAD = 41.                                              # the head begins here, centimetres from the rear of the standing animal
FOLLOW = .5, .92                                        # a card takes its colour from below this share of the way from its root to the point, so that borders fray; on the face and the tail nearly from right below
DEEPEST = 8.                                            # what 1 stands for in the attribute _SH


# ---------------------------------------------------------------- the picture of the tufts
def _hairs(r, n, wisps, pull, spread, lean, stray, length, thick, tone, tip):
    """Hairs in wisps that begin and end all over the tuft, or a card would show its edges: places across (n, 24) and along it 0..1, widths in pixels, brightness, which lie in front."""
    t = np.linspace(0, 1, 24)[None]; g = lambda s: r.normal(0, s, n)
    long = r.uniform(*length, wisps); end = .30+.70*r.random(wisps)**.85; begin = np.maximum(end-long, -.04); long = end-begin
    at = np.clip(r.normal(0, .21, wisps), -.42, .42); to = at+r.normal(0, lean, wisps); bright, front, half = np.exp(r.normal(0, tone*.6, wisps)), r.random(wisps), r.uniform(*spread, wisps)
    k = r.integers(0, wisps, n); off = g(1)*half[k]; wild = r.random(n) < stray
    stop = to[k]+off*(1-np.where(wild, 0, pull))+np.where(wild, g(.06), 0)
    root = np.maximum(begin[k]+r.uniform(-.05, .12, n), -.02); reach = (end[k]-r.uniform(0, .16, n)*long[k]).clip(None, .995)-root
    x = at[k][:, None]+off[:, None]+(stop-at[k]-off)[:, None]*t**1.35+.010*np.sin(r.uniform(3, 7, (n, 1))*t+r.uniform(0, 6.3, (n, 1)))*t
    w = thick*np.exp(g(.20))[:, None]*np.interp(t, (0, .12, .45, .75, 1), (.25, .9, 1, .55, .08))
    c = bright[k][:, None]*np.exp(g(tone))[:, None]*(1+tip*np.where(r.random(n) < .40, 1, .2)[:, None]*np.clip((t-.45)/.5, 0, 1)**1.3)
    ok = reach > .12
    return [a[ok] for a in (np.clip(x, -.485, .485), root[:, None]+reach[:, None]*t, w, c, .55*front[k]+.45*r.random(n)+.35*root)]


def _tuft(r, kind, shape, root):
    """One tuft: brightness against the mean, light that comes to the hair inside the tuft, slant of the hair to the side, cover. `shape`: width by length of its cards, `root`: light at the roots."""
    x, y, w, c, front = _hairs(r, **kind); wide, high = WIDE*FINER, HIGH*FINER
    X, Y = (.5+x)*wide, (1-np.clip(y, -.02, 1)*.985)*high
    slant = np.sin(np.arctan2(np.gradient(x, axis=1)*shape, np.gradient(y, axis=1)))
    pictures = [Image.new('F', (wide, high), 0.) for _ in range(5)]; pens = [ImageDraw.Draw(a) for a in pictures]
    for i, k in enumerate(np.argsort(front)):
        for j in range(x.shape[1]-1):
            for pen, v in zip(pens, (1., c[k, j], slant[k, j], i/len(x), j/(x.shape[1]-1))):
                pen.line([(X[k, j], Y[k, j]), (X[k, j+1], Y[k, j+1])], fill=float(v), width=max(1, int(round(w[k, j]*FINER))))
    cover, *rest = (np.asarray(a, 'f') for a in pictures); small = lambda a: a.reshape(HIGH, FINER, WIDE, FINER).mean((1, 3))
    a = small(cover); tone, slant, rank, along = (small(v*cover)/np.maximum(a, 1e-3) for v in rest)
    over = sum(np.maximum(gaussian_filter(rank*a, g)/(gaussian_filter(a, g)+1e-3)-rank, 0) for g in (2., 6.))
    light = np.exp(-1.5*over)*np.interp(along, (0, .2, .55, 1), (root, root/2+.49, .95, 1.))*(.72+.28*gaussian_filter(rank, 1.))/.95
    near = tuple(distance_transform_edt(a < .03, return_distances=False, return_indices=True))        # colour goes on beyond the hairs, or their edges would change far away
    return np.dstack([tone[near], light[near], .5+.5*slant[near], a])


def tufts():
    """For every pixel brightness of the hairs, and for web/pelt.js light inside the tuft (red, as in the occlusion of glTF) and slant (blue); then their cover. And the place that is all hair."""
    out = np.zeros((ROWS*HIGH, COLS*WIDE, 4), 'f'); out[..., 1] = 1; out[..., 2] = .5
    for row, col, kind, shape in [(BODY, k, DENSE, .44) for k in range(8)]+[(LOOSE, k, THIN, .31) for k in range(8)]+[(CROWN, k, *((DENSE_HEAD, .5) if k < 4 else (THIN_HEAD, .37))) for k in range(8)]+[(SOFT, k, WHITE, .45) for k in range(SOFTS)]:
        t = out[row*HIGH:(row+1)*HIGH, col*WIDE:(col+1)*WIDE] = _tuft(np.random.default_rng(row*10+col+7), kind, shape, .78 if row == SOFT else .5)
        t[..., 0] /= np.exp(np.average(np.log(np.maximum(t[..., 0], .05)), weights=t[..., 3]))
    out[SOFT*HIGH:, -WIDE:] = 1, 1, .5, 1
    return out, (1-.5/COLS, 1-.5/ROWS)


def files(out, more=()):
    """The two pictures of tufts() as .png, with those of the fringe of the ear and of the lock below it."""
    out = out.copy()
    for k, a in enumerate(more):
        if a is not None:
            out[SOFT*HIGH:, (SOFTS+k)*WIDE:(SOFTS+k+1)*WIDE] = a
    tone = paint.srgb(np.clip(out[..., 0]/np.repeat(TONE, HIGH)[:, None], 0, 1))
    made = []
    for a in (np.dstack([tone]*3+[255*out[..., 3]]), np.dstack([255*out[..., 1], np.zeros_like(tone), 255*out[..., 2]])):
        b = io.BytesIO(); Image.fromarray(np.round(a).clip(0, 255).astype('u1')).save(b, 'PNG', compress_level=9); made.append(b.getvalue())
    return made


# ---------------------------------------------------------------- colours
def warm(c, tail):
    """The colour of a coat of hairs of the colours `c`. `tail`: share of the ringed tail."""
    t = tail.reshape(tail.shape+(1,)*(c.ndim-tail.ndim))
    r, g, b = (np.maximum(c[..., k:k+1], 1e-4) for k in range(3))
    on = np.clip((r-.01)/.05, 0, 1)*np.clip((r/b-1.5)/2.5, 0, 1)
    x = np.clip((r/g-2.2)/4., 0, 1); rust = x*x*(3-2*x)*on; x = rust*(1-t); held = np.clip(3*t, 0, 1)               # already where the tail begins, straw is that of the rings; only rust keeps the light of the coat
    tail, t = t, t*np.clip((r/b-1.3)/1.2, 0, 1)                  # the black tip stays neutral
    gold, red, ring = (np.array(GAIN[k]) for k in ('gold', 'red', 'tail'))
    c = c*(1+on*np.minimum(1-t, 1-held*(1-rust))*(gold-1))*(1+x*(red/gold-1))*(1+on*np.maximum(t, held*(1-rust))*(ring-1))+.003*tail**6*(1-on)
    # On the tail the hue goes with the brightness, as measured in the stills: dark hairs rust, pale ones straw; redder at the root.
    y = np.clip(c@np.array([.21, .72, .07], c.dtype), 0, .5)[..., None]; far = np.clip(1.5*tail-.25, 0, 1)
    much = .85*np.maximum(held*(1-rust), np.clip(3*tail, 0, 1))*np.clip((r-.01)/.05, 0, 1)*np.clip((r/b-1.15)/.5, 0, 1)
    like = np.concatenate([np.ones_like(y), .20+.53*y+far*(.055+.08*y), .115+.18*y+far*(.055+.06*y)], -1)
    c = c*(1+.10*much*far)+much*(c[..., :1]*like-c)
    y = np.clip((c@np.array([.21, .72, .07], c.dtype))[..., None], .01, 1); t = np.maximum(t, held*(1-rust))*on
    soft = 1+t*((y/.17)**-.12-1); dim = t*np.clip((.13-y)/.09, 0, 1)                              # between the pale and the dark rings there is less difference than from hair to hair
    return c*soft*(1+dim*(np.array([1.12, .97, .74], c.dtype)-1))


def headed(x):
    """Share of the head at the place `x` along the animal: it comes in over the neck, or a line would show round it."""
    return np.clip((x-HEAD+4)/8, 0, 1)


def parted(s, coat, white):
    """Where the fur parts on the white of the ear and its hairs stand upright, 0 to 1."""
    return ((coat.ear > .3) & (s.v[:, 0] > HEAD))*np.clip((white-.55)/.4, 0, 1)*np.clip((.60-np.linalg.norm(s.way, axis=1))/.15, 0, 1)


def ringed(s, coat):
    """Share of the ringed tail at every point of the net. It rises over the first six centimetres of the tail: there the red of the rump still lies over the rings."""
    on = coat.rings > .5; into = cKDTree(s.v[~on]).query(s.v)[0]; x = np.clip((into-.5)/6, 0, 1)
    return np.where(on, x*x*(3-2*x), 0).astype('f')


def grain(s, coat):
    """Brightness of wisps and of single hairs at every pixel of the picture of unwrap.py: noise drawn out along the way the hair lies. Tuft by tuft that way swings to either side: drawn out all in parallel the wisps join up to the lines of a fingerprint."""
    pix, face, st = paint.atlas()
    part = [slice(a, a+400000) for a in range(0, len(pix), 400000)]
    read = lambda v: np.concatenate([paint.spread(v, s.q, face[k], st[k]) for k in part]).astype('f')
    p, way = read(s.v), read(unit(s.way))
    long, furred, tail, ear, up = read(np.c_[s.length, paint.furred(coat), ringed(s, coat), coat.ear, s.n[:, 2]]).T
    r, n = np.random.default_rng(1), 128
    swing = gaussian_filter(r.normal(size=(n,)*3).astype('f'), 1., mode='wrap'); swing /= swing.std(); up3 = unit(read(s.n))
    for k in part:
        a = .38*map_coordinates(swing, (p[k]/.33).T, order=1, mode='grid-wrap')[:, None]
        way[k] = way[k]*np.cos(a)+np.cross(up3[k], way[k])*np.sin(a)
    out = []
    for blur, cell, reach in ((.75, .075, .24), (.55, .036, .22)):
        noise = gaussian_filter(r.normal(size=(n,)*3).astype('f'), blur, mode='wrap')
        a = np.zeros(len(p), 'f')
        for k in part:
            for j in np.linspace(-1, 1, 13):
                a[k] += (1-.6*abs(j))*map_coordinates(noise, ((p[k]+(j*(reach*long[k]+.05))[:, None]*way[k])/cell).T, order=1, mode='grid-wrap')
        out.append(a/a.std())
    return pix, *out, furred, np.clip(tail, 0, 1), ear, long, headed(p[:, 0])*(ear < .02), up, p


def part_hairs(c, y, x, noise, ok, tail, reach=50):
    """The colours in the warm light of the coat. At a border of white fur the white and the coloured hairs are warmed each for itself and then lie side by side: warmed together they turn mauve.
    `reach`: pixels to the pure colour on either side."""
    light, k = c[y, x]@np.array([.21, .72, .07], 'f'), warm(c[y, x], tail)
    pure = []
    for on in (light > .42, light < .13):
        m = np.zeros(c.shape[:2], bool); m[y[on], x[on]] = True
        far, i = distance_transform_edt(~m, return_indices=True)
        pure.append((far[y, x], c[tuple(i[:, y, x])]))
    (a, white), (b, other) = pure
    on = ok & (a < reach) & (b < reach) & (other[:, 0] > 1.7*other[:, 2]+.035)        # white into black is grey and may stay so
    w = .5*np.clip((light-.10)/.36, 0, 1)+.5*b/(a+b+1e-6); w = np.clip(w+.22*noise*np.minimum(4*w*(1-w)+.10, 1), 0, 1); w = (w*w*(3-2*w))[:, None]
    k[on] = (warm(white, tail)*w+warm(other, tail)*(1-w))[on]
    return k


def sources():
    """All that the picture of the coat is made from."""
    text = b''.join((mesh.HERE/f).read_bytes() for f in ('coat.py', 'fur.py', 'paint.py', 'shape.py', 'topo.py', 'lips.py', 'unwrap.py'))+(paint.LAYER.read_bytes() if paint.LAYER.exists() else b'')
    text += b''.join((mesh.S.DRAWINGS/f).read_bytes() for f in ('panda.py', 'surface.py', 'mouth.py', 'skin.py', 'lines.json'))
    text += ''.join(map(inspect.getsource, (coat_picture, part_hairs, headed, ringed, grain, warm, pale, expose, shaded, uneven))).encode()+repr((GAIN, OPEN, SHADE, RINGS, BROW)).encode()
    return text


def coat_picture():
    """The pattern with its painted layer (paint.write) and the grain of the fur, in linear light, 4096 across. Kept in out/ until something changes that it is made from."""
    import animal
    kept = mesh.KEPT/f'coat_{hashlib.sha1(sources()).hexdigest()[:8]}.png'
    if kept.exists():
        return fur.linear(np.asarray(Image.open(kept).convert('RGB'))).astype('f')
    path = paint.write()
    _, coat, s, _ = animal.dress(mesh.MIDDLE)
    pix, wisp, hair, furred, tail, ear, long, head, up, p = grain(s, coat)
    c = fur.linear(np.asarray(Image.open(path).convert('RGB'))).astype('f')
    y, x = pix.T
    k = part_hairs(c, y, x, .7*wisp+.5*hair, (furred > .9) & (tail < .02) & (ear < .02), tail)
    red = np.clip((k[:, :1]-k[:, 2:])/(k[:, :1]+.01), 0, 1)
    much = (.05+.20*red)*furred[:, None]
    k = expose(pale(k*np.exp(much*np.clip(wisp, -2.2, 2.2)[:, None]+.75*much*np.clip(hair, -2.2, 2.2)[:, None]-.6*much**2)))
    c[y, x] = uneven(k, np.clip(wisp, -2, 2), np.clip(hair, -2, 2), furred > .5, tail, ear, long, head, up, p)
    on = np.zeros(c.shape[:2], bool); on[y, x] = True
    c = c[tuple(distance_transform_edt(~on, return_distances=False, return_indices=True))]
    for old in mesh.KEPT.glob('coat_????????.png'):
        old.unlink()
    c = np.round(paint.srgb(c)).astype('u1'); Image.fromarray(c).save(kept)
    return fur.linear(c).astype('f')                     # as rounded as it is read back later


def uneven(raw, wisp, hair, furred, tail, ear, long, head, up, p):
    """The colours of the coat as the light of web/pelt.js needs them: some of the shade of the head, hairs in white and black fur, clean borders of the white of the face, and the two colours of the rings."""
    ramp = lambda a, lo, wide: np.clip((a-lo)/wide, 0, 1)
    much = (.8-.6*ramp(raw.min(-1), .12, .25))[:, None]
    c = raw*(1-much)+much*shaded(raw, long, head, up)
    on = (ramp(c.min(-1), .3, .2)*furred)[:, None]; c = c*np.exp(on*(.045*wisp+.05*hair)[:, None]-.03*on)
    # Between white and brown on the face the colour halfway comes out as peach: each hair there is rather one or the other. Not on the muzzle and the mouth, whose colours are as they should be.
    blue = c[:, 2]; to = ramp(blue, .26, .20)[:, None]; to = to*to*(3-2*to); away = np.maximum(ramp(p[:, 2], 20., .6), ramp(np.abs(p[:, 1]), 3.4, .5))
    on = (ramp(blue, .06, .03)*(1-ramp(blue, .48, .08))*(head > .5)*(ear < .1)*furred*away)[:, None]; c = c*(1-on)+on*(BROW[0]*(1-to)+BROW[1]*to)
    on = ((1-ramp(c.max(-1), .04, .06))*furred*(tail < .1))[:, None]; c = c*np.exp(on*(.40*wisp+.35*hair)[:, None]-.12*on)
    y = np.maximum(raw@np.array([.21, .72, .07], 'f'), 1e-4); to = ramp(y, .14, .44)[:, None]; to = .6*to*to*(3-2*to)+.4*to
    on = (ramp(y, .05, .06)*np.clip(1.4*tail, 0, 1))[:, None]
    return np.where(tail[:, None] > .015, raw*(1-on)+(RINGS[0]*(1-to)+RINGS[1]*to)*on, c).astype('f')


def pale(c):
    """White fur is not whiter than this: an engine adds its own light."""
    w = np.clip((np.min(c, -1, keepdims=True)-.15)/.3, 0, 1)
    return np.minimum(c, .58+.1*(c-.58))*(1+w*(np.array([1.03, .985, .94])-1))


def shaded(c, long, head, up):
    """Shade between the hairs of the head that a card or the skin does not show. White fur that is long, on cheeks and brows, is darker than the short one of the muzzle; brown fur is darker and redder where it does not
    look up, and most of all in the stripe below the eye. `long`: length of the hair, `head`: 1 on the head, without the ears, `up`: how far the skin looks up."""
    fit = lambda v: np.reshape(v, np.shape(long)+(1,)*(c.ndim-np.ndim(long)))
    low = c.min(-1, keepdims=True); white = np.clip((low-.12)/.25, 0, 1); dim = fit(np.clip((long-.55)/.45, 0, 1)*head)
    y = np.maximum(c@np.array([.21, .72, .07], c.dtype), 1e-4)[..., None]; brown = fit(head)*np.clip(1-(low-.03)/.09, 0, 1)*np.clip((c[..., :1]/np.maximum(c[..., 2:], 1e-4)-1.6)/1.2, 0, 1)
    deep = fit(np.interp(up, SHADE[0], SHADE[1]))*np.clip((y/.10)**.45, .5, 1.1)
    return c*(1-.17*white*dim)*(1+brown*(deep**np.array([.74, 1.12, 1.30], c.dtype)-1))


def white_lock(y):
    """Colour of the hairs of the lock below the ear, from how bright each is: cream, and grey towards the hollow."""
    return np.interp(y, (0, .1, .25, .5, .9), (0, .055, .32, .54, .59))[..., None]*np.array([1., .945, .855])


def expose(c):
    """The colours above were matched by eye under a bright lamp. In the light of the stills they need to be this much brighter, all but the black fur."""
    y = np.maximum(c@np.array([.21, .72, .07], c.dtype), 1e-6)[..., None]
    c = c*(1+(OPEN-1)*np.clip((y-.012)/.03, 0, 1)+.15*np.clip((y-.25)/.2, 0, 1))
    return c*np.minimum(1, .94/np.maximum(c.max(-1, keepdims=True), 1e-6))


def finer(hairs, times):
    """The lock below the ear with `times` as many hairs, each so much thinner: the new ones run between two that lie side by side. Left and right stay mirrored."""
    p, w, c, corner, share = hairs; half = len(p)//2; r = np.random.default_rng(8)
    a = r.permutation(np.tile(np.arange(half), int(np.ceil(times))))[:int(half*(times-1))]
    key = np.c_[p[:half, 0], p[:half, -1]]; b = cKDTree(key).query(key[a], k=9)[1][np.arange(len(a)), r.integers(1, 9, len(a))]
    f = r.uniform(.25, .75, len(a)); a, b, f = np.r_[a, a+half], np.r_[b, b+half], np.r_[f, f]
    two = lambda x: x[a]*(1-f).reshape(-1, *[1]*(x.ndim-1))+x[b]*f.reshape(-1, *[1]*(x.ndim-1))
    order = np.r_[np.arange(half), 2*half+np.arange(len(a)//2), half+np.arange(half), 2*half+len(a)//2+np.arange(len(a)//2)]
    return tuple(np.concatenate(x)[order] for x in ((p, two(p)), (w*times**-.5, two(w)*times**-.5), (c, two(c)), (corner, corner[a]), (share, share[a])))


# ---------------------------------------------------------------- how much hair lies around
class Depth:
    """How much hair light has to pass from every side to reach a place of the standing animal. It is drawn together to four numbers a, b: about a+b.d towards the direction d (optical depth; open sides count most)."""
    CELL, REACH, SIDES, MOST, TAU = .3, 7., 48, 6., .45

    def __init__(self, s, hairs):
        self.low = s.v.min(0)-6; size = np.ceil((s.v.max(0)+6-self.low)/self.CELL).astype(int); there = np.zeros(size.prod())
        for name in ('guard', 'middle', 'under', 'tufts', 'lone'):
            p, w, *_ = hairs[name]
            i = (((p[:, 1:]+p[:, :-1])/2-self.low)/self.CELL).astype(int).reshape(-1, 3); ok = ((i >= 0) & (i < size)).all(1)
            there += np.bincount(np.ravel_multi_index(i[ok].T, size), ((w[:, 1:]+w[:, :-1])*np.linalg.norm(np.diff(p, axis=1), axis=2)*.8).reshape(-1)[ok], size.prod())
        at = np.stack(np.meshgrid(*map(np.arange, size), indexing='ij'), -1).reshape(-1, 3)*self.CELL+self.CELL/2+self.low
        far, i = cKDTree(s.v).query(at, distance_upper_bound=14, workers=6); ok = np.isfinite(far); body = np.zeros(len(at), 'f'); body[ok] = ((at[ok]-s.v[i[ok]])*s.n[i[ok]]).sum(1) < -.15
        self.grid = np.maximum(gaussian_filter(there.reshape(size)/self.CELL**3, .7), 12*gaussian_filter(body.reshape(size), .5)).astype('f')
        k = np.arange(self.SIDES)+.5; z = 1-2*k/self.SIDES; a = np.pi*(1+5**.5)*k
        self.to = np.c_[np.sqrt(1-z*z)*np.cos(a), np.sqrt(1-z*z)*np.sin(a), z]
        self.steps = np.concatenate([np.arange(.15, 2.4, .3), np.arange(2.7, self.REACH, .6)])
        self.lock = cKDTree(hairs['tufts'][0][:, 1:].reshape(-1, 3))          # its white hairs hand the light on: they hardly darken what lies among them

    def __call__(self, p, part=60000):
        A = np.c_[np.ones(self.SIDES), self.to]; ds = np.gradient(self.steps); out = np.empty((len(p), 4), 'f')
        for k in range(0, len(p), part):
            q = p[k:k+part]; t = np.empty((len(q), self.SIDES), 'f')
            for j, d in enumerate(self.to):
                t[:, j] = map_coordinates(self.grid, ((q[:, None]+d*self.steps[None, :, None]-self.low)/self.CELL-.5).reshape(-1, 3).T, order=1).reshape(len(q), -1)@ds
            t = np.minimum(t*self.TAU, self.MOST); w = np.exp(-.5*t)+.05
            out[k:k+part] = np.linalg.solve(np.einsum('nk,ki,kj->nij', w, A, A), np.einsum('nk,ki,nk->ni', w, A, t)[..., None])[..., 0]
        return out*np.interp(self.lock.query(p, distance_upper_bound=1.2, workers=6)[0], (.25, .9), (.4, 1))[:, None].astype('f')


def shade(sh, c):
    """How much of an even sky comes to a place with the depths `sh` in fur of the colour `c`: what web/pelt.js works out for the light from all sides, for engines that do not."""
    y = np.clip(c@np.array([.3, .6, .1]), 0, 1); x = np.clip((y-.2)/.3, 0, 1); takes = .85*(1-(.84+.10*x*x*(3-2*x))*np.sqrt(y)); b = np.linalg.norm(sh[..., 1:], axis=-1)
    parts = [(1+.6*q, np.exp(-.5*takes*np.maximum(sh[..., 0]-b*np.clip(q, -.75, .85), 0))) for q in (1, .5, 0, -.5)]
    return np.clip(1.6*sum(w*a for w, a in parts)/sum(w for w, _ in parts), .15, 1)


# ---------------------------------------------------------------- cards
@dataclass
class Layer:
    """One layer of cards. Lengths are centimetres on the flank; elsewhere they follow the length of the coat."""
    over: float             # how many cards lie over each other
    wide: float
    long: float
    high: float             # height of the tips as a share of the depth of the coat
    roll: float             # turn about the length of the card, radians
    points: int = 3         # along a card on long fur; short fur is nearly straight and gets one less
    slim: float = 0.        # so much narrower on the tail
    lift: float = .22       # spread of the height
    seed: int = 1

    def but(self, seed, **times):
        return replace(self, seed=self.seed+seed, **{k: getattr(self, k)*v for k, v in times.items()})


@dataclass
class Strips:
    """Cards or single hairs: points (n, k, 2, 3), normals (n, k, 3), places on the picture of the tufts (n, k, 2, 2) or None, own colour (n, k, 3) or None for that of the picture of the coat, and the roots."""
    p: np.ndarray
    n: np.ndarray
    uv: np.ndarray
    own: np.ndarray
    corner: np.ndarray
    share: np.ndarray
    tone: np.ndarray        # what white in the picture of the tufts stands for (n)
    solid: bool = False     # not hair to the light
    tint: np.ndarray = None # COLOR_0 (n, k, 2, 3)
    coat: np.ndarray = None # _COAT (n, k, 2, 2)
    way: np.ndarray = None  # _HAIR (n, k, 4)
    sh: np.ndarray = None   # _SH (n, k, 4)


TAIL = dict(long=.85, wide=.80, over=1.15, high=1.0)               # cards of the tail and of the short fur of the head against those of the flank
FACE = dict(wide=.78, long=.85, over=.95)
MORE = dict(dark=.85, end=2.2)                          # so many more cards in black fur and at the end of the tail, where the outline would show bare skin
SINK = .6                                               # the coarse net cuts the round end of the tail short: there the roots lie so far below it
BLACK = 1.3                                             # cards of black fur rise so much higher: only its outline and the light on its tips show that it is fur
STAND, ROOM = .9, .66                                  # how far the fringe of the ear is turned from the way of its hairs to straight outwards; how high in its picture most hairs reach: the longest need the rest
# Levels of detail: the layers of each, how much cards of the ear lie over each other, how far the skin is lifted into the fur, the shortest fur with cards, and single hairs: how many, and points along each.
# `shells`: thin layers above the skin, cut out by the height of the hair (Game.shells), at these shares of baked.REACH. `rise`: cards grow out of the lifted skin and up to this share of the depth of the coat
# above it, not from the roots of the hair. `sheets`: the lock below the ear as its hairs in two pictures on bent sheets.
# `gather`: single hairs lie the way of their neighbours and lean together (Cards.gathered). In the stills neighbours run side by side and share their colour; few and wide ones that cross look like wire. `of`: how
# many neighbours set the way, `calm`: how far it is taken over, `each`: how many hairs share an end, `pull`: how far they lean to it, `stray`: share that keeps its own way; `head`, `black`, `white`: so much less
# there. `blend`: how much of their colour they share, `tone`, `dark`: how much one lock differs from the next, in black fur besides, `coal`: grey in black fur, `deep`: darker roots, `lit`: pale tips of red hairs, `rings`: hairs of the ringed tail.
# `black`: the same for black fur, in which locks are all there is to see. `close`: they lean together from lower down the smaller it is, `long`: the most a hair is longer than its neighbours, `one`: how much hairs of one
# lock differ, `even`: how much their light does, `short`: so much less of it all where the fur is short.
# `white`: the rim of the ear, the cheeks and the lock. `rim`, `cheek`: more single hairs on the rim and where the white of the cheek frays, `thin`: their width; `calm`: how far they lie side by side; `fray`: how much
# longer they grow over the brown, `melt`: how much of each other's colour hairs take on there; `glow`: rim, single hairs of the cheek and its skin (Game.bright) against their colours; `lock`: its brightness;
# `out`, `stand`: how far, in centimetres, the long hairs of the rim and its down stand off beyond the way they lie; `even`: how much their light differs from hair to hair; `down`: how much of their hue the short ones
# keep, how alike neighbours are, how much darker the roots; `parted`: how many times more hairs where the fur of the rim parts (Cards.combed).
RIM = (-125, -90, -58, -28, 0, 28, 58, 90, 125)         # degrees round the rim of the ear at which the ribbons of its fuzz stand
LEVELS = [
    dict(layers=[Layer(2.8, .66, 2.8, .60, .25, lift=.25, seed=2)], lift=.30, few=.20, strands=dict(guard=(192000, 3), middle=(18000, 3), under=(32000, 3), tufts=(14088, 4), fans=(144, 5)),
         gather=dict(of=16, calm=.8, each=16, pull=(.2, .55), stray=.13, head=.7, black=.5, white=.8, blend=.4, tone=.05, dark=.05, coal=.85, deep=.12, lit=.8, rings=(.80, .77, .69)),
         black=dict(calm=.7, stray=.08, pull=(.5, .9), each=22, close=.95, long=(.9, 1.3), blend=.75, tone=.30, coal=(.85, .85, 1.), deep=.42, one=.04, even=.35, short=.5),
         white=dict(rim=1.4, cheek=1.2, thin=(.7, .5), calm=(.8, .8*.8), fray=1., melt=.85, glow=(.80, 1.35, 1.33), lock=.70, out=.28, stand=.34, even=.4, down=(.55, .5, .12), parted=9.)),
    dict(layers=[Layer(.806, 1.3, 3., .82, .25, lift=.14, seed=2), Layer(.576, 1., 3.4, 1., .5, slim=.1, lift=.14, seed=3)], lift=.85, few=.28, strands=dict(tufts=(1500, 2)),
         shells=dict(head=(.58, .70), body=(.70,)), rise=.35, sheets=True, fringe=RIM),
    dict(layers=[Layer(1.6, 1.8, 3.4, .76, .25, points=2, slim=.1, lift=.14, seed=2)], fringe=RIM[1::2], lift=.82, rise=.25, few=.6, strands=dict(tufts=(2400, 2))),
    dict(layers=[], lift=.95, few=9, strands={})]


RED = (1.5, 1.23, .79), (.68, .65, .49), (.69, .59, .435)      # single hairs among red fur on the head, on the body, and there with the paler tips of gathered ones, against the colours of animal.py
LIFT = (.4, .85), (1., .6)                              # less of that on the head where it looks up, or the crown is a bright band from the front
THICK = 4.         # hairs of the lock below the ear for each one of animal.py


def plush(line, rim, edge, white, r):
    """White hairs side by side: those of the rim of the ear all about as high as their neighbours, those of the cheek longer where they run out over the brown (`edge`)."""
    go = line-line[:, :1]; long = np.linalg.norm(go[:, -1], axis=1); near = cKDTree(line[:, 0]).query(line[:, 0], k=30, workers=6)[1]; go = go/np.maximum(long, 1e-3)[:, None, None]
    mean = go[near].mean(1); mean = mean/np.maximum(np.linalg.norm(mean[:, -1], axis=1), .3)[:, None, None]; go = go+np.where(rim, *white['calm'])[:, None, None]*(mean-go)
    return line[:, :1]+go*np.where(rim, np.minimum(long, np.median(long[near], 1)*r.uniform(.8, 1.12, len(line))), long*(1+white['fray']*edge))[:, None, None]


class Cards:
    """The cards of a level of detail, `strips`, and its single hairs, `strands`. `white`: where the hairs are white, `lip`: no cards there."""
    def __init__(self, s, coat, hairs, share, spot, white, level, deep, lip):
        self.level, self.deep, self.tail = level, np.maximum(deep, 0), ringed(s, coat)
        self.s, self.coat, self.spot, self.strips, self.strands = s, coat, spot, {}, {}
        self.hairs = hairs = dict(hairs, tufts=finer(hairs['tufts'], THICK))
        p, _, c, corner, _ = hairs['guard']
        self.thinned = share**.2; self.tint = c*self.thinned                         # fewer hairs were made brighter (fur.grow); that is taken back
        light = self.tint[:, self.tint.shape[1]*2//3]@[.21, .72, .07]; self.kind = light > .22; mid = self.tint[:, self.tint.shape[1]*2//3]; self.red = (mid[:, 0] > 1.7*mid[:, 2]+.035) & ~self.kind
        self.tree = cKDTree(np.c_[p[:, 0], .8*s.n[corner[:, 0]]])
        on = self.kind & (coat.ear[corner[:, 0]] > .3); self.rim = cKDTree(p[on][:, 3:].reshape(-1, 3))
        on = np.where(self.tail[corner[:, 0]] > .5)[0]; k = np.arange(1, p.shape[1]); self.ring = cKDTree(p[on][:, k].reshape(-1, 3)), self.tint[on][:, k].reshape(-1, 3)
        self.paths = fur.Paths(s, 5, 4.6, np.random.default_rng(1), None)
        # On the white of the ear the hairs of the outer edge lie outwards and those next to the hollow lean in. Where they part they stand upright, and from the front one looks between them at the skin.
        self.parted = parted(s, coat, white); firm = np.linalg.norm(s.way, axis=1); on = (white > .5) & (coat.ear > .3) & (s.v[:, 0] > HEAD) & (firm > .5); self.lay = cKDTree(s.v[on]), s.way[on]*firm[on, None]**2
        self.L = L = LEVELS[level]; self.pictures = [None]*4
        dark = np.median((self.tint.reshape(len(self.tint), -1, 3).mean(1)@[.21, .72, .07])[self.tree.query(np.c_[s.v, .8*s.n], k=16, workers=6)[1]], 1)
        self.black = np.clip((.045-dark)/.02, 0, 1)*(coat.ear < .02)*(s.v[:, 0] < 48)*(self.tail < .3)
        self.more = 1+MORE['dark']*self.black+MORE['end']*np.clip((s.v[:, 0].min()+5.5-s.v[:, 0])/2.5, 0, 1)
        ok = np.clip((coat.length-L['few'])/.2, 0, 1)*((coat.ear < .02) & ~lip)       # shorter fur than this is only on the picture of the skin; cards set in gently
        ok = ok*np.where((white > .3) & (self.tail < .2), np.clip((coat.length-.55)/.25, 0, 1), 1)
        long, tail, head = coat.length > 1.1, self.tail > .3, s.v[:, 0] > HEAD
        for j, l in enumerate(L['layers']):
            less = max(l.points-1, 2)
            for name, on, l_, points in (('long', long & ~tail, l, l.points), ('tail', long & tail, l.but(20, **TAIL), l.points), ('short', ~long & ~head, l, less), ('head', ~long & head, l.but(40, **FACE), less)):
                self.layer(f'{name}{j}', l_, ok*on, points, loose=j > 0)
        for name, (many, points) in L['strands'].items():
            self.single(name, many, points)
        if L.get('fringe'):
            self.fringe(L['fringe'])
        if L.get('sheets'):
            self.sheets()
        if level < 2:
            self.whiskers(6-2*level)
        self.count = {**{k: 2*len(a.p)*(a.p.shape[1]-1) for k, a in self.strips.items()}, **{f'single {k}': len(a.p)*(2*a.p.shape[1]-3) for k, a in self.strands.items()}}

    def scatter(self, area, ok, r):
        """Places on the skin, evenly, about one for every `area` cm2, where `ok`."""
        s = self.s; q = s.q
        rate = (5*ok/area)[q].mean(1)*s.area*(s.bare[q].mean(1) < .4)*(s.beyond[q].min(1) > 0)
        f = np.repeat(np.arange(len(q)), r.poisson(rate)); a, b = r.random((2, len(f)))
        i = r.permutation(len(f))
        root = fur.Roots(q[f][i], np.stack([(1-b)*(1-a), (1-b)*a, b*a, b*(1-a)], 1)[i], s)
        free = np.ones(len(f), bool); taken = []
        for j, near in enumerate(cKDTree(root.key()).query_ball_point(root.key(), .70*np.sqrt(root.at(area)), workers=6)):
            if free[j]:                                 # the first one stays; those too near to it go
                taken.append(j); free[near] = False
        return fur.Roots(root.c[taken], root.w[taken], s)

    def rings(self, line):
        """Colour at places on the ringed tail. There it goes by the place along the tail, not by the hair: one hair may run from a dark ring into a pale one."""
        i = self.ring[0].query(line.reshape(-1, 3), k=16, workers=6)[1]
        c = pale(np.exp(np.log(self.ring[1][i]+.004).mean(1))-.004); y = np.maximum(c@np.array([.21, .72, .07]), .004)[:, None]
        return (c*np.clip((y/.15)**.45, .7, 1.35)).reshape(line.shape)               # the mean over neighbours takes contrast from the rings; this gives it back

    def above(self, line, root, least=.004):
        """Short hairs and cards lie on the lifted skin, not half in it: there they would show as broken lines."""
        long = root.at(self.coat.length); short = np.clip((1.25-long)/.5, 0, 1)[:, None]
        want = root.at(self.deep)[:, None]+np.linspace(least, .045, line.shape[1])*np.clip(long/.5, .3, 1)[:, None]
        return line+root.n[:, None]*(np.maximum(want-((line-root.foot[:, None])*root.n[:, None]).sum(-1), 0)*short)[..., None]

    def risen(self, line, root, r):
        """Cards that would begin below the lifted skin begin on it."""
        long = np.clip(root.at(self.coat.length)/.8, .2, 1); tail = np.clip((root.at(self.tail)-.2)/.2, 0, 1)
        want = root.at(self.deep)[:, None]+(self.L['rise']*root.at(self.coat.depth)*r.uniform(.25, 1, len(line))*long*(1+BLACK*root.at(self.black)))[:, None]*np.linspace(0, 1, line.shape[1])**1.2
        now = ((line-root.foot[:, None])*root.n[:, None]).sum(-1); add = np.maximum(want-now, 0)
        add[:, 0] = (1-tail)*add[:, 0]+tail*(root.at(self.deep)-SINK-now[:, 0])
        return line+root.n[:, None]*add[..., None]

    def layer(self, name, l, ok, points, loose=False):
        s, coat = self.s, self.coat
        r = np.random.default_rng(l.seed)
        if not ok.any():
            return
        wide = l.wide*np.clip(s.size, .07, 1.25)**.85*(1-l.slim*self.tail)*np.where(s.v[:, 0] > HEAD, .66, 1)       # finer on the head
        root = self.scatter(np.maximum(.8*wide*l.long*np.clip(s.size, .05, 2)/l.over/self.more, .030), ok, r)
        n = len(root); g = lambda: r.normal(size=n)
        tail, wide = np.clip(root.at(self.tail), 0, 1), root.at(wide)
        long = l.long*root.size*np.exp(.10*g())
        high = np.minimum(l.high*fur.STYLE['layers']['guard'].depth/fur.DEEP*root.depth*(1+.22*tail)*np.exp(l.lift*g()*root.at(s.ragged)), .8*long)
        steady = root.at(s.calm)
        line, _, up = fur.curves(self.paths, root, long, high, steady*np.radians(8)*g(), steady*np.radians(9)*g(), 13)
        at = np.linspace(.10, 1, points); j = np.minimum((at*12).astype(int), 11); f = (at*12-j)[None, :, None]
        line, up = line[:, j]*(1-f)+line[:, j+1]*f, unit(up[:, j]*(1-f)+up[:, j+1]*f)
        along = unit(np.gradient(line, axis=1)); side = unit(np.cross(up, along))
        a = r.normal(0, l.roll, n)[:, None, None]
        side = side*np.cos(a)+np.cross(along, side)*np.sin(a)
        wide = (wide*np.exp(.12*g()))[:, None]*np.ones(points)
        line = self.above(line, root); line = self.risen(line, root, r) if 'rise' in self.L else line; flat = np.clip((1.25-root.at(coat.length))/.5, 0, 1)[:, None, None]; side = unit(side-flat*(side*root.n[:, None]).sum(-1, keepdims=True)*root.n[:, None])      # and both edges of them
        soft = self.kind[self.tree.query(np.c_[root.p, .8*root.n], k=24, workers=6)[1]].mean(1) > .5; soft = soft | (tail > .5)
        row = np.where(soft, SOFT, np.where(root.p[:, 0] > HEAD, CROWN, LOOSE if loose else BODY))
        col = np.where(row == SOFT, r.integers(0, SOFTS, n), np.where(row == CROWN, r.integers(0, 4, n)+4*loose, r.integers(0, COLS, n)))
        u = np.stack([col+.004, col+.996], 1)/COLS; other = r.random(n) < .5; u[other] = u[other][:, ::-1]; v = (row[:, None]+1-np.linspace(.002, .995, points)[None])/ROWS
        half = side*wide[..., None]/2
        normal = unit(.75*root.n[:, None]+.5*up)        # of the skin, not of the card: so the light runs softly over the body
        self.strips[name] = Strips(np.stack([line-half, line+half], 2), normal, np.stack([np.repeat(u[:, None], points, 1), np.repeat(v[..., None], 2, 2)], 3), None, root.c, root.w, TONE[row])

    def combed(self, line, root):
        """Hairs of the white of the ear that stand where its fur parts, laid down the way of the firm ones around."""
        much = root.at(self.parted); on = np.flatnonzero(much > .02)
        if len(on):
            d, i = self.lay[0].query(root.p[on], k=60, workers=6); way = (self.lay[1][i]*np.exp(-(d/.35)**2)[..., None]).sum(1); way = unit(way-(way*root.n[on]).sum(1)[:, None]*root.n[on]); way = unit(way+.25*np.random.default_rng(3).normal(size=way.shape))
            t = np.linspace(0, 1, line.shape[1])[None, :, None]; long = np.linalg.norm(np.diff(line[on], axis=1), axis=2).sum(1)[:, None, None]
            line[on] += much[on, None, None]*(line[on, :1]+long*(.94*t*way[:, None]+.34*t**.7*root.n[on][:, None])-line[on])
        return line

    def under(self, p, y):
        """How bright the hairs of the lock are. Below the hollow, on the side of the brown fur, it is dark: the few white ones there would shine out of the grey. On the outer side the lock goes on from the rim without a break."""
        m = y.mean(1); near = cKDTree(p[:, 0]).query(p[:, 0], k=int(34*THICK))[1]
        beside = m[near].mean(1); beside = beside[near].mean(1); dark = np.clip((.36-beside)/.20, 0, 1)*(m > .12); lift = np.clip((beside-.30)/.30, 0, 1)[:, None]
        over = np.clip((.45-self.rim.query(p)[0])/.25, 0, 1)*np.linspace(0, 1, p.shape[1])**2             # where a hair lies on the white rim it is as white as that, or the join would show as a grey band
        return np.maximum(np.maximum(y*(1-.7*dark)[:, None], lift*.85*beside[:, None]), .8*over)

    def whiskers(self, points):
        p, w, _, corner, share = self.hairs['whiskers']
        on = np.linalg.norm(p[:, -1]-p[:, 0], axis=1) > .7; n = on.sum()
        at = np.linspace(0, p.shape[1]-1, points).round().astype(int)
        line = p[on][:, at]; along = unit(np.gradient(line, axis=1)); half = unit(np.cross(along, [.8, 0, .6]))*np.maximum(5*w[on][:, at], .022)[..., None]/2
        normal = np.repeat(unit(line[:, -1]-line[:, 0]+[1, 0, 1])[:, None], points, 1)
        if self.L.get('white'):
            normal = np.broadcast_to(unit(np.array([.55, 0, .83])), normal.shape).copy()        # lit from above like the muzzle: by their own way those that hang would be dark strokes on it
        self.strips['whiskers'] = Strips(np.stack([line-half, line+half], 2), normal, np.broadcast_to(self.spot, (n, points, 2, 2)), np.full((n, points, 3), .85), corner[on], share[on], np.full(n, TONE[SOFT]), True)

    def single(self, name, many, points):
        """Hairs one by one, each a pointed strip of two or more triangles in its own colour: the outermost of the fur close by. The fewer there are, the wider."""
        s, coat = self.s, self.coat
        p, w, c, corner, share = self.hairs[name]; r = np.random.default_rng(7)
        k = p.shape[1]-1; n = min(many, len(p)); like = np.where(s.v[corner[:, 0], 0] > HEAD, 2.4, 1.); 
        beside = self.tree.query(np.c_[p[:, 0], .8*s.n[corner[:, 0]]], k=24, workers=6)[1]; edge = self.kind[beside].mean(1)*(name not in ('tufts', 'fans'))
        like *= 1+2.5*np.clip(4*edge*(1-edge), 0, 1)+1.5*edge*(like > 1)
        over = (c[:, k//2]@[.21, .72, .07] > .22)*np.clip(4*edge*(1-edge), 0, 1); like *= (1+7*over)*(1+.5*self.tail[corner[:, 0]])          # and most of all the white ones that run out over the red
        g = self.L.get('gather') if name not in ('tufts', 'fans') else None; W = self.L.get('white'); w_ = W if g else None
        if w_:
            light = c[:, k//2]@[.21, .72, .07]; pale_, ear, head = light > .22, coat.ear[corner[:, 0]] > .3, s.v[corner[:, 0], 0] > HEAD; rim, long_ = pale_ & ear, head & (coat.length[corner[:, 0]] > .7)
            like = like*np.where(rim, w_['rim'], 1)*(1+w_['cheek']*over*(~rim)); among = pale_[cKDTree(p[:, 0]).query(p[:, 0], k=12, workers=6)[1]].mean(1)
            like = np.where(ear & ~pale_ & (among > .5) | (light < .06) & (~ear & long_ & (among > .15) | (among > .9)), 0, like)          # no dark strokes among white hairs. None at all: a rare one would be made as wide as it is rare
        if g:                                           # nor single pale strokes in black fur: with its hairs of one length they lie open
            y_ = c[:, k//2]@[.21, .72, .07]; some = cKDTree(p[:, 0]).query(p[:, 0], k=24, workers=6)[1]; alone = (s.v[corner[:, 0], 0] < 48) & (self.black[corner].mean(1) > .5) & (y_ > .035) & ((y_ > .035)[some].mean(1) < .5); like = np.where(alone, 0, like)
        if name == 'under':                             # only the down of the ear's white: there the long hairs lie so flat that between them bare skin would show, as a smooth band round the hollow
            like = like*head*(coat.ear[corner[:, 0]] > .05)*(light > .12)
        if W and name == 'tufts':                       # nor blunt white ones: the few that begin apart from the others
            d = cKDTree(p[:, 1]).query(p[:, 1], k=30, workers=6)[0][:, -1]; like = np.where(d > np.quantile(d, .97), 0, like)
        more = 1+W['parted']*fur.Roots(corner, share, s).at(self.parted) if W and not name in ('tufts', 'fans') else np.ones(len(p)); like = like*more      # more hairs where the fur parts, and none of them thinner for it
        like /= like.mean()                       # more and finer ones on the head, and where white and red fur meet
        i = np.sort(r.choice(len(p), n, False, like/len(p)))
        at = np.linspace(0 if name in ('tufts', 'fans') else .15, 1, points)*k; j = np.minimum(at.astype(int), k-1); f = at-j
        mix = lambda a: a[i][:, j]*(1-f).reshape(1, -1, *[1]*(a.ndim-2))+a[i][:, j+1]*f.reshape(1, -1, *[1]*(a.ndim-2))
        own = name in ('tufts', 'fans'); root = fur.Roots(corner[i], share[i], s); line = mix(p)
        if g:
            B = self.L['black']; black = root.at(self.black)*np.clip((.035-mix(c)[:, points//2]@[.21, .72, .07]*self.thinned)/.02, 0, 1); b = black[:, None, None]
            line, lead, soft, lock = self.gathered(line, root, mix(c)[:, points//2]*self.thinned, g, r, black)
        if w_:
            on_rim, on_cheek = rim[i], (pale_ & ~rim & long_)[i]; both = on_rim | on_cheek; line[both] = plush(line[both], on_rim[both], np.clip(4*edge[i]*(1-edge[i]), 0, 1)[both], w_, r); line = self.combed(line, root)
        along = unit(np.gradient(line, axis=1))
        side = unit(np.cross(root.n[:, None], along)); a = r.normal(0, .5, n)[:, None, None]; side = side*np.cos(a)+np.cross(along, side)*np.sin(a)
        low = np.interp(line[:, 0, 2], (22.2, 24.2), (1. if W else .62, 1.5))              # the lock gets thinner downwards and runs out in a point
        if name == 'tufts':                             # hairs of one length would end in a straight line: the lower, the more they differ
            short, far = (np.interp(line[:, 0, 2], (22.2, 24.6), x) for x in (((.7, .88), (1.25, 1.05)) if W else ((.45, .85), (1.75, 1.05)))); ends = short+(far-short)*r.random(n)**1.6; q = np.linspace(0, 1, points)[None]*ends[:, None]*(points-1)
            low_ = np.minimum(q.astype(int), points-2); up = (q-low_)[..., None]; m = np.arange(n)[:, None]; line = line[m, low_]*(1-up)+line[m, low_+1]*up
        wide = 2*mix(w)*((.55 if self.L.get('sheets') else 1.)*low[:, None]*(len(p)/n)**.5 if name == 'tufts' else 1. if own else ((len(p)/n/like[i]*more[i])**STOUT*(1+.1*over[i])*np.where(s.v[corner[i, 0], 0] > HEAD, 1, 1.15))[:, None]); wide = np.maximum(wide, .55*wide.max(1, keepdims=True))*np.r_[.7 if W and name == 'tufts' else 1, np.ones(points-2), 0]
        if w_:
            wide = wide*np.where(on_rim, w_['thin'][0], np.where(on_cheek, w_['thin'][1], 1))[:, None]
        tail = np.clip(root.at(self.tail), 0, 1)
        tint = mix(c)*(1 if own else self.thinned); tint = pale(tint if own else warm(tint, tail))
        on = np.flatnonzero(tail > .5) if not own else []
        if len(on):                                     # few hairs keep the rings clear only if they too go by the place, not by the hair
            tint[on] = np.exp(.40*np.log(tint[on]+.004)+.60*np.log(warm(self.rings(line[on]), tail[on])+.004))-.004
        if own:                                         # white hairs in the open: light passes through them from hair to hair
            if name == 'tufts':
                y = self.under(line, tint@[.21, .72, .07])
                tint = (W['lock']*np.array([1., 1.015, 1.045]) if W else 1. if self.level else .74)*white_lock(y)*np.interp(np.linspace(0, 1, points), (0, .35, 1), (.66, .90, 1.06))[None, :, None]*np.exp(.13*r.normal(size=(n, 1, 1)))
            else:
                tint = .5*tint
        else:
            face = root.p[:, 0] > HEAD
            red = (np.clip((tint[..., :1]/np.maximum(tint[..., 2:], 1e-3)-1.6)/1.5, 0, 1)*np.clip((tint[..., :1]-.015)/.05, 0, 1)*(1-tail[:, None, None])).mean(1, keepdims=True)
            white = np.clip((tint@[.21, .72, .07]-.25)/.2, 0, 1).mean(1)[:, None, None]; tint = tint*(1-.12*white*(1-tail[:, None, None]))
            y = np.clip((tint@[.21, .72, .07])[..., None], .004, 1); among = np.clip(self.red[beside[i]].mean(1)*2-.6, 0, 1)[:, None, None]*(1-tail[:, None, None])
            tint = tint*(1+among*(np.clip((.10/y)**.55, 1, 3)-1))           # light shines through the dark hairs of red fur; here they would be black strokes
            body = np.array(RED[2 if g else 1])
            tint = tint*(1+red*(body+(np.array(RED[0])*np.interp(root.n[:, 2], *LIFT)[:, None, None]-body)*headed(root.p[:, 0])[:, None, None]-1))*(1+.5*np.clip(1.5-y/.03, 0, 1)*(1-among))      # and black fur is charcoal, not a hole
            calm = np.maximum(white, .75*tail[:, None, None]); tint = tint*(calm+(1-calm)*np.linspace(.86, 1.12, points)[:, None])       # white fur and the rings show few single hairs
            tint = tint*np.exp((.14-.06*white-.10*tail[:, None, None]+.04*red*face[:, None, None]-(b*(.14-B['one']) if g else 0))*r.normal(size=(n, 1, 1)))
            if g:                                       # on the tail the outermost hairs would be paler than the coat below them
                tint = tint*(1+tail[:, None, None]*np.clip((tint[..., :1]/np.maximum(tint[..., 2:], 1e-4)-1.4)/1.2, 0, 1)*(np.array(g['rings'])-1))
            if g:                                       # those of a lock share their colour; black fur is grey where light falls on it
                dark = np.clip(1.5-y/.03, 0, 1)*(1-among); one = np.unique(lead, return_inverse=True)[1]; x = np.log(np.maximum(tint, 1e-4)); up = np.linspace(0, 1, points)[None, :, None]
                mean = np.stack([np.bincount(one, x[:, j, k])/np.bincount(one) for j in range(points) for k in range(3)], 1).reshape(-1, points, 3); off = mean[one]-x; off = np.where(b > .5, np.minimum(off, .4), off)        # a black hair in a lock of pale ones, by the sole, stays black
                tint = np.exp(x+((g['blend']*soft)[:, None, None]*(1-b)+b*B['blend'])*off)
                lock = np.where(black > .5, np.clip(lock, -2, 1.3), lock); tint = tint*np.exp(lock[:, None, None]*(g['tone']+g['dark']*dark*(1-b)+b*(B['tone']*self.full(root))[:, None, None])*(.35+.65*up)*(1-.6*white))*(1+dark*((1-b)*g['coal']*np.array([.85, .95, 1.25])+b*np.array(B['coal'])))*(1-(g['deep']*(1-b)+b*B['deep'])*(1-up)*(1-.5*white))
            if w_:                                      # the cheeks lie in the shade of the head, and the stills show them brighter
                much = white*(face & ~on_rim)[:, None, None]*np.clip((root.at(coat.length)-.7)/.3, 0, 1)[:, None, None]; tint = tint*(1+(w_['glow'][1]-1)*much)*np.where(on_rim, w_['glow'][0], 1)[:, None, None]
                e = edge[i]; on = np.flatnonzero(face & ~on_rim & (coat.length[corner[i, 0]] > .7) & (coat.ear[corner[i, 0]] < .02) & (e > .02) & (e < .98)); x = np.log(np.maximum(tint[on], .004))          # where white frays into brown, or a hard line would stand there
                tint[on] = np.exp(x+w_['melt']*np.clip(4*e[on]*(1-e[on]), 0, 1)[:, None, None]**.5*(x[cKDTree(root.p[on]).query(root.p[on], k=14, workers=6)[1]].mean(1)-x))
            if name == 'under':
                hue, alike, deep = w_['down']; y = (tint@[.21, .72, .07])[..., None]; tint = y+hue*(tint-y); y = np.log(tint.mean((1, 2))); tint = tint*np.exp(alike*(y[cKDTree(root.p).query(root.p, k=20, workers=6)[1]].mean(1)-y))[:, None, None]*(1-deep*(1-np.linspace(0, 1, points)[None, :, None]))
            tint = shaded(tint, root.at(coat.length), headed(root.p[:, 0])*(root.at(coat.ear) < .02), root.n[:, 2])
            lit = red*np.where(face, 1.1*(r.random(n) < .6), 1.2*r.random(n)**.7)[:, None, None]*np.linspace(0, 1, points)[None, :, None]**1.5*(g['lit'] if g else .35)
            tint = tint*(1+lit*np.where(face[:, None, None], [.70, 1.05, 1.25], [.60, 1.10, 1.45]))         # pale tips: straw on the head, peach on the back
        face = unit(np.c_[np.full(n, .85), .40*np.sign(line[:, 0, 1]), np.full(n, .38)]) if name == 'tufts' else root.n          # the lock hangs free of the skin it grows on
        even = np.where(on_rim, w_['even'], 1)[:, None, None] if w_ else 1
        if g:
            even = even*(1-(1-B['even'])*b)
        normal = unit(.8*face[:, None]+even*(.10 if name == 'tufts' else .35)*np.cross(along, side)*np.sign((np.cross(along, side)*face[:, None]).sum(-1, keepdims=True))+even*(.04 if name == 'tufts' else .12)*r.normal(size=(n, 1, 3)))
        if not own:
            line = self.above(line, root)
        if w_:                                          # the rim is as thick as its fur stands high; its long hairs make the outline and keep off the hollow
            e = coat.skin.ear; front = unit(back(e.c+e.front)-back(e.c)); off = np.clip(1-(root.n*np.where(root.p[:, 1:2] > 0, [[1, 1, 1]], [[1, -1, 1]]))@front, 0, 1)
            off = w_['stand']*r.uniform(.2, 1, n) if name == 'under' else on_rim*off*w_['out']*r.uniform(.3, 1, n); line = line+root.n[:, None]*(off[:, None]*np.linspace(0, 1, points)**1.3)[..., None]
        most = wide.max(1); assert most.max() < 15*np.median(most), f'{name}: a hair {10*most.max():.1f} mm wide among hairs of {10*np.median(most):.1f}'
        half = side*wide[..., None]/2
        self.strands[name] = Strips(np.stack([line-half, line+half], 2), normal, None, expose(tint), corner[i], share[i], np.ones(n))

    def full(self, root):
        """How far black fur gathers, by its length: the short one of the legs would lie in scales."""
        return 1-self.L['black']['short']*(1-np.clip((root.at(self.coat.length)/1.6-.5)/.5, 0, 1))

    def gathered(self, line, root, tint, g, r, b):
        """The hairs `line` brought to the way of their neighbours, then together to the way of one of them. Also that one for each hair, how much this counts for it, and a number that its lock has in common. `b`: 1 for black hairs."""
        n, points = line.shape[:2]; y = np.maximum(tint@[.21, .72, .07], .002); size = np.clip(root.at(self.coat.length)/1.6, .35, 1.2); long = lambda a: np.linalg.norm(np.diff(a, axis=1), axis=2).sum(1)
        key = np.c_[root.p, .8*root.n, .10*np.clip(np.log(y), -5, 0), .10*np.log(np.maximum(tint[:, 0], .002)/np.maximum(tint[:, 2], .002))]          # hairs of one colour go together: borders stay where they are
        soft = (1-g['head']*headed(root.p[:, 0])-g['black']*np.clip((.035-y)/.02, 0, 1))*(1-g['white']*np.clip((y-.2)/.15, 0, 1))
        B = self.L['black']; calm, stray, low, high = ((1-b)*a+b*c for a, c in zip((g['calm']*soft, g['stray'], *g['pull']), (B['calm'], B['stray'], *np.array(B['pull'])[:, None]*self.full(root))))
        # Side by side first: to draw hairs that cross to one end only makes more of them cross.
        near = cKDTree(key).query(key, k=g['of'], workers=6)[1]; go = line-line[:, :1]; size_ = long(line); mean = np.zeros_like(go)
        for a in range(0, n, 20000):
            mean[a:a+20000] = (go[near[a:a+20000]]/np.maximum(size_[near[a:a+20000]], 1e-3)[..., None, None]).mean(1)
        mean = mean/np.maximum(long(mean), .3)[:, None, None]*size_[:, None, None]; line = line[:, :1]+go+(calm*(r.random(n) > stray))[:, None, None]*(mean-go)
        # Black ones are no longer than their neighbours, or they stand off the outline like bristles.
        size_ = long(line); want = np.minimum(size_, np.median(size_[near], 1)*r.uniform(*B['long'], n)); line = line[:, :1]+(line-line[:, :1])*(1+b*(want/np.maximum(size_, 1e-3)-1))[:, None, None]
        odds = size**-1*(1+b*(g['each']/B['each']-1)); lead = np.sort(r.choice(n, max(int(n/g['each']*odds.sum()/(size**-1).sum()), 1), False, odds/odds.sum())); i = lead[cKDTree(key[lead]).query(key, workers=6)[1]]; size_ = long(line)
        t = np.clip(size_/np.maximum(size_[i], 1e-3), 0, 1.15)[:, None]*np.linspace(0, 1, points)*(points-1); j = np.clip(t.astype(int), 0, points-2); f = (t-j)[..., None]; m = np.arange(n)[:, None]; way = line[i]; way = way[m, j]*(1-f)+way[m, j+1]*f
        much = (low+(high-low)*r.random(n))*(r.random(n) > stray)*(np.linalg.norm(line[:, 0]-line[i, 0], axis=1) < .45*np.maximum(size_, .3))
        return line+(much[:, None]*np.linspace(0, 1, points)[None]**(1.3-b*(1.3-B['close']))[:, None])[..., None]*(way-line), i, soft, r.normal(size=n)[i]

    def fringe(self, angles):
        """The fuzz along the rim of the ear: ribbons that follow the rim, at these angles round it (0 outwards, 90 the way the ear opens), each as high as the hairs there stand over the lifted skin. Their picture is
        drawn from those hairs."""
        s = self.s; ear = self.coat.skin.ear; r = np.random.default_rng(5); line = back(ear.p); far = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
        fine = np.linspace(0, far[-1], 160); line = np.stack([np.interp(fine, far, line[:, k]) for k in range(3)], 1); front = unit(back(ear.c+ear.front)-back(ear.c)); mid = back(ear.c)
        T = unit(np.gradient(line, axis=0)); O = unit(line-mid); F = np.cross(T, O); F = unit(F*np.sign(F@front)[:, None]); O = np.cross(F, T); O = unit(O*np.sign((O*(line-mid)).sum(1))[:, None])
        tree = cKDTree(line); left = s.v[:, 1] > 0
        def round_(p):
            d, i = tree.query(p); g = p-line[i]; return fine[i], np.arctan2((g*F[i]).sum(1), (g*O[i]).sum(1)), d
        skin = s.v+s.n*self.deep[:, None]; at, turn, d = round_(skin); on = left & (d < 1.3) & (self.coat.ear > .3) & (np.abs(at-far[-1]/2) < far[-1]/2-1e-6); at, turn, d, own = at[on], turn[on], d[on], np.flatnonzero(on)
        P, C, U, V = [], [], [], []
        hairs = [self.hairs[k] for k in ('guard', 'middle', 'under')]; H = []
        for p, w, c, corner, share in hairs:
            some = np.flatnonzero(left[corner[:, 0]] & (self.coat.ear[corner[:, 0]] > .3) & (tree.query(p[:, 0], workers=6)[0] < 1.1)); a, b, _ = round_(p[some, 0]); q = p[some][:, np.linspace(0, p.shape[1]-1, 6).round().astype(int)]
            root = (skin[corner[some]]*share[some][..., None]).sum(1); lum = pale(c[some][:, c.shape[1]//2])@[.21, .72, .07]; H.append((a, b, q, w[some].max(1), lum, root))
        a, b, q, w, lum, root = (np.concatenate(x) for x in zip(*H)); a = a+(r.random(len(a))-.5)*fine[1]; white = lum > .2
        every = a, b, white; a, b, q, w, lum, root = (x[white] for x in (a, b, q, w, lum, root)); to = q[:, -1]-root
        off = lambda x, y: (x-y+np.pi) % (2*np.pi)-np.pi
        n = max(int(round(far[-1]/.48)), 8); sta = np.linspace(.02, .98, n+1)*far[-1]; bands = []
        for j, deg in enumerate(angles):
            phi = np.radians(deg); points, corners, tall, ways = [], [], [], []
            for x in sta:
                k = np.exp(-.5*((at-x)/.22)**2-.5*(off(turn, phi)/.22)**2)+1e-12; i = min(int(np.searchsorted(fine, x)), 159)
                R = (k*d).sum()/k.sum(); v = line[i]+R*(np.cos(phi)*O[i]+np.sin(phi)*F[i]); corners.append(own[np.linalg.norm(skin[own]-v, axis=1).argmin()]); points.append(v)
                k = np.exp(-.5*((a-x)/.35)**2-.5*(off(b, phi)/.25)**2); some = k > .05
                k_ = np.exp(-.5*((every[0]-x)/.35)**2-.5*(off(every[1], phi)/.25)**2)
                if some.sum() < 12 or (k_*every[2]).sum() < .75*k_.sum():        # only where the fur is white all round
                    ways.append(np.full(3, np.nan)); tall.append(0.); continue
                way = unit((unit(to[some])*k[some][:, None]).sum(0)); high = to[some]@way; o = np.argsort(high); z = np.cumsum(k[some][o])/k[some].sum(); ways.append(way); tall.append(np.interp(.88, z, high[o]))
            points, ways, tall = np.array(points), np.array(ways), np.array(tall); there = np.isfinite(ways[:, 0]); far_ = np.arange(n+1)
            if there.sum() < 4:
                continue
            ways = np.stack([np.interp(far_, far_[there], ways[there, k]) for k in range(3)], 1); tall = np.interp(far_, far_[there], tall[there]); ways, tall = unit(gaussian_filter(ways, (1, 0))), gaussian_filter(tall, 1); bands.append((phi, points, ways, tall)); tall = tall*np.clip(distance_transform_edt(np.r_[True, there, True])[1:-1]/3, 0, 1)*np.clip(np.minimum(sta-.3, far[-1]-sta)/1.3, .12, 1)
            z = np.array([-.06, .5, 1.])[None, :, None]/ROOM; up_ = np.array([np.cos(phi)*O[i]+np.sin(phi)*F[i] for i in np.minimum(np.searchsorted(fine, sta), 159)]); stand = unit(ways+STAND*up_)        # drawn out from the skin more than the hairs lie, or a ribbon would show its face
            run = unit(np.gradient(points, axis=0)); stand = unit(stand-.75*(stand*run).sum(1)[:, None]*run)        # and hardly along the rim: where the hairs change their slant the picture would be torn wide
            tip = points[:, None]+stand[:, None]*tall[:, None, None]*z
            piece = j % BANDS; share = (np.arange(n+1)+2*j)/5; tile = np.abs((share+1) % 2-1)          # there and back over the picture, so that it goes on without a break; it turns where two pieces meet, or one hair would be drawn out over a whole piece
            up = (piece+1-(np.array([0., .5, 1.])*.92+.04))/BANDS
            good = (tall[:-1] > .05) & (tall[1:] > .05)
            P.append(np.stack([tip[:-1], tip[1:]], 2)[good]); C.append(np.array(corners)[np.arange(n)][good]); C[-1] = np.stack([C[-1], np.array(corners)[1:][good]], 1)
            U.append(np.stack([tile[:-1], tile[1:]], 1)[good]); V.append(np.repeat(up[None], good.sum(), 0))
        P, C, U, V = (np.concatenate(x) for x in (P, C, U, V)); mirror = cKDTree(s.v).query(s.v*[1, -1, 1], workers=6)[1]
        uv = np.stack([(SOFTS+(3+U*(WIDE-6))/WIDE)[:, None].repeat(3, 1)/COLS, ((SOFT+V)/ROWS)[..., None].repeat(2, 2)], -1); normal = unit(.6*s.n[C].mean(1)[:, None]+.6*unit(P[:, 2:].mean(2)-P[:, :1].mean(2)))*np.ones((1, 3, 1))
        many = len(P); corner = np.concatenate([np.c_[C, C], np.c_[mirror[C], mirror[C]]]); two = lambda x: np.concatenate([x, x]); m = np.array([1, -1, 1])
        self.strips['fringe'] = Strips(np.concatenate([P, P*m]), np.concatenate([normal, normal*m]), two(uv), None, corner, np.full((2*many, 4), .25), np.full(2*many, TONE[SOFT]))
        self.pictures[0] = self.fuzz(bands, sta, a, b, q, w, lum, root, off, r)

    def fuzz(self, bands, sta, a, b, q, w, lum, root, off, r):
        """The picture of the fringe: pieces of 2.4 cm of the rim, laid out straight, with the hairs that stand there."""
        finer_ = 6; tall = HIGH//BANDS; out = np.zeros((HIGH, WIDE, 4), 'f'); out[..., 1] = 1; out[..., 2] = .5; long = 2.4
        for piece in range(BANDS):
            phi, points, ways, high = bands[piece % len(bands)]; among = a[np.abs(off(b, phi)) < .30]; many = np.array([np.histogram(among, 8, (x, x+long))[0].min() for x in sta[:-5]]); x0 = sta[r.choice(np.flatnonzero(many > .8*many.max()))]; cover = Image.new('F', (WIDE*finer_, tall*finer_), 0.); others = [Image.new('F', cover.size, 0.) for _ in range(3)]; pens = [ImageDraw.Draw(i) for i in (cover, *others)]
            at = np.stack([np.interp(a, sta, ways[:, k]) for k in range(3)], 1); h = np.maximum(np.interp(a, sta, high), .05); along = np.stack([np.interp(a, sta, np.gradient(points[:, k], sta)) for k in range(3)], 1)
            swing = r.normal(0, .30, 97); some = np.flatnonzero((np.abs(off(b, phi)) < .20) & (a > x0-.4) & (a < x0+long+.4)); r.shuffle(some)
            for z, i in enumerate(some):
                g = q[i]-root[i]; y = g@at[i]/h[i]*r.uniform(.55, 1.12)*ROOM; x = (a[i]-x0+(g-np.outer(g@at[i], at[i]))@along[i])/long+(r.normal(0, .07)+swing[int(a[i]/.09) % 97]+r.normal(0, .05)*y)*y*h[i]/long; X, Y = x*WIDE*finer_, (1-(y*.92+.04))*tall*finer_; slant = np.sin(np.arctan2(np.gradient(x)*long, np.gradient(y)*h[i])+0.); tone = np.exp(.10*r.normal())
                for k in range(len(X)-1):
                    thick = max(1, int(round(2.6*w[i]*WIDE*finer_/long*(1-.6*(k/5)**2))))
                    for pen, v in zip(pens, (1., tone, slant[k], (y[k]+y[k+1])/2)):
                        pen.line([(X[k], Y[k]), (X[k+1], Y[k+1])], fill=float(v), width=thick)
            cover, *rest = (np.asarray(i, 'f') for i in (cover, *others)); small = lambda i: i.reshape(tall, finer_, WIDE, finer_).mean((1, 3)); c = small(cover); tone, slant, up = (small(v*cover)/np.maximum(c, 1e-3) for v in rest); c = 1-(1-c)**1.8             # two rows of hairs, one behind the other: from behind the rim is no veil
            near = tuple(distance_transform_edt(c < .03, return_distances=False, return_indices=True)); out[piece*tall:(piece+1)*tall] = np.dstack([tone[near], np.interp(up[near], (0, .5*ROOM, ROOM), (.80, .95, 1)), .5+.5*slant[near], c])
        return out

    def sheets(self):
        """The lock below the ear: its real hairs in three pictures on bent sheets. Seen from its front the whole lock, and before it the hairs of its outer side; and the whole lock seen from the side, or it would be a thin
        line there. The single hairs stand around them."""
        some = self.strands['tufts']; some.own = some.own*np.where(some.p[:, 0, 0, 2] > 24, .45, 1)[:, None, None]
        p, w, c, corner, share = self.hairs['tufts']; half = len(p)//2; left = slice(half) if p[:half, 0, 1].mean() > 0 else slice(half, None)
        p, w, c, corner, share = (a[left] for a in (p, w, c, corner, share)); y = self.under(p, pale(c)@np.array([.21, .72, .07])); s = self.s
        mirror = cKDTree(s.v).query(s.v[corner]*[1, -1, 1])[1]; mid = np.argmin(((p[:, 0]-p[:, 0].mean(0))**2).sum(1)); strips = []; self.pictures[1:] = []
        for face, parts in ((np.array([.85, .40, .38]), 2), (np.array([-.42, .88, .10]), 1)):
            face = unit(face); r = np.random.default_rng(3); n = len(p)
            # Along the hairs, across them, and towards the eye.
            down = unit((p[:, -1]-p[:, 0]).mean(0)); down = unit(down-(down@face)*face); across = np.cross(face, down); A, B, D = p@down, p@across, p@face
            at = np.c_[A.ravel(), B.ravel()]; low, high = at.min(0)-.05, at.max(0)+.05; size = high-low
            i = r.choice(len(at), 2500, False); smooth = RBFInterpolator(at[i], np.c_[D.ravel(), y.ravel()][i], smoothing=30., neighbors=80, kernel='linear')
            way, mean = np.moveaxis(smooth(at).reshape(A.shape+(2,)), -1, 0); out = (D-way).mean(1)
            # The sheets, nowhere below the skin.
            X, Y = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 7)); grid = low+np.stack([X, Y], -1)*size; flat = grid.reshape(-1, 2); d, tone = smooth(flat).T
            skin = (s.v+s.n*self.deep[:, None])[(s.v[:, 1] > 0) & (s.n@face > -.5)]; skin = np.c_[skin@down, skin@across, skin@face]
            skin = skin[((skin[:, :2] > low-.5) & (skin[:, :2] < high+.5)).all(1) & (np.abs(skin[:, 2]-np.median(D)) < 4)]
            near = (np.linalg.norm(skin[None, :, :2]-flat[:, None], axis=2) < .5) & (skin[None, :, 2] < d[:, None]+2.5)
            top = np.where(near.any(1), np.max(np.where(near, skin[None, :, 2], -99), 1)+.12, d); up = np.clip(top-d, 0, .55).reshape(X.shape); d = d.reshape(X.shape)+np.maximum(up, gaussian_filter(maximum_filter(up, 3), .7))
            turn = size[1] > size[0]; order = np.argsort(D.mean(1)+.02*r.normal(size=n)); colour = expose(white_lock(np.clip(tone, .02, .95).reshape(X.shape)))
            for front, part in ((0., order), (max(np.quantile(out, .8), .10), order[out[order] > np.quantile(out, .62)]))[:parts]:
                k = len(self.pictures); self.pictures.append(self.drawn(part, A, B, w, y, mean, low, size, turn, face, (down, across, D), r, parts == 1))
                q = grid[..., :1]*down+grid[..., 1:]*across+(d+front)[..., None]*face; m = np.cross(np.gradient(q, axis=1), np.gradient(q, axis=0)); m = unit(m*np.sign((m*face).sum(-1, keepdims=True)))
                m = unit(.6*m+.6*face+.55*(2*Y-1)[..., None]*across); u, v = ((3+a*(b-6))/b for a, b in zip((X, Y) if turn else (Y, X), (WIDE, HIGH))); uv = np.stack([(SOFTS+k+u)/COLS, (SOFT+v)/ROWS], -1)
                for side, root in ((1, corner[mid]), (-1, mirror[mid])):
                    to = np.array([1, side, 1]); strips.append((np.stack([q[:-1], q[1:]], 2)*to, (m[:-1]+m[1:])/2*to, np.stack([uv[:-1], uv[1:]], 2), (colour[:-1]+colour[1:])/2, np.repeat(root[None], len(q)-1, 0), np.repeat(share[mid][None], len(q)-1, 0)))
        a = [np.concatenate(x) for x in zip(*strips)]; self.strips['sheets'] = Strips(a[0], unit(a[1]), *a[2:], np.full(len(a[0]), TONE[SOFT]))

    def drawn(self, part, A, B, w, y, mean, low, size, turn, face, way, r, side):
        """The hairs `part` of the lock as a picture like those of tufts(). It fades where the lock comes out from under the rim of the ear, and grows thin at its edges and towards its point."""
        dice, finer_ = np.random.default_rng(8), 6; wide, high = WIDE*finer_, HIGH*finer_; edge = 3*finer_
        a, b = (A-low[0])/size[0], (B-low[1])/size[1]; X, Y = (edge+k*(m-2*edge) for k, m in zip((a, b) if turn else (b, a), (wide, high))); px = np.sqrt(wide*high/np.prod(size)); K = A.shape[1]-1
        lum = lambda v: white_lock(v)@np.array([.21, .72, .07]); tone = (lum(y)/np.maximum(lum(np.clip(mean, .02, .95)), .02))**.8*np.exp(.09*r.normal(size=(len(A), 1))); slant = np.sin(np.arctan2(np.gradient(B, axis=1), np.gradient(A, axis=1)))
        pictures = [Image.new('F', (wide, high), 0.) for _ in range(5)]; pens = [ImageDraw.Draw(a) for a in pictures]
        down, across, D = way; Z = A*down[2]+B*across[2]+D*face[2]; begin = np.clip((25.5-1.3*dice.random((len(A), 1))-Z)/1.3, 0, 1)         # they come out from under the rim gently, one sooner than the other
        keep = .25+.75*dice.random(len(A)); near_ = cKDTree(np.c_[A.ravel(), B.ravel()]); r_ = near_.query(np.c_[A.ravel(), B.ravel()], k=min(700, A.size-1), workers=4)[0][:, -1]; lone = np.interp(r_/np.quantile(r_, .2), (1.8, 4.5), (0, 1)).reshape(A.shape)*np.clip((Z-21.8)/1.5, 0, 1)         # towards the edges of the lock hairs drop out one by one, but not at its point
        for z, i in enumerate(part):
            for j in range(K):
                if lone[i, j] > keep[i]:
                    continue
                thick = 3*w[i, j]*px*(1-.6*(j/K)**2)
                if thick < 1 and dice.random() > thick:
                    continue
                for pen, v in zip(pens, (1., tone[i, j], slant[i, j], z/len(part), begin[i, j])):
                    pen.line([(X[i, j], Y[i, j]), (X[i, j+1], Y[i, j+1])], fill=float(v), width=max(1, int(round(thick))))
        cover, *rest = (np.asarray(a, 'f') for a in pictures); small = lambda a: a.reshape(HIGH, finer_, WIDE, finer_).mean((1, 3)); a = small(cover)
        tone, slant, rank, begin = (small(v*cover)/np.maximum(a, 1e-3) for v in rest); over = sum(np.maximum(gaussian_filter(rank*a, g)/(gaussian_filter(a, g)+1e-3)-rank, 0) for g in (2., 6.)); near = tuple(distance_transform_edt(a < .03, return_distances=False, return_indices=True))
        thick = np.clip((gaussian_filter(a, 11.)-.22)/.55, 0, 1); dim = np.exp(-.26*np.clip(over-.12, 0, .9))*(.72+.28*thick)
        rows, cols = ((np.arange(m)*finer_-edge)/(m*finer_-2*edge)*size[k]+low[k] for m, k in ((HIGH, int(turn)), (WIDE, int(not turn)))); rows, cols = rows[:, None], cols[None]
        z = (cols*down[2]+rows*across[2] if turn else rows*down[2]+cols*across[2])+np.median(D)*face[2]
        a = a*np.maximum(.35+.65*thick**1.2, .85*np.clip((22.2-z)/1.5, 0, 1)*(.2 if self.L.get('white') else 1))
        a = a*np.clip(1.15*gaussian_filter(begin, 1.), 0, 1)
        if side:                                        # seen from the front this one is a narrow strip: its ends would stand out as teeth, the single hairs make the point instead
            lo, up, hi = np.quantile(Z, (.02, .22, .97)); a = a*np.clip((z-lo)/(up-lo), 0, 1)*np.clip((hi-z)/.8, 0, 1)
        return np.dstack([np.clip(1.12*tone[near]*dim, 0, 1.3), np.exp(-1.1*over)[near], .5+.2*slant[near], a])

    def light(self, place, picture, depth):
        """Fills in what the material needs at every point: the place on the picture of the coat, the way of the hair, how much hair lies around, and the colour for engines without the material."""
        all_ = [*self.strips.values(), *self.strands.values()]
        mid = [(a.p.mean(2)+.05*a.n).reshape(-1, 3) for a in all_]; at = np.concatenate(mid); sh = depth(at)
        sh = .25*sh+.75*sh[cKDTree(at).query(at, k=20, workers=6)[1]].mean(1)          # between one card and the next the depth goes over softly; the picture of the tufts brings the fine differences
        for a, sh in zip(all_, np.split(sh, np.cumsum([len(m) for m in mid])[:-1])):
            n, k = a.p.shape[:2]; a.sh = sh.reshape(n, k, 4); way = unit(np.gradient(a.p.mean(2), axis=1))*(not a.solid)
            if a is self.strips.get('fringe'):          # its hairs have the colour of the white rim around, not that of the black fur behind it; and not by its place on the picture, where cuts go across the rim
                on = np.flatnonzero(self.coat.ear > .3); uv = place(self.s.v[on])[0]; i, j = ((x*len(picture)).astype(int).clip(0, len(picture)-1) for x in (1-uv[:, 1], uv[:, 0])); c = picture[i, j]; ok = c.min(1) > .33
                ends = a.p[:, 0].reshape(-1, 3); c = c[ok][cKDTree(self.s.v[on][ok]).query(ends, k=24)[1]].mean(1); a.own = np.minimum(np.array([1.25, 1.24, 1.22])*np.repeat(c.reshape(n, 1, 2, 3), k, 1), .94)
            if a.own is None:
                root = (self.s.v[a.corner]*a.share[..., None]).sum(1); near = np.maximum(np.clip(1.5*(self.tail[a.corner]*a.share).sum(1), 0, 1), FOLLOW[1]*np.clip((root[:, 0]-43)/3, 0, 1))
                go = a.p-root[:, None, None]; to = root[:, None, None]+go*(near+(1-near)*FOLLOW[0])[:, None, None, None]
                uv, under = place(to.reshape(-1, 3))[0].reshape(n, k, 2, 2), place(root)[0]
                lost = (np.linalg.norm(uv-under[:, None, None], axis=-1) > .035*np.linalg.norm(to-root[:, None, None], axis=-1)+.006).any((1, 2))
                for one, two in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:, :, :1], np.s_[:, :, 1:]), (np.s_[:, :-1, :1], np.s_[:, 1:, 1:])):       # between two corners the picture has to go on without a seam: halfway lies what belongs halfway
                    half = (to[one]+to[two])/2; off = np.linalg.norm(place(half.reshape(-1, 3))[0].reshape(half.shape[:-1]+(2,))-(uv[one]+uv[two])/2, axis=-1); lost |= (off > .004).any(tuple(range(1, off.ndim)))
                uv[lost] = under[lost][:, None, None]
                i, j = ((x*len(picture)).astype(int).clip(0, len(picture)-1) for x in (1-uv[..., 1], uv[..., 0])); c = picture[i, j]
                a.coat = np.stack([uv[..., 0], 1-uv[..., 1]], -1); much = shade(a.sh, c.mean(2))*a.tone[:, None]; mark = 0*much
            else:
                c = a.own if a.own.ndim == 4 else np.repeat(a.own[:, :, None], 2, 2); much = (np.ones((n, k)) if a.solid else shade(a.sh, c.mean(2)))*a.tone[:, None]; much = np.minimum(much, 1/np.maximum(c.max((2, 3)), .05)); mark = much/TONE.max(); a.coat = np.zeros((n, k, 2, 2))
            a.tint = c*much[..., None, None]; a.way = np.concatenate([way, mark[..., None]], -1)                  # where the fourth number is not 0, COLOR_0 divided by it is the colour itself
