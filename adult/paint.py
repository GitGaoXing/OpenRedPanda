"""The painted layer: a picture over the pattern that coat.py works out. Usage: paint.py [test]

pattern/layer.png is a transparent picture of 4096 by 4096 pixels. Where something is painted on it, the hair takes that colour; where it is transparent, not one hair changes.
A colour stands where it is seen: hair lies backwards, so what one sees at a place is the outer half of hairs whose roots lie up to three centimetres in front of it. Each hair
looks up the place that its outer half covers.

`paint.py` writes to out/pattern/: base.png (the pattern without the layer, to paint over), guide.png (outlines and names of the pieces) and whole.jpg (base and layer together, the
texture of the .glb). `paint.py test` writes a test picture there: numbered squares, to see that nothing lies mirrored or shifted.
"""
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
import fur
import unwrap
from coat import SHADES_SKIN

HERE = Path(__file__).resolve().parent
LAYER = Path(os.environ.get('LAYER', HERE/'pattern'/'layer.png'))      # another picture for a trial: LAYER=/path/to/it.png in front of the command
OUT = HERE/'out'/'pattern'
FUR = 'guard', 'lone', 'middle', 'under'                # the layers of the coat; whiskers, the lock below the ear and the hairs across its hollow keep their colours
SEEN = .5, 1.                                           # the part of a hair, from root to tip, that is seen
REACH = 5.                                              # centimetres: no hair is seen farther than this from its root
N = unwrap.WIDE


def srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c < .0031308, 12.92*c, 1.055*c**(1/2.4)-.055)*255


# ---------------------------------------------------------------- the picture and the skin
def atlas():
    """For every pixel that lies on the skin: (row, column), face of the net of level 1 and the place in it (0 to 1 along its first and its last edge). Rows run downwards."""
    uv = np.load(unwrap.MAP)['uv'].astype(float)*N
    h = len(uv)//2; uv[h:] = uv[h:, ::-1]
    uv = np.stack([uv[..., 0]-.5, N-uv[..., 1]-.5], 2)
    out = []
    lo, hi = np.ceil(uv.min(1)-1e-6).astype(int), np.floor(uv.max(1)+1e-6).astype(int)
    for f in range(len(uv)):
        x, y = np.meshgrid(np.arange(lo[f, 0], hi[f, 0]+1), np.arange(lo[f, 1], hi[f, 1]+1))
        x, y = x.ravel(), y.ravel()
        a, b, c, d = uv[f]; e = a-b+c-d
        s = t = np.full(len(x), .5)
        for _ in range(5):
            r = a+np.outer(s, b-a)+np.outer(t, d-a)+np.outer(s*t, e)-np.c_[x, y]
            u, w = b-a+np.outer(t, e), d-a+np.outer(s, e)
            m = u[:, 0]*w[:, 1]-u[:, 1]*w[:, 0]
            s, t = np.clip(s-(r[:, 0]*w[:, 1]-r[:, 1]*w[:, 0])/m, -.5, 1.5), np.clip(t-(u[:, 0]*r[:, 1]-u[:, 1]*r[:, 0])/m, -.5, 1.5)
        k = (s > -1e-3) & (s < 1.001) & (t > -1e-3) & (t < 1.001)
        out.append(np.c_[y[k], x[k], np.full(k.sum(), f), s[k], t[k]])
    out = np.concatenate(out)
    pix = out[:, :2].astype(int); face = out[:, 2].astype(int); st = np.clip(out[:, 3:], 0, 1)
    _, one = np.unique(pix[:, 0]*N+pix[:, 1], return_index=True)
    return pix[one], face[one], st[one]


def spread(value, q, face, st):
    """Values at the points of a net of any level (faces `q`), read at places of the net of level 1."""
    h = len(q)//2
    q = np.vstack([q[:h], q[h:, ::-1]])
    m = len(np.load(unwrap.MAP)['uv'])//2
    right, i = face >= m, face % m; s, t = st.T
    while m < h:                                        # from a face into that of the four in it that holds the place
        k = np.where(t < .5, np.where(s < .5, 0, 1), np.where(s < .5, 3, 2))
        a, b = np.choose(k, (s, t, 1-s, 1-t)), np.choose(k, (t, 1-s, 1-t, s))
        i, s, t, m = i+k*m, 2*a, 2*b, 4*m
    c = q[i+right*h]
    w = np.stack([(1-s)*(1-t), s*(1-t), s*t, (1-s)*t], 1)
    return sum(w[:, j, None]*value[c[:, j]] for j in range(4))


class Place:
    """Finds the place on the picture for points on or above the skin."""
    def __init__(self, v, q):
        self.p, self.uv = v[q], unwrap.places(q)
        self.c = self.p.mean(1)
        self.x, self.y = (self.p[:, 1]+self.p[:, 2]-self.p[:, 0]-self.p[:, 3])/2, (self.p[:, 2]+self.p[:, 3]-self.p[:, 0]-self.p[:, 1])/2
        self.tree = cKDTree(self.c)

    def __call__(self, p):
        """Returns the place on the picture and the point of the skin there."""
        best = np.full(len(p), np.inf); uv, on = np.zeros((len(p), 2)), np.zeros((len(p), 3))
        _, near = self.tree.query(p, k=5, workers=8)
        for f in near.T:
            x, y, d = self.x[f], self.y[f], p-self.c[f]
            xx, yy, xy, dx, dy = ((a*b).sum(1) for a, b in ((x, x), (y, y), (x, y), (d, x), (d, y)))
            m = xx*yy-xy**2+1e-15
            s, t = np.clip((dx*yy-dy*xy)/m, -.5, .5)+.5, np.clip((dy*xx-dx*xy)/m, -.5, .5)+.5
            w = np.stack([(1-s)*(1-t), s*(1-t), s*t, (1-s)*t], 1)
            at = np.einsum('ij,ijk->ik', w, self.p[f]); far = ((p-at)**2).sum(1)
            k = far < best
            best[k], uv[k], on[k] = far[k], np.einsum('ij,ijk->ik', w[k], self.uv[f[k]]), at[k]
        return uv, on


class Layer:
    """What is painted, in linear light, carried on beyond the edges of the pieces so that a cut never shows."""
    def __init__(self, path):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        im = Image.open(path).convert('RGBA')
        assert im.width == im.height, f'{path} has to be square, as base.png is'
        a = np.asarray(im)
        self.any = bool(a[..., 3].any())
        if not self.any:
            return
        n = im.width
        pix, *_ = atlas()
        on = np.zeros((n, n), bool); on[tuple((pix*n//N).T)] = True
        a = a[tuple(distance_transform_edt(~on, return_distances=False, return_indices=True))]
        much = a[..., 3].astype('f')/255
        self.a = np.concatenate([fur.linear(a[..., :3]).astype('f')*much[..., None], much[..., None]], 2)

    def __call__(self, uv):
        """Colour and how much it covers."""
        n = len(self.a)
        at = np.stack([(1-uv[:, 1])*n-.5, uv[:, 0]*n-.5])
        x = np.stack([map_coordinates(self.a[..., k], at, order=1, mode='nearest') for k in range(4)], 1)
        return x[:, :3]/np.maximum(x[:, 3:], 1e-6), x[:, 3]


@lru_cache
def layer():
    """The painted layer, or none if nothing is painted."""
    L = Layer(LAYER) if LAYER.exists() else None
    return L if L and L.any else None


# ---------------------------------------------------------------- hair and skin take the colours
def seen(p):
    """The middle of the part of each hair that is seen."""
    k = p.shape[1]-1
    x = np.mean(SEEN)*k; j = int(x)
    return p[:, j]*(1-x+j)+p[:, min(j+1, k)]*(x-j)


# How brightness runs along a hair, and how bright the seen part of each layer is, by the light of the colour: read off the shades of fur.py. Coloured hair is dark at the root and lies
# over a dark undercoat, white and black hair hardly changes.
LIGHT = 0, .003, .025, .08, .25, .45, .55, .95
ALONG = {0: (1.4, 1.4, .18, .10, .08, .28, .65, .82), .33: (1.2, 1.2, .30, .30, .26, .47, .76, .90), .66: (.84, .84, .42, .50, .45, .66, .88, .97), 1: (1.8, 1.8, 2.5, 1.7, 2.2, 1.8, 1.35, 1.05)}
OVER = dict(guard=(1,)*8, lone=(1.35, 1.35, 1.65, 1.65, 1.7, 1.55, 1.4, 1.35), middle=(.93, .93, .52, .60, .52, .85, 1., 1.08), under=(1.6, 1.6, .37, .24, .25, .62, .86, .98))


def shares(c, points, name):
    """Brightness along a hair of a layer whose seen part shows the colour `c`."""
    light = c@np.array([.2126, .7152, .0722])
    at, s = np.array(list(ALONG)), np.linspace(0, 1, points)
    k = np.stack([np.interp(light, LIGHT, v) for v in ALONG.values()], 1)
    j = np.clip(np.searchsorted(at, s, 'right')-1, 0, len(at)-2); f = (s-at[j])/(at[j+1]-at[j])
    x = k[:, j]*(1-f)+k[:, j+1]*f
    return x/x[:, int(SEEN[0]*(points-1)):].mean(1)[:, None]*np.interp(light, LIGHT, OVER[name])[:, None]


def over(s, hairs, seed=21):
    """Gives the hairs (fur.grow) the painted colours."""
    L = layer()
    if L is None:
        return
    place = Place(s.v, s.q)
    painted = L(place.uv.mean(1))[1] > 0
    for k in range(4):
        painted |= L(place.uv[:, k])[1] > 0
    if not painted.any():
        return
    near = cKDTree(place.c[painted]).query(s.v, distance_upper_bound=REACH, workers=8)[0] < np.inf
    rng = np.random.default_rng(seed)
    for name in FUR:
        p, _, tint, c, _ = hairs[name]
        i = np.flatnonzero(near[c[:, 0]])
        colour, much = L(place(seen(p[i]))[0])
        k = much > 0; i, colour, much = i[k], colour[k], much[k]
        light = colour@np.array([.2126, .7152, .0722])
        tone = np.exp(rng.normal(size=len(i))*(.22-.12*np.clip(light/.5, 0, 1)))
        new = (colour*tone[:, None])[:, None]*shares(colour, tint.shape[1], name)[..., None]
        much = much[:, None, None]
        tint[i] = np.clip(tint[i]*(1-much)+new*much, .001, .985)


def ground(s, coat, painted=True):
    """Colour of the skin itself at every point: dark under dark fur, pale under white; bare on nose, lips and lids."""
    base = coat.colour@fur.linear(np.array(SHADES_SKIN))
    base = base+(np.array([.006, .005, .005])-base)*coat.dark[:, None]
    L = layer() if painted else None
    if L is None:
        return base
    place = Place(s.v, s.q)
    furry = furred(coat)[:, None]
    way = s.way/(np.linalg.norm(s.way, axis=1)[:, None]+1e-9)
    colour, much = L(place(s.v+(.62*s.length)[:, None]*way*furry)[0])
    light = colour@np.array([.2126, .7152, .0722])
    below = np.interp(light, (0, .1, .5, 1), (.9, .3, .7, .9))[:, None]
    return base+(colour*(1-furry+furry*below)-base)*much[:, None]


def furred(coat):
    """0 where the skin is bare, 1 where hair grows."""
    return np.clip((coat.pad-.03)/.05, 0, 1)*(1-coat.wet)*(coat.beyond > 0)*(coat.bare < .4)


# ---------------------------------------------------------------- the pattern as a picture
def cover(s, coat, hairs):
    """Colour that is seen at every point of the skin without the layer: the mean of the outer halves of the hairs that lie over it, or the bare skin."""
    place = Place(s.v, s.q)
    p, c = (np.concatenate(x) for x in zip(*((seen(hairs[k][0]), hairs[k][2][:, int(SEEN[0]*(hairs[k][2].shape[1]-1)):].mean(1)) for k in ('guard', 'lone'))))
    on = place(p)[1]
    gap, i = cKDTree(on).query(s.v, k=24, workers=8)
    much = np.clip((.45-gap[:, 5])/.25, 0, 1)*furred(coat)
    # The mean of the logarithms: a few dark hairs dim the pale ones around them (web.Web.among), and single white hairs among black ones do not show as grey spots.
    c = np.exp(np.log(c[i]+.004).mean(1))-.004
    base = ground(s, coat, False)
    return base+(c-base)*much[:, None]


def picture(value, q, where):
    """Writes values at the points of a net onto the picture, and carries them on beyond the edges of the pieces. Returns 0 to 255, and which pixels lie on the skin."""
    pix, face, st = where
    out, on = np.zeros((N, N, 3), 'f'), np.zeros((N, N), bool)
    for a in range(0, len(pix), 1000000):
        k = slice(a, a+1000000)
        out[tuple(pix[k].T)] = spread(value, q, face[k], st[k])
    on[tuple(pix.T)] = True
    far, i = distance_transform_edt(~on, return_indices=True)
    return srgb(out[tuple(i)]), far


NAMES = dict(head='头', trunk='背和两侧', tail='尾巴', earback='耳背', earin='耳朵里面', fore='前腿', hind='后腿', foresole='前脚底', hindsole='后脚底')


def names():
    """The pieces with their names and the middle of each, in pixels."""
    d = np.load(unwrap.MAP)
    uv, name = d['uv']*N, d['name']
    return {n: ((uv[name == n].reshape(-1, 2).min(0)+uv[name == n].reshape(-1, 2).max(0))/2*[1, -1]+[0, N], uv[name == n]) for n in dict.fromkeys(name.tolist())}


def font(size):
    from PIL import ImageFont
    for f in ('/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/Hiragino Sans GB.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
              f'{os.environ.get("WINDIR", "C:/Windows")}/Fonts/msyh.ttc'):
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


def guide(far):
    """Outlines and names, transparent, to lay over the picture while painting. Left and right are those of the animal."""
    from PIL import Image, ImageDraw
    a = np.zeros((N, N, 4), 'u1'); a[(far > 0) & (far <= 4)] = 0, 200, 230, 255
    im = Image.fromarray(a); d = ImageDraw.Draw(im)
    for n, ((x, y), _) in names().items():
        text = {'L': '左', 'R': '右'}.get(n[-1] if '.' in n else '', '')+NAMES[n.split('.')[0]]
        d.text((x, y), text, font=font(64), fill=(0, 200, 230, 255), stroke_width=5, stroke_fill=(255, 255, 255, 255), anchor='mm')
    return im


def test():
    """Numbered squares over the whole picture, each piece in colours of its own."""
    from PIL import Image, ImageDraw
    im = Image.new('RGBA', (N, N)); d = ImageDraw.Draw(im); size = 128
    for i in range(N//size):
        for j in range(N//size):
            c = [(214, 60, 50), (250, 240, 225), (40, 110, 190), (240, 190, 60)][(i+j) % 2+2*(i//4+j//4 & 1)]
            d.rectangle((j*size, i*size, (j+1)*size-1, (i+1)*size-1), fill=c)
            d.text(((j+.5)*size, (i+.5)*size), f'{chr(65+i % 26)}{j}', font=font(60), fill=(20, 20, 20) if sum(c) > 500 else (255, 255, 255), anchor='mm')
    return im


def write():
    """Writes the pictures to out/pattern/, and an empty layer if there is none. Returns the path of the whole texture."""
    import animal
    import mesh
    from PIL import Image
    OUT.mkdir(parents=True, exist_ok=True)
    _, coat, s, _ = animal.dress(mesh.MIDDLE)
    a, far = picture(cover(s, coat, fur.grow(s, share=.4)), s.q, atlas())
    a = np.round(a).astype('u1')
    Image.fromarray(np.where((far > 6)[..., None], np.array([128, 128, 128], 'u1'), a)).save(OUT/'base.png')
    L = layer()
    if L is not None:
        much = L.a[..., 3:]
        x = np.asarray(Image.fromarray(np.round(srgb(L.a[..., :3]/np.maximum(much, 1e-6))).astype('u1')).resize((N, N)))
        m = np.asarray(Image.fromarray(np.round(255*much[..., 0]).astype('u1')).resize((N, N)))[..., None]/255.
        a = np.round(srgb(fur.linear(a)*(1-m)+fur.linear(x)*m)).astype('u1')
    Image.fromarray(a).save(OUT/'whole.jpg', quality=93, subsampling=0)
    guide(far).save(OUT/'guide.png')
    if not LAYER.exists():
        Image.new('RGBA', (N, N)).save(LAYER, optimize=True)
    return OUT/'whole.jpg'


if __name__ == '__main__':
    t = time.time()
    if 'test' in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True); test().save(OUT/'test.png')
    else:
        write()
    print('written', OUT, round(time.time()-t, 1), 's')
