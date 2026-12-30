"""The furred animal in its neutral stand. Usage: animal.py OUT VIEW [PIXELS_PER_CM] [SAMPLES]

VIEW is one of VIEWS (whole animal) or HEADS (close-up of the head), or AZIMUTH,ELEVATION[,X,Y,Z,WIDE,HIGH].
"""
import sys
import time
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import fur
from lips import taper
import mesh
import paint
import sheet as D
from coat import Map, far, outline, shadowed
from shape import A, H, M, SIZE, Skin, back, own, unit

FULL = 74               # pixels per centimetre at which every hair is grown
VIEWS = dict(side=(0, 4), front=(90, 5), back=(-90, 10), top=(0, 89.9), bottom=(0, -89.9), three=(52, 13), rear=(-45, 22), low=(55, -20))
HEADS = dict(face=(90, 0), profile=(0, 0), quarter=(50, 6), crown=(68, 38), nape=(-50, 25), chin=(72, -32), above=(90, 35))
FLIP = np.array([1., -1, 1])


def look(view, v):
    """Camera: right, up, towards the camera, centre, width and height in centimetres."""
    if view in HEADS or view in VIEWS:
        az, el = np.radians({**HEADS, **VIEWS}[view])
    else:
        n = [float(x) for x in view.split(',')]
        az, el = np.radians(n[:2])
    to = np.array([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)])
    right = np.array([-np.cos(az), np.sin(az), 0])
    up = np.cross(to, right)
    if view in HEADS:
        return right, up, to, np.array([48.3, 0, 21.6]), 23.5, 19.5
    if view not in VIEWS and len(n) > 5:
        return right, up, to, np.array(n[2:5]), n[5], n[6]
    lo, hi = (np.array([f(v@a) for a in (right, up)]) for f in (np.min, np.max))
    mid, size = (lo+hi)/2, hi-lo+6.5
    return right, up, to, mid[0]*right+mid[1]*up+v.mean(0)@to*to, size[0], size[1]


# ---------------------------------------------------------------- hair that is not part of the coat
def whiskers(skin, v, rng):
    """Long white hairs. On each side of the muzzle they stand in rows, short in front and long behind; those of a row run nearly side by side, outwards and back, and all
    hang down in one kind of arc, the lower rows more steeply. A few more stand over each eye and on the chin."""
    h = own(v)
    i = np.flatnonzero((h[:, 0] > 9) & (h[:, 1] >= 0))
    tree, out, t = cKDTree(h[i]), [], np.linspace(0, 1, 20)[:, None]

    def hair(at, go, long, bend, thick):
        p = h[i[tree.query(at)[1]]]
        go = unit(np.array(go, float))
        return (p-.05*go+long*(t*go+t*t*np.array(bend)+t**3*rng.normal(0, .025, 3))), thick
    for s in (1, -1):
        for row, many in enumerate((3, 4, 4, 3)):
            for k in range(many):
                b = np.clip((k+.5+.35*(row % 2))/(many+.2)+rng.normal(0, .035), 0, 1)
                go = [.05-.55*b+rng.normal(0, .03), 1., .16-.17*row-.10*b+rng.normal(0, .025)]
                bend = [-.18-.16*b+rng.normal(0, .02), -.10, -.23-.05*row+rng.normal(0, .025)]
                long = (1.9+3.7*b)*(.80, 1., 1., .78)[row]*np.exp(rng.normal(0, .07))
                q, w = hair([13.35-1.75*b, 1.25+.92*b, -6.62-.21*row], go, long, bend, .0086+.0046*b)
                out.append((q*[1, s, 1], w))
        for k in range(9):                             # short ones that hang over the edge of the upper lip
            b = rng.uniform(0, 1)
            q, w = hair([13.45-1.6*b, .55+1.55*b, -7.95+rng.normal(0, .08)], [.30-.3*b, .40+rng.normal(0, .15), -1.], rng.uniform(.22, .50), [-.25, 0, -.1], .0036)
            out.append((q*[1, s, 1], w))
        for k in range(3):
            q, w = hair([12.8-.35*k, .6+.35*k, -8.9], [.25, .5, -1.], .9+.2*k, [-.4, 0, 0], .0048)
            out.append((q*[1, s, 1], w))
    points = back(np.array([o[0] for o in out])).astype('f')
    radius = np.array([o[1] for o in out])[:, None]*np.interp(np.linspace(0, 1, 20), (0, .3, 1), (1.1, .75, .10))[None]
    return points, radius.astype('f'), np.full(points.shape, .95, 'f')


def bristles(skin, v, rng):
    """Short black bristles: a few in each white brow and in the short fur over the nose."""
    h = own(v)
    i = np.flatnonzero((h[:, 0] > 9) & (h[:, 1] >= -.5))
    tree, t = cKDTree(h[i]), np.linspace(0, 1, 10)[:, None]
    c = H['brow'].mean(0)
    out = []
    for k in range(13):                                  # most lie on the white and point up and out along it, four stand off, long and fine
        s = rng.uniform(0, .75)
        q = c+[.3, -.22+.40*s+rng.normal(0, .15), -.62+.95*s]
        p = h[i[tree.query(q)[1]]]
        free = k > 8
        go = unit(np.array([.75 if free else .34, .42+rng.normal(0, .16), 1.]))
        out.append(p+.10*np.array([1., 0, 0])+(rng.uniform(1.6, 2.3) if free else rng.uniform(.55, .95))*(t*go+t*t*np.array([-.55, rng.normal(.10, .12), -.05])))
    p = np.array(out)
    p = back(np.concatenate([p, p*FLIP])).astype('f')
    return p, np.broadcast_to(.0062*np.interp(t[:, 0], (0, .4, 1), (1, .8, .15)), p.shape[:2]).astype('f').copy(), np.full(p.shape, .006, 'f')


def lie(points, tree, v, n, lift):
    """Lifts hairs that would run through the skin so that they lie on it. `lift` is the least height along each hair."""
    q = points.reshape(-1, 3)
    near = tree.query(q, workers=8)[1]
    high = np.einsum('ij,ij->i', q-v[near], n[near]).reshape(points.shape[:2])
    up = np.maximum(lift-high, 0)
    return points+gaussian_filter(up[..., None]*n[near].reshape(points.shape), (0, 1.0, 0))


def tufts(skin, coat, v, n, share, rng):
    """The white lock below each ear, the lower wing of the butterfly: some two hundred thin locks of long hair. It belongs to the ear and moves with it. The locks are rooted on the skin in front of the ear,
    come out from under the brown fur and run across the lock, outwards and down by the angles of the sheet; their points make the outer edge of `ear_lock`.
    They are few enough that the dark fur behind shows between them, most of all towards the tip."""
    wisps, each, K = 230, int(np.ceil(40*share)), 20
    t = np.linspace(0, 1, K)
    drawn = H['ear_lock']
    edge = np.vstack([[drawn[0]+[0, .40, .62]], drawn[:7], drawn[7:10]])          # the outer edge from the lower arm down to the tip, then the lower edge back to the head
    edge[1:5, 1] += .16, .27, .24, .10                  # at the waist the hairs bridge the corner between the ear and the lock: the outline is hollow there, without a step
    inner = np.vstack([drawn[9:13], drawn[12]+[.12, -.36, .46], drawn[12]+[.2, -.9, .92]])       # the border with the brown fur, which runs on in the same bow to the lower edge of the ear
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge[:, 1:], axis=0), axis=1))]
    waist, tip_ = way[2], way[7]
    here = np.flatnonzero((np.linalg.norm(own(v)-[8.2, 5.5, -1.2], axis=1) < 5) & (coat.ear < .05))
    skin_, normal = own(v[here]), n[here]
    tree = cKDTree(skin_)
    face = cKDTree(skin_[:, [0, 2]])
    out = dict(line=[], radius=[], tint=[])
    # Where each lock ends: close together at the waist, fewer towards the tip and only a handful along the lower edge.
    u = np.concatenate([np.linspace(way[1], tip_, int(wisps*.80))+rng.normal(0, .06, int(wisps*.80)), rng.normal(waist, .42, int(wisps*.40)), way[1]+rng.uniform(0, .9, int(wisps*.12)), rng.uniform(tip_, way[-1], int(wisps*.08))])
    for i, s in enumerate(np.clip(u, 0, way[-1])):
        end = np.array([np.interp(s, way, edge[:, k]) for k in range(3)])
        down = np.clip((-end[2]-.9)/2., 0, 1)           # 0 at the waist, 1 at the tip
        a = np.radians(np.clip(D.fall(end[2]+A.HEAD[2])*np.interp(end[2], (-1., -.3), (1, .45))+rng.normal(0, 5+4*down), 4, 46))      # above the waist they run as level as those in the hollow
        go = np.array([-.10-.32*down+rng.normal(0, .10), np.cos(a), -np.sin(a)-.10*down])
        reach_ = rng.choice([0., 1.], p=[.62, .38])      # most end at the edge, the rest inside
        end = end-go*(reach_*rng.uniform(.25, 1.5)*(.6+.6*down))+go*(rng.gamma(1.6, .10+.13*down)-.08)*(1-reach_)
        end[0] += rng.normal(-.05, .20-.04*down)
        # Back along the hair to the skin: it leaves the head rather level and hangs more and more.
        line = end-np.linspace(0, 1, 60)[::-1, None]*5.*go
        back_ = np.linspace(5., 0, 60)[:, None]
        line[:, 2] -= .034*back_[:, 0]**2*(.4+.8*down)
        k = tree.query(line)[1]
        high = np.einsum('ij,ij->i', line-skin_[k], normal[k]*[1, 1, 1])
        foot = (skin_[k][:, 1] > 5.2)*(skin_[k][:, 2] > -1.5)*(line[:, 2] < .2)            # over the foot of the ear, which stands out a little, the hair is not cut off but lifted on to it
        inside = np.flatnonzero(high < np.where(foot, -.75, .05))
        first = inside[-1] if len(inside) else np.abs(high).argmin()
        # It comes to light at the border with the brown fur, a millimetre or two further out or in; what lies beyond is hidden and left out.
        # Over the foot of the ear its roots reach farther in, under the brown fur: they cover the flank of the foot, which comes to light when the ear turns.
        under = .75*np.clip((line[:, 2]+1.45)/.4, 0, 1)*np.clip((.25-line[:, 2])/.3, 0, 1)*rng.uniform(.4, 1)
        edge_ = np.interp(line[:, 2], inner[:, 2], inner[:, 1])+.12-rng.gamma(2., .06)-under
        front = np.interp(line[:, 2], inner[:, 2], inner[:, 0])+.12+rng.gamma(2., .06)+.4*under
        out_ = np.flatnonzero((line[:, 1] < edge_) | (line[:, 2] > .30+np.clip(end[2]+.3, 0, 1)) | (line[:, 0] > front))
        first = min(max(first, out_[-1] if len(out_) else 0), 52)
        c = line[first:]
        c = np.stack([np.interp(t*(len(c)-1), np.arange(len(c)), c[:, k]) for k in range(3)], 1)
        k = tree.query(c)[1]
        up = np.maximum(.10+.10*t-np.einsum('ij,ij->i', c-skin_[k], normal[k]), 0)*(skin_[k][:, 1] > 5.2)*(skin_[k][:, 2] > -1.5)
        c = c+gaussian_filter(up[:, None]*normal[k], (1.5, 0))
        c = c+np.outer(np.sin(np.pi*t*rng.uniform(.7, 1.3))*t, rng.normal(0, .10, 3)*[1, .5, 1])+np.outer(t**3, [0, 0, .10+rng.normal(0, .10)])
        long = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
        # A lock is a pointed brush: loose at the root, drawn together at the tip; a few hairs go their own way.
        many = max(2, int(rng.uniform(.6, 1.35)*each*(1-.35*down)))
        size = np.clip(rng.beta(4, 1.3, many)*1.06, .35, 1.05)
        p = np.stack([np.stack([np.interp(z*t*(K-1), np.arange(K), c[:, k], right=c[-1, k]) for k in range(3)], 1) for z in size])
        wide = np.interp(t, (0, .5, 1), (.13, .10, .03))[None]*np.ones((many, 1))
        free = rng.random(many) < .16
        wide[free] = .10+.16*t
        s1, s2 = np.clip(rng.normal(size=(2, many, 1)), -2, 2)
        side = np.array([0, np.sin(a), np.cos(a)])
        p += (s1*wide)[..., None]*side+(.8*s2*wide)[..., None]*np.array([1., 0, 0])
        tone = np.exp(rng.normal(0, .10)+rng.normal(0, .10, many))
        tan = np.clip(rng.normal(.10+.10*down, .22), 0, .8)*rng.uniform(.3, 1, many)
        k = np.clip((t*long-.15)/.55, 0, 1)[None, :, None]             # brown where it comes out of the brown fur
        tint = (fur.linear([214, 176, 134])*(1-tan[:, None])+fur.linear([160, 96, 56])*tan[:, None])[:, None]*(1-k)+(fur.linear([252, 247, 235])*(1-.45*tan[:, None])+fur.linear([206, 160, 116])*.45*tan[:, None])[:, None]*k
        # High on its inner side the lock is still in the dark of the ear, with a few pale hairs across it.
        dark = np.clip(1.6*shadowed(p[:, K//4])-rng.uniform(0, .6, many), 0, 1)[:, None, None]*(1-np.clip((p[..., 1]-6.15)/.5, 0, 1))[..., None]          # pale again where it crosses the rim
        tint = tint*(1-dark)+dark*(fur.linear([36, 31, 29])*(1-k)+fur.linear([98, 89, 81])*k)
        out['line'].append(p); out['tint'].append(np.clip(tint*tone[:, None, None], 0, .98))
        out['radius'].append(.0044*share**-.5*np.exp(.18*rng.normal(size=many))[:, None]*np.interp(t, (0, .55, 1), (.9, 1, .18))[None])
    line, radius, tint = back(np.concatenate(out['line'])), np.concatenate(out['radius']), np.concatenate(out['tint'])
    return np.concatenate([line, line*FLIP]).astype('f'), np.concatenate([radius, radius]).astype('f'), np.concatenate([tint, tint]).astype('f')


def fans(skin, share, rng):
    """A few thin pale wisps that cross the dark hollow of each ear from the side of the crown: nearly level and side by side, their tips a little lower, as Beiguo's."""
    E, K = skin.ear, 14
    t, out, tone, many = np.linspace(0, 1, K), [], [], int(8*share)+2
    p = E.p
    for _ in range(24):
        u = rng.beta(1., 2.6)
        root = p[0]+(p[-1]-p[0])*u+E.front*rng.uniform(-.25, .12)-[0, 0, rng.uniform(.0, .15)]
        a = np.radians(rng.normal(np.interp(u, (0, .35, 1), (18, 12, 4)), 5))
        go = unit(np.cos(a)*E.m[1]*rng.choice([1, .6])+np.sin(a)*E.m[2]+.25*E.front)
        long = rng.uniform(.9, 2.3)*np.interp(u, (0, .5, 1), (1, .9, .6))
        line = root+long*(t[:, None]*go+(t**2)[:, None]*(-.25*E.front+rng.normal(-.28, .06)*E.m[2]))
        spread = np.interp(t, (0, .4, .85, 1), (.17, .20, .22, .24))[None, :, None]
        own_ = rng.uniform(.55, 1.05, many)
        at = np.clip(own_[:, None]*t[None], 0, 1)*(K-1)
        j = np.minimum(at.astype(int), K-2)
        out.append(line[j]+(at-j)[..., None]*(line[j+1]-line[j])+rng.normal(0, 1, (many, 1, 3))*spread)
        tone.append(np.exp(rng.normal(-.45, .25))*np.exp(.16*rng.normal(size=many)))
    points, tone = back(np.concatenate(out)), np.concatenate(tone)
    radius = .0023*share**-.6*np.exp(.15*rng.normal(size=len(points)))[:, None]*np.interp(t, (0, .6, 1), (.9, 1, .2))[None]
    k = np.clip(t*1.5, 0, 1)[None, :, None]
    tint = np.clip((fur.linear([70, 62, 57])*(1-k)+fur.linear([200, 191, 178])*k)*tone[:, None, None], 0, .98)
    return np.concatenate([points, points*FLIP]).astype('f'), np.concatenate([radius]*2).astype('f'), np.concatenate([tint]*2).astype('f')


# ---------------------------------------------------------------- hard parts
def claws(skin, around=18):
    """Curved horns, flat on their sides and sharp at the tip: name -> vertices, quads, colour, roughness."""
    out = {}
    for kind, paw in skin.paws.items():
        for d, (root, go, r) in enumerate(paw.claws):
            t = np.linspace(0, 1, 17)[:, None]
            up = np.array([0, 0, 1.])
            long = r*(1.75 if d == 0 else 1.5 if d == 4 else 1.3)*(1.12 if kind == 'fore' else 1.)          # those of the outer toes reach out of the fur as far as the others
            root = root-go*.30
            line = (1-t)**2*root+2*t*(1-t)*(root+go*(.95*long+.12)+up*.22)+t*t*(root+go*(long+.24)-up*(root[2]-.10))
            deep = (.215*r*(1-t[:, 0]**2.0)+.006)*np.sqrt(np.clip(1-(1-t[:, 0]/.2)**2*(t[:, 0] < .2), .01, 1))        # round at the root, should a clenched toe let it show
            along = unit(np.gradient(line, axis=0))
            side = unit(np.cross(up, go))
            a = np.linspace(0, 2*np.pi, around, endpoint=False)
            ring = np.cos(a)[None, :, None]*np.cross(along, side)[:, None]+.68*np.sin(a)[None, :, None]*side
            V = np.concatenate([np.repeat(line[:1, None], around, 1), line[:, None]+deep[:, None, None]*ring, np.repeat(line[-1:, None], around, 1)])
            m = len(V)
            i, j = np.meshgrid(np.arange(m-1), np.arange(around), indexing='ij')
            k = lambda i, j: i*around+j % around
            q = np.stack([k(i, j), k(i+1, j), k(i+1, j+1), k(i, j+1)], -1).reshape(-1, 4)
            s = np.repeat(np.clip((np.arange(m)-1)/(m-3), 0, 1), around)[:, None]
            tint = np.array([.30, .23, .16])+np.clip(s*1.6, 0, 1)*(np.array([.70, .60, .43])-[.30, .23, .16])
            for name, f in (('L', 1.), ('R', FLIP)):
                out[f'claw_{kind}{name}{d}'] = V.reshape(-1, 3)*f, q, tint, .34
    return out


def eyes(skin, gaze=(22., 1.)):
    """Centre, line of sight and radius of both eyeballs. `gaze` is outwards and up, degrees."""
    a, b = np.radians(gaze)
    d = np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])
    c = back(skin.eye.c)
    return [(c, d, skin.eye.BALL*SIZE), (c*FLIP, d*FLIP, skin.eye.BALL*SIZE)]


def dress(level=mesh.FINE, lean=False):
    """Body, coat and skin. `lean`: the bare animal, for audit.py and jointpage.py; everything with fur is built without it."""
    v, q = mesh.build(level, lean)
    n, f = mesh.normals(v, q)
    skin = Skin(lean)
    coat = Map(skin, v, n)
    v = back(taper(own(v), coat.up))
    n, f = mesh.normals(v, q)
    return skin, coat, fur.Skin(v, q, n, np.linalg.norm(f, axis=1)/2, coat), f


def hair(skin, coat, s, share, seen=None, seed=1):
    out = fur.grow(s, seed=seed, share=share, seen=seen)
    paint.over(s, out)
    # No hair of the lids or the brow lies across the eye.
    for k in list(out):
        p = out[k][0]
        root = own(p[:, 0])
        i = np.flatnonzero(np.linalg.norm(np.c_[root[:, 0], np.abs(root[:, 1]), root[:, 2]]-skin.eye.mid, axis=1) < 2.2)
        h = own(p[i].reshape(-1, 3))*1.
        h[:, 1] = np.abs(h[:, 1])
        over = (skin.eye.edge(h).reshape(len(i), -1) < -.035).any(1)
        if over.any():                                  # they shrink to a point
            p[i[over]] = p[i[over]][:, :1]
    out['tufts'] = tufts(skin, coat, s.v, s.n, share, np.random.default_rng(5))
    out['fans'] = fans(skin, share, np.random.default_rng(6))
    out['whiskers'] = whiskers(skin, s.v, np.random.default_rng(4))
    out['bristles'] = bristles(skin, s.v, np.random.default_rng(8))
    return out


def visible(s, f, cam):
    """Faces whose hair can reach the picture."""
    right, up, to, centre, wide, high, *_ = cam
    mid = s.v[s.q].mean(1)-centre
    margin = 1.2*s.length[s.q].mean(1)+1
    seen = (np.abs(mid@right) < wide/2+margin) & (np.abs(mid@up) < high/2+margin)
    return seen & (f@to > -.35*np.linalg.norm(f, axis=1))


def run(out, view, px=17., samples=96, clear=False):
    import studio
    t = time.time()
    say = lambda *a: print(*a, round(time.time()-t, 1), 's', flush=True)
    skin, coat, s, f = dress(mesh.FINE if px >= 30 else mesh.MIDDLE)
    say('skin', len(s.v), 'vertices')
    cam = look(view, s.v)
    share = float(np.clip(px/FULL, .16, 1))
    hairs = hair(skin, coat, s, share, visible(s, f, cam))
    say('hairs', {k: len(h[0]) for k, h in hairs.items()})
    studio.picture(s, coat, hairs, claws(skin), eyes(skin), cam, out, px, samples, 0. if cam[2][2] > -.02 else None, clear)
    say('done')


if __name__ == '__main__':
    a = sys.argv
    run(a[1], a[2], float(a[3]) if len(a) > 3 else 17., int(a[4]) if len(a) > 4 else 96)
