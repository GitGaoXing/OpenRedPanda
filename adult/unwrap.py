"""The skin cut open and laid flat, so that its pattern can be painted on a picture. Usage: unwrap.py

Writes pattern/map.npz: for every corner of every face of the net of level 1 its place on the picture, 0 to 1 from the lower left. The finer nets are contained in that one, so one map
serves them all. The map is made once and kept in git: it holds as long as the wiring of topo.py stays, whatever happens to the form; were it made anew, a painted picture would no
longer fit. The cuts run along rows and columns of the cage: middle of the belly, underside of the tail, inside of the legs, neck, rim of the ears, edge of the soles. The face is whole.
"""
import sys
import zlib
from itertools import permutations
from pathlib import Path
import numpy as np
import topo

HERE = Path(__file__).resolve().parent
MAP = HERE/'pattern'/'map.npz'
WIDE = 4096                                             # pixels of the picture
THROAT = 9                                              # row of the cage where the cut along the throat begins: in front of it the chin is whole
LARGER = dict(head=1.5, earback=1.5, earin=1.5, foresole=1.2, hindsole=1.2)             # so many times as many pixels per centimetre as on the body
SOLE = {6: (8, 11), 7: (7, 11), 8: (6, 11)}            # rings of the leg that belong to the sole: row, first and last column
GAP = 14                                                # pixels between two pieces


def cage():
    """What part of the animal every face of the left half of the cage belongs to, as (part, row, column), in the order in which topo.py makes them."""
    holes = topo.EYE, topo.EAR, topo.NOSTRIL, topo.FORE, topo.HIND
    out = [('tube', i, j) for i in range(topo.RUMP) for j in range(topo.COLS) if not any(a <= i < b and c <= j < d for a, b, c, d in holes)]
    for name, n, rows, (a, b) in zip(('eye', 'ear', 'nostril'), (12, 14, 8), (9, 12, 4), topo.CAP):
        out += [(name, r, k) for r in range(rows-1) for k in range(n)]+[(name, 99, k) for k in range(a*b)]
    for leg in ('fore', 'hind'):
        out += [(leg, r, k) for r in range(9) for k in range(14)]
        for toe in range(5):
            out += [(leg, 10*(toe+1)+r, k) for r in range(2) for k in range(6)]+[(leg, 10*(toe+1)+2, k) for k in range(2)]
    tail = [('tail', r, k) for r in range(topo.TAIL) for k in range(8)]+[('tail', 99, k) for k in range(8)]
    return out, tail


def piece(part, row, col):
    """The piece of the picture a face belongs to; legs, soles and ears are there twice, once for each side."""
    if part == 'ear':
        return 'head' if row < 2 else 'earback' if row < 6 else 'earin'
    if part in ('fore', 'hind'):
        sole = row in SOLE and SOLE[row][0] <= col <= SOLE[row][1] if row < 10 else col in (2, 3, 4) if row % 10 < 2 else col == 1
        return part+'sole' if sole else part
    if part == 'tube':
        return 'head' if row < topo.NECK else 'trunk'
    return {'eye': 'head', 'nostril': 'head', 'stump': 'trunk'}.get(part, part)


def coarser(q):
    """The faces from which `topo.finer` cut these."""
    h = len(q)//2; m = h//4
    left, right = q[:h], q[h:, ::-1]
    up = lambda x: np.stack([x[k*m:(k+1)*m, 0] for k in range(4)], 1)
    return np.vstack([up(left), up(right)[:, ::-1]])


def finer(uv):
    """The places of the corners after every face is cut in four."""
    def cut(x):
        mid, edge = x.mean(1), (x+np.roll(x, -1, 1))/2
        return np.concatenate([np.stack([x[:, k], edge[:, k], mid, edge[:, k-1]], 1) for k in range(4)])
    h = len(uv)//2
    return np.vstack([cut(uv[:h]), cut(uv[h:, ::-1])[:, ::-1]])


def wiring(q):
    return zlib.crc32(np.ascontiguousarray(q.astype('<i4')).tobytes())


def places(q):
    """Place on the picture of the corners of every face (faces, 4, 2), for a net of any level."""
    d = np.load(MAP)
    uv, first = d['uv'].astype(float), q
    while len(first) > len(uv):
        first = coarser(first)
    assert len(first) == len(uv) and wiring(np.unique(first, return_inverse=True)[1].reshape(-1, 4)) == int(d['wiring']), 'topo.py makes another net than the one pattern/map.npz was made for: run unwrap.py, and carry over what is painted'
    while len(uv) < len(q):
        uv = finer(uv)
    return uv


def corners(uv):
    """Twice the area of the triangle at each corner of each face: all positive, then the face is convex and every finer face in it lies the right way."""
    a, b = np.roll(uv, -1, 1)-uv, np.roll(uv, 1, 1)-uv
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def stretch(p, uv):
    """How the faces lie on the picture: largest and least enlargement of each."""
    x, y = ((p[:, 1]+p[:, 2]-p[:, 0]-p[:, 3])/2, (p[:, 2]+p[:, 3]-p[:, 0]-p[:, 1])/2)
    X, Y = ((uv[:, 1]+uv[:, 2]-uv[:, 0]-uv[:, 3])/2, (uv[:, 2]+uv[:, 3]-uv[:, 0]-uv[:, 1])/2)
    l = np.linalg.norm(x, axis=1); i = x/l[:, None]; w = (y*i).sum(1); h = np.linalg.norm(y-w[:, None]*i, axis=1)
    a = X/l[:, None]
    return np.linalg.svd(np.stack([a, (Y-w[:, None]*a)/h[:, None]], 2), compute_uv=False).T, l*h


def flat(v, q, name, seam):
    """Lays the pieces flat with as little stretch as Blender can. `seam`: pairs of points."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    me = bpy.data.meshes.new('skin'); me.from_pydata(v.tolist(), [], q.tolist()); me.update()
    cut = {tuple(sorted(e)) for e in seam.tolist()}
    me.edges.foreach_set('use_seam', [tuple(sorted(e.vertices)) in cut for e in me.edges])
    o = bpy.data.objects.new('skin', me); bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.objects.active = o; o.select_set(True)
    me.uv_layers.new(name='pattern')
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', iterations=120, margin=.003)
    bpy.ops.object.mode_set(mode='OBJECT')
    uv = np.empty(2*len(me.loops), 'f'); me.uv_layers['pattern'].data.foreach_get('uv', uv)
    return uv.reshape(-1, 4, 2).astype(float)


def pack(boxes, wide):
    """Places boxes (name -> width, height) in a strip `wide` across, each as low and then as far left as it fits. Returns the lower left corners and the height used."""
    done, at = [], {}
    for name, (w, h) in boxes:
        best = None
        for y in sorted({0., *(b[1]+b[3] for b in done)}):
            for x in sorted({0., *(b[0]+b[2] for b in done)}):
                if x+w <= wide+1e-9 and not any(x < b[0]+b[2]-1e-9 and b[0] < x+w-1e-9 and y < b[1]+b[3]-1e-9 and b[1] < y+h-1e-9 for b in done):
                    best = x, y; break
            if best:
                break
        if not best:
            return None, np.inf
        done.append((*best, w, h)); at[name] = best
    return at, max(b[1]+b[3] for b in done)


def make():
    import mesh
    v, q2 = mesh.build(mesh.PLAIN)
    q = coarser(q2); h = len(q)//2
    head, tail = cage()
    base = h//4
    faces = head+[('stump', 0, k) for k in range(base-len(head)-len(tail))]+tail
    of = np.arange(len(q)) % h % base; left = np.arange(len(q)) < h
    part, row, col = (np.array([f[k] for f in faces])[of] for k in range(3))
    kind = np.array([piece(*f) for f in faces])[of]
    twice = ~np.isin(kind, ('head', 'trunk', 'tail'))
    name = np.where(twice, np.char.add(kind, np.where(left, '.L', '.R')), kind)
    # The cuts: between two pieces, and lines that open a piece.
    e, side = topo.edges(q); s = side.ravel(); order = np.argsort(s, kind='stable'); two = np.flatnonzero(s[order][1:] == s[order][:-1])
    f, g = order[two]//4, order[two+1]//4; ed = e[s[order][two]]
    mid = left[f] != left[g]
    low = v[ed][..., 2].mean(1) < v[np.unique(q[part == 'stump'])][:, 2].mean()
    cut = (name[f] != name[g]) | mid & ((part[f] == 'tube') & (col[f] == 15) & (row[f] >= THROAT) | (part[f] == 'tail') & (row[f] < 99) & (col[f] == 7) | (part[f] == 'stump') & low)
    lo, hi = np.minimum(col[f], col[g]), np.maximum(col[f], col[g])
    cut |= np.isin(part[f], ('fore', 'hind')) & (part[f] == part[g]) & (row[f] < 9) & (row[g] < 9) & (lo == 11) & (hi == 12)
    uv = flat(v, q, name, ed[cut])
    p = v[q]
    # The right half mirrors the left one: in the pieces that hold both, each point is the mean of itself and its mirror image; the others are copies.
    out, boxes = {}, {}
    for n in dict.fromkeys(name):
        if n.endswith('.R'):
            continue
        k = np.flatnonzero(name == n); x = uv[k]
        if np.median(corners(x)) < 0:
            x = x*[-1, 1]
        size, area = stretch(p[k], x)
        x = x/np.sqrt((size.prod(0)*area).sum()/area.sum())                    # centimetres
        X = x.reshape(-1, 2); at = p[k].reshape(-1, 3)
        c = X.mean(0); X = X-c
        up = {'head': [0, 0, 1.], 'trunk': [1., 0, 0], 'fore': [0, 0, 1.], 'hind': [0, 0, 1.], 'earback': [0, 0, 1.], 'earin': [0, 0, 1.]}.get(n.split('.')[0], [1., 0, 0])
        if n == 'head':                                 # from the lips to the crown
            on = np.isin(row[k], range(12)) & (col[k] == 0) & (part[k] == 'tube'); X_ = x[on]-c
            go = X_[np.argmax(row[k][on])].mean(0)-X_[np.argmin(row[k][on])].mean(0)
        else:                                           # the direction on the picture in which the skin rises, or goes forwards
            t = at@np.array(up); go = np.linalg.lstsq(np.c_[X, np.ones(len(X))], t, rcond=None)[0][:2]
        go = go/np.linalg.norm(go)
        if n == 'tail':                                 # lies along the picture, its root on the left
            go = np.array([go[1], -go[0]])
        X = X@np.array([[go[1], go[0]], [-go[0], go[1]]])
        x = X.reshape(-1, 4, 2)
        if n in ('head', 'trunk', 'tail'):
            a, b = left[k], ~left[k]; flip = np.array([1., -1]) if n == 'tail' else np.array([-1., 1])
            other = x[b][:, ::-1]
            c = (x[a]+other*flip).reshape(-1, 2).mean(0)*(flip < 0)/2                  # the middle line
            both = ((x[a]-c)+(other-c)*flip)/2
            x = x*0; x[a], x[b] = both, (both*flip)[:, ::-1]
        scale = LARGER.get(n.split('.')[0], 1.)
        x = smooth(q[k], x*scale)
        out[n] = x-x.reshape(-1, 2).min(0)
        if n.endswith('.L'):
            y = (out[n]*[-1, 1])[:, ::-1]; out[n[:-1]+'R'] = y-y.reshape(-1, 2).min(0)
    # Pieces that are there twice lie side by side, mirrored, the one of the animal's left side on the right, as in the face.
    sizes = {n: np.ptp(x.reshape(-1, 2), axis=0) for n, x in out.items() if not n.endswith('.R')}
    first = 'head', 'trunk', 'tail'
    rest = sorted((n for n in sizes if n not in first), key=lambda n: -sizes[n][1])
    best = None
    for per in np.arange(60, 25, -.25):                 # pixels per centimetre of the body: the largest scale at which all pieces find room
        gap = GAP/per; room = WIDE/per-gap
        box = {n: s_*[2, 1]+[2*gap, gap] if n.endswith('.L') else s_+gap for n, s_ in sizes.items()}
        for order in permutations(first):
            for k in range(len(rest)+1):
                for mix in ([*order, *rest], [*order[:2], *rest[:k], order[2], *rest[k:]], [order[0], *rest[:k], *order[1:], *rest[k:]]):
                    at, high = pack([(n, box[n]) for n in mix], room)
                    if high <= room and best is None:
                        best = at
        if best:
            break
    for n in rest:
        best[n[:-1]+'R'] = best[n]; best[n] = best[n][0]+sizes[n][0]+gap, best[n][1]
    full = np.zeros_like(uv)
    for n, x in out.items():
        full[name == n] = (x+np.array(best[n])+gap)*per/WIDE
    return v, q, full, name, per


def smooth(q, x):
    """Where a corner lies folded or almost so, the points around it move to the middle of their neighbours. The border moves only where nothing else helps."""
    X = np.round(x.reshape(-1, 2), 6); key = np.c_[q.ravel(), X]
    _, i = np.unique(np.round(key, 4), axis=0, return_inverse=True); i = i.ravel(); f = i.reshape(-1, 4); n = i.max()+1
    p = np.zeros((n, 2)); p[i] = X
    a, b = f.ravel(), np.roll(f, -1, 1).ravel()
    pair, count = np.unique(np.sort(np.c_[a, b], 1), axis=0, return_counts=True)
    from scipy.sparse import coo_matrix, diags
    a, b = np.r_[pair[:, 0], pair[:, 1]], np.r_[pair[:, 1], pair[:, 0]]
    W = coo_matrix((np.ones(len(a)), (a, b)), (n, n)).tocsr(); W = diags(1/np.asarray(W.sum(1)).ravel())@W
    free = np.ones(n, bool); free[pair[count == 1].ravel()] = False
    for step in range(400):
        c = corners(p[f]); size = np.abs(c).mean(1)
        bad = c.min(1) < .12*size
        if not bad.any():
            break
        near = np.zeros(n, bool); near[f[bad]] = True
        if step % 40 > 20:
            near |= W@near > 0
        go = near & (free | (step > 60))                # last of all points of the border: at the corner of the mouth and the inner foot of the ear
        p[go] += .5*(W@p-p)[go]
    return p[f]


def report(v, q, uv, name, per):
    from shapely import polygons, union_all
    p = v[q]
    size, area = stretch(p, uv*WIDE)
    every = polygons(uv); used = sum(x.area for x in every)
    print(f'{per} pixels per centimetre on the body; {len(set(name))} pieces, {used:.2f} of the picture used')
    print('corners folded:', int((corners(uv) <= 0).sum()), ' places outside:', int(((uv < 0) | (uv > 1)).sum()))
    print('overlap, square pixels:', round((used-union_all(every, grid_size=1e-7).area)*WIDE**2, 1))
    for n in dict.fromkeys(name):
        if n.endswith('.R'):
            continue
        k = name == n; w = area[k]; o = lambda x, t: x[np.argsort(x)][min(np.searchsorted(np.cumsum(w[np.argsort(x)]), t*w.sum()), len(x)-1)]
        long, scale = size[0, k]/size[1, k], np.sqrt(size[:, k].prod(0))
        print(f'{n:12} {w.sum():5.0f} cm2  longer than wide: half {o(long, .5):.2f}, 95% {o(long, .95):.2f}  pixels per cm: {o(scale, .05):.0f} {o(scale, .5):.0f} {o(scale, .95):.0f}')


if __name__ == '__main__':
    v, q, uv, name, per = make()
    report(v, q, uv, name, per)
    if MAP.exists() and 'anew' not in sys.argv:
        print('pattern/map.npz is there and stays; `unwrap.py anew` replaces it, and nothing painted before will fit')
    else:
        MAP.parent.mkdir(exist_ok=True)
        np.savez_compressed(MAP, uv=uv.astype('f'), name=name, wiring=wiring(np.unique(q, return_inverse=True)[1].reshape(-1, 4)))
        print('written', MAP.stat().st_size, 'bytes')
