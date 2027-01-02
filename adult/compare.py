"""Did a change that mends one part of the furred animal spoil another? Draws an older commit and the files as they are now from the same cameras and compares colour, outline and texture of the fur
part by part. It sees what audit.py does not: fur and colours. It only points at places and never fails: whether a change was meant is for a person to say.

    compare.py [--cpu] [OLD] [NAME=POSE:VIEW[:PIXELS] ...]

OLD is the commit that counts as right, origin/main if none is named. POSE and VIEW are those of `film.py still`; views named here come on top of VIEWS. The report is out/compare/report.png.
--cpu renders on the processor (slow, 5 to 12 GB of memory). Run nothing else that renders beside it.

The old pictures are never taken from a folder of stills: they are drawn anew from the commit and kept under its number. OLD is drawn twice, the second time with other random hairs, and what differs
between those two is no fault. Places are matched by where they lie on the skin, so that a leg that moved is not taken for one that changed its colour, and also by where they lie in the picture:
what looks as before at either of the two has not changed. A change of form lays the net of the skin anew, and then the skin alone finds the neighbour instead of the place itself, at the edge of a marking above all.
After a change of form a few small false reports remain (three for #37, which the eye does not see).
Blind to what is smaller than about half a centimetre, and to every side and pose that no view shows.
"""
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE/'out'/'compare'
PX, SAMPLES = 13, 24                                    # pixels per centimetre, samples in each
VIEWS = dict(stand=('stand', '52,13', PX), threat=('threat@2', '0,5,-3,0,34,76,72', PX), sleep=('sleep@21.3', '48,8,6,0,18,60,48', PX), face=('stand', '62,4,50,0,20,32,26', 26))
PARTS = 'trunk', 'head', 'left foreleg', 'right foreleg', 'left hind leg', 'right hind leg', 'tail', 'ear'
GREY = np.array([168, 166, 160])/255                    # background put behind the pictures
# How much a whole part may change: these at least, and twice what other random hairs do. Colour in units of CIE Lab, outline in cm, texture in per cent.
LEAST = dict(colour=1.5, outline=.15, texture=20.)
# A single clump: where the colour, smoothed over WIDE cm (NEAR in close-ups), changes by more than STEP. Its weight is the excess summed over its square centimetres.
# Two drawings that differ in their random hairs only gave up to .47 (24 pairs), the bald thigh that #27 mended gave 1.0.
WIDE, NEAR, STEP, CLUMP = .8, .35, 7., .5
CLOSE = 20                                              # pixels per centimetre from which on a view is a close-up


# ---------------------------------------------------------------- drawing
def places(s, coat, v, cam, px):
    """For every pixel the point of the skin that is seen there, -1 where there is none. The skin is lifted to the middle of the fur."""
    import mesh
    right, up, to, mid, wide, high = cam[:6]
    W, H = 2*round(wide*px/2), 2*round(high*px/2)
    far, ids = np.full((H, W), -1e9), np.full((H, W), -1)
    at = v+mesh.normals(v, s.q)[0]*(.55*coat.depth)[:, None]
    for a in np.linspace(0, 1, 1+round(.5*px)):
        for b in np.linspace(0, 1, 1+round(.5*px)):
            w = np.array([(1-a)*(1-b), a*(1-b), a*b, (1-a)*b])
            p = np.einsum('k,ikj->ij', w, at[s.q])-mid
            x, y, z = ((p@right)*px+W/2).astype(int), (H/2-(p@up)*px).astype(int), p@to
            o = np.flatnonzero((x >= 0) & (x < W) & (y >= 0) & (y < H)); o = o[np.argsort(z[o])]
            o = o[far[y[o], x[o]] < z[o]]
            far[y[o], x[o]] = z[o]; ids[y[o], x[o]] = s.q[o, w.argmax()]
    return ids


def draw(tree, out, seed, views, cpu):
    """Pictures of the animal as the code in `tree` makes it, with a clear background, and for each of them what lies where."""
    sys.path[:] = [str(tree)]+[p for p in sys.path if Path(p or '.').resolve() != HERE]
    os.chdir(tree)
    import animal
    import coat
    import device
    import film
    import motion
    import rig
    if cpu:
        def choose(bpy, scene):
            scene.cycles.device = 'CPU'
            return 'CPU', ['processor']
        device.choose = choose
    x = film.Actor(PX, seed=seed)
    w = x.rig.w
    whose = np.c_[w[:, :7].sum(1), w[:, 7], *(w[:, 8+5*j:13+5*j].sum(1) for j in range(4)), w[:, 28:28+rig.TAILS].sum(1)].argmax(1)
    whose[x.coat.ear > .3] = PARTS.index('ear')
    share = lambda *names: sum(x.coat.colour[:, coat.COLOURS.index(k)] for k in names)
    tail = whose == PARTS.index('tail')
    tone = np.where(share('black', 'smoke') > .5, np.where(tail, 'tip', 'black'), np.where(tail, np.where(share('ring', 'maroon') > .5, 'dark rings', 'pale rings'), 'brown'))
    for name, (pose, view, px) in views.items():
        if '@' in pose:
            clip, at = pose.split('@')
            clip = motion.CLIPS[clip]
            now, before = clip.at(float(at)), [clip.at(float(at)-film.LAG), clip.at(float(at)-2*film.LAG)]
        else:
            now, before = motion.STILLS[pose](), None
        x.studio = None
        state = x.pose(*now, before)
        cam = animal.look(view, state[0])
        ids = places(x.s, x.coat, np.asarray(state[0], float), cam, px)
        x.stage(state, now[1].shut, SAMPLES, ground=None, clear=True)
        x.studio.scene.cycles.seed = seed
        x.studio.shoot(cam, out/f'{name}.png', px)
        np.savez_compressed(out/f'{name}.npz', ids=ids, whose=whose, tone=tone, rest=x.s.v.astype('f'), px=px)      # written last: a picture without it is not finished


# ---------------------------------------------------------------- comparing
def lab(a):
    a = np.where(a > .04045, ((a+.055)/1.055)**2.4, a/12.92)@np.array([[.412453, .212671, .019334], [.357580, .715160, .119193], [.180423, .072169, .950227]])/[.950456, 1, 1.088754]
    f = np.where(a > .008856, np.cbrt(a), 7.787*a+16/116)
    return np.stack([116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])], -1)


class Shot:
    """One picture: colours, and for every pixel of the animal the part and the place on the skin."""
    def __init__(self, folder, name):
        from PIL import Image
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        a = np.asarray(Image.open(folder/f'{name}.png').convert('RGBA'), float)/255
        d = np.load(folder/f'{name}.npz')
        self.px, ids = float(d['px']), d['ids']; px = self.px
        self.rgb = a[..., :3]*a[..., 3:]+GREY*(1-a[..., 3:])
        self.on = on = a[..., 3] > .5
        ids = ids[tuple(distance_transform_edt(ids < 0, return_distances=False, return_indices=True))]          # the tips of the hair go with the nearest skin
        L = lab(self.rgb)
        thick = lambda w: np.dstack([gaussian_filter(L[..., k]*on, w*px) for k in range(3)])/np.maximum(gaussian_filter(on*1., w*px), 1e-3)[..., None]
        fine = thick(NEAR)
        self.colour, self.smooth = fine, fine if px > CLOSE else thick(WIDE)
        self.grain = (L[..., 0]-gaussian_filter(L[..., 0], .25*px))**2
        y, x = np.mgrid[:on.shape[0], :on.shape[1]]
        self.key = np.dstack([d['rest'][ids], .04*y/px, .04*x/px])           # of several pixels on one point of the skin the one nearest in the picture
        part, tone = d['whose'][ids], d['tone'][ids]
        # White hairs lie back over the brown: on head and ears the picture says what is white, and not the roots.
        face = (part == PARTS.index('head')) | (part == PARTS.index('ear'))
        seen = np.where((fine[..., 0] > 58) & (np.hypot(fine[..., 1], fine[..., 2]) < 22), 'white', np.where(fine[..., 0] < 24, 'black', 'brown'))
        name = np.char.add(np.char.add(np.array(PARTS)[part], ', '), np.where(face, seen, tone))
        self.names, part = np.unique(name, return_inverse=True)
        self.part = np.where(on, part.reshape(on.shape), -1)


def compared(a, b):
    """What changed from `a` to `b`: for every part of `a` its numbers, and the clumps as (weight, square centimetres, part, pixel in `b`). Third, the parts of `a` laid over `b`."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label
    from scipy.spatial import cKDTree
    px = a.px
    part = np.full(b.on.shape, -1)
    gap, j = cKDTree(a.key[a.on]).query(b.key[b.on], workers=4)
    part[b.on] = a.part[a.on][j]
    off = np.zeros(b.on.shape); off[b.on] = np.linalg.norm(b.smooth[b.on]-a.smooth[a.on][j], axis=1)*(gap < .6)
    here = a.on & b.on if a.on.shape == b.on.shape else None                        # the same pixel in both pictures
    if here is not None:
        off[here] = np.minimum(off[here], np.linalg.norm(b.smooth[here]-a.smooth[here], axis=1))
    out = distance_transform_edt(~a.on)/px-distance_transform_edt(a.on)/px           # how far outside the old outline
    edge = b.on & (distance_transform_edt(b.on) < 1.5)
    edge[[0, -1]] = edge[:, [0, -1]] = False
    out = gaussian_filter(out*edge, .5*px)/np.maximum(gaussian_filter(edge*1., .5*px), 1e-6)
    parts = {}
    for k, name in enumerate(a.names):
        was, now = a.part == k, part == k
        if min(was.sum(), now.sum()) < 4*px*px:         # a sliver
            continue
        e = out[edge & now]
        ways = [b.colour[now].mean(0)-a.colour[was].mean(0)]
        if here is not None and (was & here).sum() >= 4*px*px:
            ways.append(b.colour[was & here].mean(0)-a.colour[was & here].mean(0))
        way = min(ways, key=np.linalg.norm)
        parts[str(name)] = dict(colour=np.linalg.norm(way), outline=e.mean() if len(e) > 1.5*px else 0., texture=100*(np.sqrt(b.grain[now].mean()/a.grain[was].mean())-1),
                                way=way)
    spot, n = label(off > STEP)
    clumps = []
    for k in range(1, n+1):
        at = spot == k
        y, x = np.argwhere(at).mean(0)
        clumps.append(((off[at]-STEP).sum()/px**2, at.sum()/px**2, str(a.names[np.bincount(part[at]).argmax()]), (x, y)))
    return parts, sorted(clumps, reverse=True), part


def judged(old, other, new):
    """Parts and clumps of `new` that differ from `old` more than `other`, which has other random hairs."""
    a = Shot(*old)
    b = Shot(*new)
    (usual, loose, _), (parts, clumps, part) = compared(a, Shot(*other)), compared(a, b)
    whole = []
    for name, r in parts.items():
        for what, least in LEAST.items():
            limit = max(least, 2*abs(usual[name][what]) if name in usual else 0)
            if abs(r[what]) > limit:
                whole.append((abs(r[what])/limit, name, what, r))
    limit = max([CLUMP]+[2*c[0] for c in loose[:1]])
    return a, b, part, sorted(whole, key=lambda w: -w[0]), [c for c in clumps if c[0] > limit]


def said(name, what, r):
    light, red, yellow = r['way']
    return f'{name}: '+dict(colour=f"colour off by {r['colour']:.1f} (light {light:+.0f}, red {red:+.0f}, yellow {yellow:+.0f})", outline=f"outline {10*r['outline']:+.0f} mm",
                            texture=f"texture {r['texture']:+.0f} % ({'coarser' if r['texture'] > 0 else 'flatter'})")[what]


def row(a, b, part, whole, clumps, name, wide=620):
    """Old, new, and the places: whole parts red, clumps in a ring."""
    from PIL import Image, ImageDraw, ImageFont
    mark = np.repeat(b.rgb.mean(2, keepdims=True)*.55+.35, 3, 2)
    hit = np.isin(part, [list(a.names).index(n) for n in {w[1] for w in whole}])
    mark[hit] = .35*mark[hit]+.65*np.array([.93, .15, .1])
    k = wide/b.rgb.shape[1]; high = round(b.rgb.shape[0]*k)
    out = Image.new('RGB', (3*wide+40, high+44), 'white'); d = ImageDraw.Draw(out)
    for i, (p, title) in enumerate(((a.rgb, f'{name}: old'), (b.rgb, 'new'), (mark, 'changed' if whole or clumps else 'nothing changed'))):
        out.paste(Image.fromarray((p*255).clip(0, 255).astype('u1')).resize((wide, high), Image.LANCZOS), (i*(wide+20), 44))
        d.text((i*(wide+20)+4, 8), title, font=ImageFont.load_default(24), fill=(20, 24, 30))
    for _, size, n, (x, y) in clumps:
        if n not in {w[1] for w in whole}:
            x, y, r = x*k+2*(wide+20), y*k+44, max(20, 1.5*np.sqrt(size/np.pi)*b.px*k)
            d.ellipse((x-r, y-r, x+r, y+r), outline=(235, 30, 20), width=5)
    return out


# ---------------------------------------------------------------- both
def main(a):
    from PIL import Image
    cpu = '--cpu' in a
    a = [x for x in a if x != '--cpu']
    views = dict(VIEWS)
    for x in [x for x in a if '=' in x]:
        name, rest = x.split('=', 1)
        pose, view, *px = rest.split(':')
        views[name] = pose, view, float(px[0]) if px else PX
    old = next((x for x in a if '=' not in x), 'origin/main')
    git = lambda *x: subprocess.run(['git', '-C', str(HERE.parent), *x], check=True, capture_output=True, text=True).stdout.strip()
    try:
        sha = git('rev-parse', '--verify', old+'^{commit}')
    except subprocess.CalledProcessError:
        sys.exit(f'no such commit: {old}')
    kept = OUT/f'{sha[:12]}{"-cpu" if cpu else ""}'
    print('old:', git('log', '-1', '--format=%h %s', sha), flush=True)

    def drawn(tree, folder, seed, some):
        folder.mkdir(parents=True, exist_ok=True)
        args = [f'{k}={p}:{v}:{px}' for k, (p, v, px) in some.items()]
        with open(OUT/'log.txt', 'a') as log:
            if subprocess.run([sys.executable, '-W', 'ignore', __file__, 'draw', str(tree), str(folder), str(seed), str(int(cpu)), *args], stdout=log, stderr=log).returncode:
                sys.exit(f'drawing {folder.name} failed: see {OUT/"log.txt"}')
    OUT.mkdir(parents=True, exist_ok=True); (OUT/'log.txt').write_text('')
    # A view is kept under its own camera: another one with the same name is drawn anew.
    sign = lambda k: f'{k}-{hashlib.sha1(repr((views[k], SAMPLES)).encode()).hexdigest()[:6]}'
    views = {sign(k): v for k, v in views.items()}
    todo = {seed: {k: v for k, v in views.items() if not (kept/str(seed)/f'{k}.npz').exists()} for seed in (1, 2)}
    if any(todo.values()):
        with tempfile.TemporaryDirectory() as t:
            tree = Path(t)/'old'
            git('worktree', 'add', '--detach', str(tree), sha)
            try:
                there = tree/'adult'/'out'; there.mkdir()
                for f in (HERE/'out').glob('*.np?'):        # their names say from which code they were made
                    shutil.copy2(f, there)
                for seed, some in todo.items():
                    if some:
                        print('drawing the old one'+(', other random hairs' if seed == 2 else ''), flush=True)
                        drawn(tree/'adult', kept/str(seed), seed, some)
                for f in there.glob('*.np?'):
                    if not (HERE/'out'/f.name).exists():
                        shutil.copy2(f, HERE/'out')
            finally:
                git('worktree', 'remove', '--force', str(tree))
    print('drawing the new one', flush=True)
    now = OUT/'now'
    shutil.rmtree(now, ignore_errors=True)              # never an old picture for a new one
    drawn(HERE, now, 1, views)
    rows, many = [], 0
    for k in views:
        found = judged((kept/'1', k), (kept/'2', k), (now, k)); name = k.rsplit('-', 1)[0]
        whole, clumps = found[3:]
        many += len(whole)+len(clumps)
        print(f'\n{name}:'+('' if whole or clumps else ' nothing changed'))
        for _, n, what, r in whole:
            print('   whole part  ', said(n, what, r))
        for weight, size, n, (x, y) in clumps:
            print(f'   one place   {n}: {size:.1f} cm2 at pixel {x:.0f}, {y:.0f} (weight {weight:.1f})')
        rows.append(row(*found, name))
    sheet = Image.new('RGB', (rows[0].width, sum(r.height+16 for r in rows)), 'white')
    y = 0
    for r in rows:
        sheet.paste(r, (0, y)); y += r.height+16
    sheet.save(OUT/'report.png')
    print(f'\n{many} changes. Look at {OUT/"report.png"}: were all of them meant?' if many else f'\nNothing changed that these views show. {OUT/"report.png"}')


if __name__ == '__main__':
    if sys.argv[1:2] == ['draw']:
        tree, out, seed, cpu, *some = sys.argv[2:]
        draw(Path(tree), Path(out), int(seed), {k: (p, v, float(px)) for k, (p, v, px) in ((x.split('=', 1)[0], x.split('=', 1)[1].rsplit(':', 2)) for x in some)}, cpu == '1')
    else:
        main(sys.argv[1:])
