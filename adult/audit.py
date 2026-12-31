"""Look over the bare skin in all motions, without Blender and without a graphics card.

    audit.py [CLIP ...]            measure, compare with audit.json; ends with 1 if anything is worse than what is kept there
    audit.py keep [CLIP ...]       measure and keep the numbers as the new mark: only after somebody has looked at the places that got worse
    audit.py look OUT POSE [POSE ...]   six views of the bare skin for every pose, one row each; POSE is a name of motion.STILLS or CLIP@SECONDS

What is measured in every motion:

    through    cm that a leg, the head or the tail lies inside another part of the body (to the nearest skin of that part)
    folded     edges at which the skin is folded back on itself
    stretched  how many times longer than at rest the longest edges are (999 of 1000 are shorter)
    under      cm that the skin reaches below the ground
    floating   cm that the lowest point of the animal hangs above it
    sliding    cm that a foot which stands moves over the ground from one frame to the next
    jerk       cm by which a joint leaves its way from one frame to the next: a knee or an elbow that snaps
    beyond     degrees by which a joint bends or stretches farther than that of a cat can (`RANGE` in poses.py)
    aside      degrees by which an elbow or a knee gives way sideways, out of the plane of its hinge
    seam       cm between the last picture of a loop and its first

Numbers do not say whether it looks like a red panda. Look at the bare skin in the worst places, which the table names, before the fur goes on.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import animal
import mesh
import motion
import rig
import poses as P

HERE = Path(__file__).resolve().parent
MARK = HERE/'audit.json'
WORKERS = min(4, os.cpu_count() or 1)
EVERY = 8                                               # every how many frames the skin is laid; the bones are read in every frame
SAME = {'walk_three', 'walk_rear', 'walk_front'}        # the walk seen from elsewhere
PARTS = 'trunk', 'head', 'foreL', 'foreR', 'hindL', 'hindR', 'tail'
SOFT = {('head', 'trunk'), ('tail', 'trunk')}           # neck and root of the tail: folds of one skin, not one part in another
SURE = .9                                               # share of its own bones from which on a point counts as part of a leg, and not of the skin between leg and body
LIPS = 50., 22.                                         # in front of this x and below this z, at rest: lips and mouth, which fold when they shut
REACH = 6.                                              # cm within which the other skin is looked for
STANDS = .12                                            # cm above its place at rest up to which a toe counts as standing
# How much worse than the mark a number may be before the check fails, and below what it is never a fault.
ROOM = dict(through=(.10, .2), folded=(3, 6), stretched=(.10, 1.5), under=(.05, .1), floating=(.05, .6), sliding=(.02, .05), jerk=(.05, .3), beyond=(.5, 5.), aside=(.5, 5.), seam=(.02, .05))


def clips(names=()):
    known = [k for k in motion.CLIPS if k not in SAME]
    wrong = set(names)-set(known)
    if wrong:
        sys.exit(f'no such motion: {", ".join(sorted(wrong))}. There are {", ".join(known)}')
    return list(names) or known


def frames(c):
    n = round(c.long*c.rate)
    return n, np.unique(np.r_[np.arange(0, n, EVERY), n])


class Bare:
    def __init__(self, r=None, v=None):
        """`r`, `v`: a rig that is there already and the skin that counts as at rest, for jointed.py."""
        if r is None:
            skin, coat, s, _ = animal.dress(mesh.PLAIN, lean=True)
            r, v = rig.Rig(skin, coat, s.v, s.q, s.n), s.v
        self.rig, self.v, self.q, n = r, v, r.q, mesh.normals(v, r.q)[0]
        w = r.w
        share = np.c_[w[:, :7].sum(1), w[:, 7], *(w[:, 8+5*j:13+5*j].sum(1) for j in range(4)), w[:, 28:28+rig.TAILS].sum(1)]
        self.of = {k: np.flatnonzero(share[:, j] > SURE) for j, k in enumerate(PARTS)}
        self.of['trunk'] = np.setdiff1d(np.arange(len(v)), np.concatenate([self.of[k] for k in PARTS[1:]]))
        t = np.concatenate([self.q[:, [0, 1, 2]], self.q[:, [0, 2, 3]]])
        whose = np.zeros(len(v), int)
        for j, k in enumerate(PARTS):
            whose[self.of[k]] = j
        self.faces = [t[(whose[t] == j).any(1)] for j in range(len(PARTS))]
        # Every edge with the two faces that share it.
        q = self.q
        e = np.sort(np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2), 1)
        f = np.repeat(np.arange(len(q)), 4)
        o = np.lexsort(e.T); e, f = e[o], f[o]
        two = np.flatnonzero((e[1:] == e[:-1]).all(1))
        self.edge, self.sides = e[two], np.c_[f[two], f[two+1]]
        self.long = np.linalg.norm(self.v[self.edge[:, 0]]-self.v[self.edge[:, 1]], axis=1)
        self.was = {k: x[0] for k, x in self.through(v, n)}
        self.lips = (self.v[self.edge[:, 0], 0] > LIPS[0]) & (self.v[self.edge[:, 0], 2] < LIPS[1])

    def lay(self, b, look, shift):
        return self.rig.place(b, look)[0]+np.asarray(shift, float)

    def through(self, v, n):
        """How deep every point of a part lies behind the nearest skin of another part, seen along that skin's own normal, and which part that is."""
        trees = {k: cKDTree(v[i]) for k, i in self.of.items()}
        for a in PARTS[1:]:
            i = self.of[a]
            deep, of = np.full(len(i), np.inf), np.zeros(len(i), int)
            for m, b in enumerate(PARTS):
                if a == b:
                    continue
                j = self.of[b]
                d, k = trees[b].query(v[i], distance_upper_bound=REACH)
                on = np.flatnonzero(np.isfinite(d) & (d > 1e-6) & (d < deep))
                on = on[np.einsum('ij,ij->i', v[j[k[on]]]-v[i[on]], n[j[k[on]]]) > .8*d[on]]
                deep[on], of[on] = d[on], m
            deep[np.isinf(deep) | np.isin(of, [PARTS.index(b) for x, b in SOFT if x == a])] = 0
            yield a, (deep, of)

    def inside(self, v, n, i, part):
        """Which of the points just in front of the skin lie in this part: seen from within, its skin fills more than half of the sphere around the point; from outside almost nothing is left."""
        a = (v[self.faces[part]][None]-(v[i]+.05*n[i])[:, None, None]).astype('f4')
        l = np.linalg.norm(a, axis=3); x, y, z = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        dot = lambda p, q: np.einsum('ijk,ijk->ij', p, q)
        w = np.arctan2(dot(x, np.cross(y, z)), l.prod(2)+dot(x, y)*l[:, :, 2]+dot(y, z)*l[:, :, 0]+dot(z, x)*l[:, :, 1])
        return np.abs(w.sum(1)/(2*np.pi)) > .5

    def folds(self, v):
        _, f = mesh.normals(v, self.q)
        f = f/(np.linalg.norm(f, axis=1)[:, None]+1e-12)
        return np.flatnonzero(np.einsum('ij,ij->i', f[self.sides[:, 0]], f[self.sides[:, 1]]) < -.3)

    def deepest(self, v, n):
        """For every part how deep it lies in another one, at which point of the skin, and in which part."""
        for a, (deep, of) in self.through(v, n):
            new, i = np.where(self.was[a] > 0, 0, deep), self.of[a]      # what touches at rest already is not a fault of the motion
            worst, point, other = 0., -1, ''
            for m in np.unique(of[new > max(worst, .1)]):
                one = np.where(of == m, new, 0)
                for j in np.argsort(-one)[:160].reshape(-1, 16):
                    if one[j[0]] <= max(worst, .1):
                        break
                    j = j[one[j] > 0]; j = j[self.inside(v, n, i[j], m)]
                    if len(j):
                        if one[j[0]] > worst:
                            worst, point, other = float(one[j[0]]), int(i[j[0]]), PARTS[m]
                        break
            yield a, worst, point, other

    def measure(self, v):
        """number and place of every fault that one picture shows"""
        n = mesh.normals(v, self.q)[0]
        out = {f'through {a}': (worst, 'in %s (%.0f,%.0f,%.0f)' % (other, *v[point]) if other else '') for a, worst, point, other in self.deepest(v, n)}
        i = self.folds(v); i = i[~self.lips[i]]
        out['folded'] = len(i), '(%.0f,%.0f,%.0f)' % tuple(np.median(v[self.edge[i, 0]], 0)) if len(i) else ''
        far = np.linalg.norm(v[self.edge[:, 0]]-v[self.edge[:, 1]], axis=1)/self.long
        out['stretched'] = float(np.quantile(far, .999)), '(%.0f,%.0f,%.0f)' % tuple(v[self.edge[far.argmax(), 0]])
        low = v[:, 2].argmin(); at = '(%.0f,%.0f)' % tuple(v[low, :2])
        out['under'] = float(max(-v[low, 2], 0)), at
        out['floating'] = float(max(v[low, 2], 0)), at
        return out


def bones(b, shift):
    return np.concatenate([*(b.legs[k].joints for k in rig.KINDS), [b.head.new], b.tail_line[::max(len(b.tail_line)//12, 1)]])+np.asarray(shift, float)


def beyond(b):
    """How many degrees every joint of the legs lies outside of what it can do."""
    for k, g in b.legs.items():
        now = dict(g.angles)
        if k[:4] == 'fore':                             # an upper arm that has gone past the line of the blade is bent backwards
            f, (S, E) = g.frames[0], g.joints[1:3]; past = f.R.T@np.cross(f(f.old+(P.FORE[0]-P.FORE[1])*[1, 1 if k[-1] == 'L' else -1, 1])-S, E-S)
            now['shoulder'] = 360-now['shoulder'] if past[1] > 0 else now['shoulder']
        for j, (low, high) in P.RANGE.items():
            if j in now:
                yield f'{j}.{k[-1]}', max(low-now[j], now[j]-high, 0.)


def aside(b):
    """How many degrees forearm and shank stand out of the plane in which elbow and knee bend."""
    for k, g in b.legs.items():
        fore = k[:4] == 'fore'; i = 1 if fore else 0; at = np.array((P.FORE if fore else P.HIND)[i:i+3])*[1, 1 if k[-1] == 'L' else -1, 1]
        n = np.cross(at[1]-at[0], at[2]-at[1]); low = np.subtract(g.joints[i+2], g.joints[i+1])
        yield f'{"elbow" if fore else "knee"}.{k[-1]}', float(np.degrees(np.arcsin(min(abs(g.frames[1].R@n@low)/np.linalg.norm(n)/np.linalg.norm(low), 1.))))


def moved(name):
    """What only shows from one frame to the next, read from the bones in every frame."""
    c = motion.CLIPS[name]; n, _ = frames(c)
    at = [c.at(i/c.rate) for i in range(n+1)]; p = np.array([bones(x[0], x[2]) for x in at])
    names = [f'{k} {j}' for k, js in ((k, ('blade', 'shoulder', 'elbow', 'wrist', 'toe') if k[:4] == 'fore' else ('hip', 'knee', 'ankle', 'ball', 'toe')) for k in rig.KINDS) for j in js]
    names += ['head']+['tail']*(p.shape[1]-len(names)-1)
    out = {}
    if c.loops:                                         # the way goes on over the seam
        p = np.concatenate([p, p[1:3]])
    a = np.linalg.norm(p[2:]-2*p[1:-1]+p[:-2], axis=2)
    i, j = np.unravel_index(a.argmax(), a.shape)
    out['jerk'] = float(a.max()), f'{names[j]} @{((i+1) % max(n, 1))/c.rate:.2f}'
    ground = np.array([-P.STRIDE/P.TIME/c.rate, 0, 0]) if name.startswith('walk') else np.zeros(3)
    toes, rest = [4, 9, 14, 19], bones(P.standing(), (0, 0, 0))
    z = p[:, toes, 2]-rest[toes, 2]
    stand = (z[1:] < STANDS) & (z[:-1] < STANDS)
    d = np.linalg.norm((p[1:, toes]-p[:-1, toes]-ground)[..., :2], axis=2)*stand
    i, j = np.unravel_index(d.argmax(), d.shape)
    out['sliding'] = float(d.max()), f'{rig.KINDS[j]} @{(i % max(n, 1))/c.rate:.2f}'
    for k, far in ('beyond', beyond), ('aside', aside):
        out[k] = max((float(g), f'{j} @{i/c.rate:.2f}') for i, x in enumerate(at) for j, g in far(x[0]))
    return out


def work(part, path, names):
    """One share of the pictures."""
    x = Bare()
    jobs = [(k, i) for k in names for i in frames(motion.CLIPS[k])[1]][part::WORKERS]
    out = []
    for name, i in jobs:
        c = motion.CLIPS[name]
        got = x.measure(x.lay(*c.at(i/c.rate)))
        out += [(name, k, n, f'@{i/c.rate:.2f} {where}') for k, (n, where) in got.items()]
    for name in names[part::WORKERS]:
        out += [(name, k, n, where) for k, (n, where) in moved(name).items()]
        c = motion.CLIPS[name]
        if c.loops:
            far = np.linalg.norm(x.lay(*c.at(0.))-x.lay(*c.at(c.long)), axis=1)
            out.append((name, 'seam', float(far.max()), '(%.0f,%.0f,%.0f)' % tuple(x.v[far.argmax()])))
    Path(path).write_text(json.dumps(out), encoding='utf-8')


def measured(names):
    mesh.build(mesh.PLAIN, True); Bare().lay(*motion.CLIPS['idle'].at(0.))      # what is kept in out/, also bones and muscles, is there before the workers look for it
    env = {**os.environ, **dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1')}
    with tempfile.TemporaryDirectory() as t:
        ps = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, 'part', str(i), f'{t}/{i}.json', *names], stdin=subprocess.DEVNULL, cwd=HERE, env=env) for i in range(WORKERS)]
        if any([p.wait() for p in ps]):
            raise RuntimeError('a share of the pictures failed')
        rows = [r for i in range(WORKERS) for r in json.loads(Path(f'{t}/{i}.json').read_text(encoding='utf-8'))]
    out = {}
    for name, k, n, where in rows:
        if not np.isfinite(n):
            raise RuntimeError(f'{name} {k} {where}: not a number')
        if n >= out.setdefault(name, {}).get(k, (-1, ''))[0]:
            out[name][k] = round(n, 3), where
    return out


def worse(now, mark):
    """Lines for everything that is worse than the mark, or has none."""
    out = []
    for name, row in now.items():
        for k, (n, where) in row.items():
            room, never = ROOM[k.split()[0]]
            old = mark.get(name, {}).get(k)
            if n > max(never, (old[0] if old else 0)+room):
                out.append(f'{name:9} {k:13} {n:g}, was {old[0] if old else "not measured"}: {where}')
    return out


# ---------------------------------------------------------------- pictures
VIEWS = ('left', (0, 1, 0)), ('right', (0, -1, 0)), ('front', (1, 0, 0)), ('front left', (.72, .66, .22)), ('rear', (-1, 0, 0)), ('rear right', (-.72, -.66, .22))


def drawn(v, q, to, size):
    """The skin from the direction `to`, faces from back to front."""
    from PIL import Image, ImageDraw
    to = np.array(to, float); to /= np.linalg.norm(to)
    right = np.cross([0, 0, 1.], to); right /= np.linalg.norm(right); up = np.cross(to, right)
    p = np.c_[v@right, v@up]
    low, high = p.min(0), p.max(0)
    much = (2*size-60)/max(high-low)
    p = (p-(low+high)/2)*much*[1, -1]+size
    _, f = mesh.normals(v, q); f = f/(np.linalg.norm(f, axis=1)[:, None]+1e-12)
    sun = right*-.4+up*.6+to*.7; sun /= np.linalg.norm(sun)
    tone = np.clip(60+185*np.clip(f@sun, 0, 1), 0, 255).astype(int)
    im = Image.new('RGB', (2*size, 2*size), (30, 62, 66)); d = ImageDraw.Draw(im)
    if abs(to[2]) < .1:                                  # the ground
        z = size+(low+high)[1]/2*much
        d.line([(0, z), (2*size, z)], fill=(90, 130, 134), width=2)
    seen = f@to > 0
    for i in np.argsort(v[q].mean(1)@to):
        c = (tone[i],)*3 if seen[i] else (200, 60, 60)    # the inside of the skin is red: where it shows, the skin is torn or turned over
        d.polygon([tuple(a) for a in p[q[i]]], fill=c)
    return im.resize((size, size), Image.LANCZOS)


def look(out, poses, size=520):
    from PIL import Image, ImageDraw
    x = Bare()
    sheet = Image.new('RGB', (size*len(VIEWS), (size+22)*len(poses)), (12, 26, 28)); d = ImageDraw.Draw(sheet)
    for j, pose in enumerate(poses):
        name, _, at = pose.partition('@')
        v = x.lay(*(motion.CLIPS[name].at(float(at)) if at else motion.STILLS[name]()))
        for i, (view, to) in enumerate(VIEWS):
            sheet.paste(drawn(v, x.q, to, size), (i*size, j*(size+22)+22))
            d.text((i*size+8, j*(size+22)+5), f'{pose}   {view}', fill=(220, 230, 230))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    print(out)


def main(a):
    if a[:1] == ['look']:
        return look(a[1], a[2:])
    t, keep = time.time(), a[:1] == ['keep']
    names = clips(a[1:] if keep else a)
    now = measured(names)
    for name, row in now.items():
        print(f'\n{name}')
        for k in sorted(row, key=lambda k: list(ROOM).index(k.split()[0])):
            print(f'  {k:13} {row[k][0]:8g}   {row[k][1]}')
    mark = json.loads(MARK.read_text(encoding='utf-8')) if MARK.exists() else {}
    bad = worse(now, mark)
    print(f'\n{len(names)} motions, {time.time()-t:.0f} s')
    if keep:
        mark.update(now)
        MARK.write_text(json.dumps(mark, indent=1, ensure_ascii=False)+'\n', encoding='utf-8')
        print(f'kept in {MARK.name}; {len(bad)} numbers got worse:'); print('\n'.join(bad))
        return 0
    if bad:
        print('\nWorse than the mark. Look at these places on the bare skin first (audit.py look OUT CLIP@SECONDS), mend the cause, and measure again:')
        print('\n'.join(bad))
        return 1
    print('Nothing is worse than the mark.')
    return 0


if __name__ == '__main__':
    if sys.argv[1:2] == ['part']:
        work(int(sys.argv[2]), sys.argv[3], sys.argv[4:])
    else:
        sys.exit(main(sys.argv[1:]))
