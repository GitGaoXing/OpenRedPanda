"""Look over the skeleton (`bones.py`) in all motions and in poses that go to the end of the joints, without Blender and without a graphics card.

    audit_bones.py [CLIP or POSE ...]                  measure; about seven minutes for everything
    audit_bones.py look OUT POSE [POSE ...]            the bones seen through the bare skin, one row for a pose: a name of LARGE or of motion.STILLS, or CLIP@SECONDS;
                                                       red is what reaches out of the skin in that view

For every pose, against the standing animal:

    outside    cm that a bone reaches out of the bare skin
    crossing   cm that a bone lies inside another one, more than it does at rest
    apart      cm that two bones which form a joint have moved apart

The bones come from measurements and the poses from footage, so a number here says that one of the two is wrong, or the skin between them; which one has to be seen (`bones.py`).
"""
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import audit
import bones as B
import jointed as J
import mesh
import motion

HERE = Path(__file__).resolve().parent
EVERY = 24                                              # every how many frames
FEW = 260                                               # points of a bone that are looked at
VIEWS = dict(left=[(-1, 0, 0), (0, 0, 1), (0, 1, 0)], right=[(1, 0, 0), (0, 0, 1), (0, -1, 0)], front=[(0, 1, 0), (0, 0, 1), (1, 0, 0)], rear=[(0, -1, 0), (0, 0, 1), (-1, 0, 0)], top=[(-1, 0, 0), (0, -1, 0), (0, 0, 1)])      # to the right, upwards, towards the eye
BOTH = lambda **k: {f'{n}.{s}': v for n, v in k.items() for s in 'LR'}
# Large movements, as turns of the joints in degrees (`jointed.py`): bend, sideways, about its own length. They hang in the air.
LARGE = {
    'reach': dict(BOTH(blade=(18, 0, 0), upperarm=(95, 0, 0), forearm=(-25, 0, 0), hand=(-55, 0, 0), thigh=(-35, 0, 0), shin=(-40, 0, 0)), chest1=(8, 0, 0), chest=(8, 0, 0), neck1=(12, 0, 0)),
    'squat': dict(BOTH(thigh=(45, 10, 0), shin=(35, 0, 0), foot=(20, 0, 0)), loin1=(-14, 0, 0), loin2=(-14, 0, 0), chest1=(-10, 0, 0)),
    'stretch': dict(BOTH(blade=(15, 0, 0), upperarm=(75, 0, 0), forearm=(-20, 0, 0), hand=(-50, 0, 0), thigh=(15, 0, 0)), loin1=(9, 0, 0), loin2=(9, 0, 0), chest1=(9, 0, 0), chest=(8, 0, 0)),
    'hump': dict(loin1=(-14, 0, 0), loin2=(-14, 0, 0), chest1=(-14, 0, 0), chest=(-10, 0, 0), neck1=(-10, 0, 0), neck2=(-10, 0, 0)),
    'curl': dict(loin1=(-4, 0, 20), loin2=(-4, 0, 20), chest1=(-4, 0, 20), chest=(-4, 0, 18), neck1=(0, 0, 18), neck2=(0, 0, 18), head=(0, 0, 15)),
    'twist': dict(loin1=(0, 12, 0), loin2=(0, 12, 0), chest1=(0, 14, 0), chest=(0, 12, 0), neck1=(0, 14, 0), neck2=(0, 14, 0), head=(0, 14, 0)),
    'leap': dict(BOTH(blade=(20, 0, 0), upperarm=(80, 0, 0), forearm=(-20, 0, 0), hand=(-50, 0, 0), thigh=(-60, 0, 0), shin=(-60, 0, 0), foot=(-40, 0, 0)), loin1=(8, 0, 0), loin2=(8, 0, 0)),
    'folded': BOTH(blade=(-20, 0, 0), upperarm=(-30, 0, 0), forearm=(45, 0, 0), thigh=(45, 0, 0), shin=(45, 0, 0)),
    'spread': BOTH(upperarm=(0, 40, 0), thigh=(0, 40, 0)),
}


def large(name):
    s = J.standing()
    for k, x in LARGE[name].items():
        s['turns'][[j.bone for j in J.JOINTS].index(k), :3] = x
    b = J.Pose().body(J.bones(s), s['digits'])
    return b, motion.STILLS['stand']()[1], np.zeros(3)


def within(p, v, q):
    """Which of the points lie inside a closed skin: its winding number."""
    t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]); out = np.zeros(len(p), bool)
    for i in range(0, len(p), 24):
        a = (v[t][None]-p[i:i+24, None, None]).astype('f4'); l = np.linalg.norm(a, axis=3); x, y, z = a[:, :, 0], a[:, :, 1], a[:, :, 2]
        dot = lambda m, n: np.einsum('ijk,ijk->ij', m, n)
        w = np.arctan2(dot(x, np.cross(y, z)), l.prod(2)+dot(x, y)*l[:, :, 2]+dot(y, z)*l[:, :, 0]+dot(z, x)*l[:, :, 1])
        out[i:i+24] = np.abs(w.sum(1)/(2*np.pi)) > .5
    return out


def outside(laid, v, q):
    """bone -> (cm, place)"""
    n = mesh.normals(v, q)[0]; tree = cKDTree(v); out = {}
    names = [k for k in laid if 'claw' not in k]         # claws stand out
    pts = [laid[k][0][::max(len(laid[k][0])//FEW, 1)] for k in names]
    p = np.vstack(pts); own = np.repeat(np.arange(len(names)), [len(x) for x in pts])
    d, i = tree.query(p); up = np.einsum('ij,ij->i', p-v[i], n[i])
    far = np.where(up > .03, np.minimum(up, d), 0)
    best = [j[np.argsort(-far[j])][:12:4] for j in (np.flatnonzero((own == k) & (far > 0)) for k in range(len(names))) if len(j)]
    for turn in range(3):                               # the deepest point of every bone; where a fold of the skin has deceived, the next
        j = np.array([b[turn] for b in best if len(b) > turn and names[own[b[0]]] not in out], int)
        for m in j[~within(p[j], v, q)]:
            out[names[own[m]]] = float(far[m]), p[m]
    return out


def slides(k):
    """Shoulder blade and upper arm glide over the ribs: nothing holds them there."""
    return any(n[:7] in ('scapula', 'humerus') for n in k) and any(n[:3] in ('rib', 'car') or n[0] in 'TC' for n in k)


def close(laid):
    """(bone, bone) -> how deep one lies in the other (cm, greater than 0) or how far they are from each other (smaller than 0); only pairs nearer than 1.5 cm."""
    names = list(laid); P_ = [laid[k][0] for k in names]; N = [mesh.normals(*laid[k])[0] for k in names]
    lo, hi = np.array([p.min(0) for p in P_])-1.5, np.array([p.max(0) for p in P_])
    trees = [cKDTree(p) for p in P_]; out = {}
    for a in range(len(names)):
        for b in np.flatnonzero((lo[a] < hi).all(1) & (lo < hi[a]).all(1)):
            if a == b:
                continue
            p = P_[a][::max(len(P_[a])//FEW, 1)]
            d, i = trees[b].query(p, distance_upper_bound=1.5); on = np.isfinite(d)
            if on.any():
                s = np.einsum('ij,ij->i', P_[b][i[on]]-p[on], N[b][i[on]]); s = np.where(s > .7*d[on], d[on], -d[on])
                k = tuple(sorted((names[a], names[b]))); out[k] = max(out.get(k, -9.), float(s.max()))
    return out


def laid_from(v, q, ax, low, px, size, more=None):
    """Where a picture shows the net, seen along the third axis, and the direction of its skin there; `more`: numbers of every point, a colour, that are read off too."""
    a = v@ax.T; n = (mesh.normals(v, q)[0]@ax.T).astype('f4'); n = n if more is None else np.c_[n, more].astype('f4'); p = np.c_[(a[:, :2]-low)*px, a[:, 2]].astype('f4'); p[:, 1] = size[1]-1-p[:, 1]
    Z, N = np.full(size[0]*size[1], -1e9, 'f4'), np.zeros((size[0]*size[1], n.shape[1]), 'f4')
    long = np.maximum(np.ptp(p[q, 0], axis=1), np.ptp(p[q, 1], axis=1)); before = -1.
    for most in (1, 2, 4, 8, 16, 32, 64):
        i = np.flatnonzero((long > before) & (long <= most)); before = most; t = np.linspace(0, 1, most+2, dtype='f4'); s_, t = (x.ravel() for x in np.meshgrid(t, t)); w = np.stack([(1-s_)*(1-t), s_*(1-t), s_*t, (1-s_)*t], 1)
        for c in np.array_split(i, len(i)*len(w)//2000000+1):
            x = np.einsum('sk,ckj->csj', w, p[q[c]]).reshape(-1, 3); m = np.einsum('sk,ckj->csj', w, n[q[c]]).reshape(-1, n.shape[1]); k = np.round(x[:, :2]).astype(int); at = k[:, 1]*size[0]+k[:, 0]
            o = np.argsort(x[:, 2]); at, z, m = at[o], x[o, 2], m[o]; on = z > Z[at]; at, z, m = at[on], z[on], m[on]; Z[at] = z; N[at] = m
    return Z.reshape(size[::-1]) > -1e8, N.reshape(*size[::-1], n.shape[1])


def drawn(v, q, bones_, view, px, fine=2):
    """Bones behind a skin of coloured glass."""
    from PIL import Image
    ax = np.array(VIEWS[view], float); b, f = bones_; px = px*fine; a = np.vstack([v, b])@ax.T[:, :2]; low = a.min(0)-1; size = tuple(int(x) for x in np.ceil((a.max(0)+1-low)*px/fine)*fine)
    on, n = laid_from(v, q, ax, low, px, size); bone, m = laid_from(b, f, ax, low, px, size)
    rim = np.clip(1-np.abs(n[..., 2]), 0, 1)[..., None]; back = np.array([.90, .91, .93]); on, bone = on[..., None], bone[..., None]
    glass = np.where(on, back*(.72-.45*rim)+np.array([.62, .45, .40])*(.28+.45*rim), back)
    ivory = np.clip((.35+.65*np.clip(m@np.array([.35, .55, .76]), 0, 1))[..., None]*np.array([1., .97, .88]), 0, 1)
    c = np.where(bone, np.where(on, .86*ivory+.14*glass, .5*ivory+.5*np.array([.95, .15, .1])), glass)
    return Image.fromarray((255*c).astype('u1')).resize((size[0]//fine, size[1]//fine), Image.LANCZOS)


def look(out, names, views=('left', 'right', 'front', 'top'), px=13):
    from PIL import Image, ImageDraw
    skin, s = audit.Bare(), B.Skeleton(); rows = []
    for pose in names:
        k, _, at = pose.partition('@'); b, l = (large(k) if k in LARGE else motion.CLIPS[k].at(float(at)) if at else motion.STILLS[k]())[:2]
        v, laid = skin.lay(b, l, (0, 0, 0)), B.joined(s.lay(b, l.mouth))
        with ThreadPoolExecutor(audit.WORKERS) as pool:
            rows.append(list(pool.map(lambda w: drawn(v, skin.q, laid, w, px), views)))
    wide, high = max(sum(i.width for i in r) for r in rows), [max(i.height for i in r)+18 for r in rows]; sheet = Image.new('RGB', (wide, sum(high)), (230, 232, 237)); y = 0
    for pose, r, h in zip(names, rows, high):
        x = 0
        for i in r:
            sheet.paste(i, (x, y+h-i.height)); x += i.width
        ImageDraw.Draw(sheet).text((6, y+4), pose, fill=(60, 60, 70)); y += h
    Path(out).parent.mkdir(parents=True, exist_ok=True); sheet.save(out); print(out)


def poses(names):
    out = []
    for k in names or [*audit.clips(), *LARGE]:
        if k in LARGE:
            out.append((k, None))
        else:
            c = motion.CLIPS[k]; out += [(k, i/c.rate) for i in range(0, round(c.long*c.rate)+1, EVERY)]
    return out


def work(part, path, names):
    skin, s = audit.Bare(), B.Skeleton(); out = []
    b, look = motion.STILLS['stand']()[:2]; rest = s.lay(b, look.mouth); near = close(rest)
    for name, at in poses(names)[part::audit.WORKERS]:
        b, look, shift = large(name) if at is None else motion.CLIPS[name].at(at); when = '' if at is None else f'@{at:.2f}'
        laid = s.lay(b, look.mouth); v = skin.lay(b, look, (0, 0, 0))
        out += [(name, 'outside', bone, x, when) for bone, (x, _) in outside(laid, v, skin.q).items()]
        now = close(laid)
        out += [(name, 'crossing', ' + '.join(k), x-max(near.get(k, 0), 0), when) for k, x in now.items() if x-max(near.get(k, 0), 0) > .1]
        out += [(name, 'apart', ' + '.join(k), min(-now.get(k, -1.5), 1.5)+min(x, 0), when) for k, x in near.items() if x > -.12 and not slides(k) and min(-now.get(k, -1.5), 1.5)+min(x, 0) > .15]
    Path(path).write_text(json.dumps(out), encoding='utf-8')


def main(a):
    if a[:1] == ['part']:
        return work(int(a[1]), a[2], a[3:])
    if a[:1] == ['look']:
        return look(a[1], a[2:])
    wrong = set(a)-set(LARGE)-set(audit.clips())
    if wrong:
        sys.exit(f'no such motion or pose: {", ".join(sorted(wrong))}')
    mesh.build(mesh.PLAIN, True); audit.Bare().lay(*motion.CLIPS['idle'].at(0.))          # what is kept in out/ is there before the workers look for it
    env = {**os.environ, **dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '1')}
    with tempfile.TemporaryDirectory() as t:
        ps = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, 'part', str(i), f'{t}/{i}.json', *a], stdin=subprocess.DEVNULL, cwd=HERE, env=env) for i in range(audit.WORKERS)]
        if any([p.wait() for p in ps]):
            raise RuntimeError('a share of the poses failed')
        rows = [r for i in range(audit.WORKERS) for r in json.loads(Path(f'{t}/{i}.json').read_text(encoding='utf-8'))]
    best = {}
    for name, kind, who, x, when in rows:
        if x > best.setdefault((kind, who), {}).get(name, (0, ''))[0]:
            best[kind, who][name] = round(x, 2), when
    for kind in ('outside', 'crossing', 'apart'):
        found = sorted(((max(v.values())[0], who, v) for (k, who), v in best.items() if k == kind), reverse=True, key=lambda x: x[0])
        print(f'{kind}: {len(found)}')
        for x, who, v in found[:40]:
            print(f'  {x:5.2f}  {who:34}', ', '.join(f'{n}{w} {y}' for n, (y, w) in sorted(v.items(), key=lambda i: -i[1][0])[:4]))


if __name__ == '__main__':
    main(sys.argv[1:])
