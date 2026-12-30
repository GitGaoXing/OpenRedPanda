"""The skin of the Blender file in any pose: what bones alone leave over, as shapes that the pose itself brings about (pose space deformation).

rig.py lays the skin of armpits, throat, haunches and tail anew in every pose. A Blender file cannot do that, but it can blend shapes. So the skin is worked out for some thousand poses, those of the clips,
their mirror images, and clips with random changes to the controls; what is missing from the bones there is written as a few shapes. How much of each a pose needs follows from where some points of the
skeleton stand (`FEATURES`): every region of the body compares them with those of `MOMENTS` chosen poses, and the nearer they are the more it takes of what that pose needs.
In the Blender file all of this is drivers, so it works while somebody drags a control, and no key is needed.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import controls as C
import mesh
import motion
import posed
import poses as P
import rig

HERE = Path(__file__).resolve().parent
EVERY = dict(idle=43, walk_side=2, yawn=40, threat=5, eat=8, leaves=9, sleep=7, tilt=8, glance=8)      # every how many frames of a clip are taken
RANDOM, WORKERS = 560, 6                                # poses made with the controls; processes that work out the skin
MOMENTS = dict(armL=40, armR=40, neck=30, rump=44, tail0=10, tail1=10, tail2=10, tail3=10)
SHAPES = dict(armL=12, armR=12, neck=10, rump=16, tail0=4, tail1=4, tail2=4, tail3=4)
WIDTH, LEAST, DAMPED = 2.5, 2., 1e-3                    # how far a chosen pose reaches, in distances to its neighbours; the least distance, cm; damping of the fit
RING = 2, 7, 11, 16                                     # bones of the tail in the middle of its four regions
LOW = 14.                                               # cm above the ground from which on the tail does not mind it
_, TAIL, _ = rig.tail_frames(P.standing())
X, Y, Z = np.eye(3)


def _arm(n, k):
    p = [C.side(q, k) for q in P.FORE]
    chest = P.SPINE[5]
    return [('chest', f'upperarm.{n}', p[2], 'XYZ'), ('chest', f'forearm.{n}', p[3], 'XYZ'), (f'forearm.{n}', f'hand.{n}', p[4], 'XYZ'), ('chest', f'blade.{n}', p[1], 'XZ'), (None, 'chest', (chest+8*X, chest), 'Z')]


def _ring(i):
    b, p = f'tail{RING[i]+1:02}', TAIL[RING[i]]
    return [(None, b, p, 'H')]+[(None, b, (p+6*a, p), 'Z') for a in (X, Y, Z)]


HIPS, CHEST = C.HIPS, P.SPINE[5]
FEATURES = dict(                                        # region: (bone in whose space it is seen or None for the ground, bone, point of the standing pose or a pair whose difference counts, directions)
    armL=_arm('L', 1), armR=_arm('R', -1),
    neck=[('chest', 'head', P.SKULL+8*X, 'XYZ'), ('chest', 'head', (P.SKULL+8*Y, P.SKULL), 'XYZ'), ('chest', 'upperarm.L', C.side(P.FORE[2], 1), 'Z'), ('chest', 'upperarm.R', C.side(P.FORE[2], -1), 'Z'), ('pelvis', 'chest', CHEST+8*X, 'XYZ')],
    rump=[(None, 'pelvis', HIPS, 'Z'), (None, 'pelvis', (HIPS+8*X, HIPS), 'Z'), (None, 'pelvis', (HIPS+8*Y, HIPS), 'Z'), ('pelvis', 'thigh.L', C.side(P.HIND[1], 1), 'XYZ'), ('pelvis', 'thigh.R', C.side(P.HIND[1], -1), 'XYZ'),
          ('pelvis', 'chest', CHEST, 'XYZ'), ('pelvis', 'tail05', TAIL[4], 'xyz')],                                            # small letters count half
    **{f'tail{i}': _ring(i) for i in range(4)})


def columns():
    """Every number of FEATURES by itself: region, space, bone, points, direction, factor."""
    out = []
    for region, rows in FEATURES.items():
        for space, bone, p, ways in rows:
            for w in ways:
                out.append((region, space, bone, p if isinstance(p, tuple) else (p,), w, .5 if w.islower() else 1.))
    return out


def features(M):
    """The numbers of FEATURES for poses given as matrices (n, bones of posed.BONES, 3, 4), 0 in the standing pose; directions as in the skeleton of the Blender file."""
    at = {k: i for i, k in enumerate(posed.BONES)}

    def seen(space, bone, p):
        m = M[:, at[bone]]; q = m[:, :, :3]@p+m[:, :, 3]
        if space:
            m = M[:, at[space]]; q = np.einsum('nij,ni->nj', m[:, :, :3], q-m[:, :, 3])
        return (q-p)@C.TURN.T
    out = []
    for _, space, bone, p, w, f in columns():
        i = 2 if w == 'H' else 'XYZ'.index(w.upper())
        a = seen(space, bone, p[0])[:, i]
        if w == 'H':                                    # the height above the ground, up to LOW
            out.append(np.minimum(a+p[0][2], LOW)-min(p[0][2], LOW)); continue
        out.append(f*(a-(seen(space, bone, p[1])[:, i] if len(p) > 1 else 0)))
    return np.stack(out, 1)


def regions(v, w):
    """Share of every region at every point of the skin; `w` are the shares of the 46 bones. They sum to 1."""
    step = rig.step
    tail = w[:, 28:46]; much = tail.sum(1); way = (tail*np.arange(18)).sum(1)/np.maximum(much, 1e-6)
    on = step((much-.5)/.5)
    front, left = step((v[:, 0]-19)/6), step(v[:, 1]/3+.5)
    neck = np.maximum(step((v[:, 0]-38)/5), w[:, 7])*(1-step(w[:, 8:18].sum(1)/.4))
    at = np.array(RING); way = np.clip(way, at[0], at[-1])
    out = dict(armL=front*(1-neck)*left, armR=front*(1-neck)*(1-left), neck=front*neck, rump=(1-front)*(1-on))
    for i in range(4):
        out[f'tail{i}'] = (1-front)*on*np.interp(way, at, np.eye(4)[i])
    return out


# ---------------------------------------------------------------- samples
def made_():
    """The clips made in Blender, as bytes to tell whether they have changed."""
    return b''.join(p.read_bytes() for p in sorted((HERE/'clips').glob('*.npz')))


def mirror(T):
    swap = lambda k: k[:-1]+{'L': 'R', 'R': 'L'}[k[-1]] if k[-2:] in ('.L', '.R') else k
    S = np.diag([1., -1, 1])
    return {swap(k): np.c_[S@m[:, :3]@S, S@m[:, 3]] for k, m in T.items()}


def moments():
    """The poses of the clips that are taken: (clip, frame, whether mirrored)."""
    out = []
    for name, c in motion.CLIPS.items():
        if name in ('walk_three', 'walk_front', 'walk_rear'):       # the same walk
            continue
        n = round(c.long*c.rate); e = EVERY.get(name, 8)
        out += [(name, i, False) for i in range(0, n+1, e)]+[(name, i, True) for i in range(e//2, n+1, e+e//2+1) if name not in ('idle', 'yawn')]
    return out


def changed(o, reader, g):
    """A moment of a clip with random changes on the controls, as an animator may make them."""
    names = ['idle', 'idle', 'threat', 'eat', 'eat', 'leaves', 'tilt', 'tilt', 'sleep', 'sleep', 'glance', 'walk_side']
    name = names[g.integers(len(names))]
    clip = motion.CLIPS[name]; B = o.pose.bones
    C.put_on(o, C.Values([clip.at(g.uniform(0, clip.long))]))
    much = g.choice([.4, 1.])

    def turn(b, *d):
        B[b].rotation_euler = np.array(B[b].rotation_euler)+np.radians(g.normal(0, 1, 3)*d)*much

    def move(b, *d):
        B[b].location = np.array(B[b].location)+g.normal(0, 1, 3)*d*much
    move('ctl_body', 1.2, 1.2, 1.2); turn('ctl_hips', 5, 5, 5); turn('ctl_chest', 8, 7, 10); turn('ctl_head', 12, 10, 22)
    for _, s in C.SIDES:
        hand = f'ctl_hand.{s}'
        if g.random() < .35 and name not in ('sleep', 'walk_side'):
            B[hand]['raise'] = float(g.choice([g.uniform(0, 1), 1.]))
        elif g.random() < .5:
            move(hand, 1.5, 3, 1.5); B[hand].location[2] = max(B[hand].location[2], 0)
        if g.random() < .3:
            move(f'ctl_foot.{s}', 1, 2, 0)
    for j in range(len(C.RINGS)):
        turn(f'ctl_tail{j+1}', 6, 3, 10)
    return reader.now()[0]


def work(part, path, clips=''):
    """One share of the samples: matrices and what the bones leave over. With names of clips: every third frame of these instead."""
    import animal
    import bpy
    import take
    skin, coat, s, _ = animal.dress(mesh.PLAIN)
    r = rig.Rig(skin, coat, s.v, s.q, s.n)
    if clips:
        jobs = [(k, i) for k in clips.split(',') for i in thirds(motion.CLIPS[k])]
        return np.savez(path, off=np.array([(r.unposed(motion.CLIPS[k].at(i/motion.CLIPS[k].rate)[0])-r.v).astype('f') for k, i in jobs[part::WORKERS]]))
    T = []
    for name, i, other in moments()[part::WORKERS]:
        c = motion.CLIPS[name]; b = c.at(i/c.rate)[0]
        T.append((posed.matrices(b), None if other else b, 1.))
        if other:
            T[-1] = mirror(T[-1][0]), None, 1.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    from blend import skeleton
    o = C.build(bpy, bpy.context.scene.collection, skeleton(r, animal.eyes(skin)))
    reader, g = take.Reader(o), np.random.default_rng(part)
    T += [(changed(o, reader, g), None, .6) for _ in range(RANDOM//WORKERS)]
    off = [(r.unposed(b or posed.Posed(t))-r.v).astype('f') for t, b, _ in T]
    np.savez(path, off=np.array(off), M=np.array([[t[k] for k in posed.BONES] for t, *_ in T]), weight=np.array([w for *_, w in T]))


def thirds(clip, every=3):
    n = round(clip.long*clip.rate)
    return np.unique(np.r_[np.arange(0, n, every), n])


def along(clips):
    """What the bones leave over in every third frame of some clips, one after the other."""
    import tempfile
    with tempfile.TemporaryDirectory() as t:
        d = run(Path(t), ','.join(clips))
        out = np.empty((sum(len(k['off']) for k in d), *d[0]['off'].shape[1:]), 'f')
        for i, k in enumerate(d):
            out[i::WORKERS] = k['off']
            k.close()                                   # Windows does not delete an open file
    return out


def run(folder, *more):
    ps = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, str(i), str(folder/f'{i}.npz'), *more], stdin=subprocess.DEVNULL, cwd=HERE, env={**os.environ, **dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '2')}) for i in range(WORKERS)]
    if any([p.wait() for p in ps]):
        raise RuntimeError('a share of the poses failed')
    return [np.load(folder/f'{i}.npz') for i in range(WORKERS)]


def samples(folder):
    d = run(folder)
    return [np.concatenate([k[n] for k in d]) for n in ('off', 'M', 'weight')]


# ---------------------------------------------------------------- shapes
def fit(f, off, weight, count, keep):
    """`count` chosen poses with their reach, and what every one of them adds to each of `keep` shapes (points x 3)."""
    chosen, near = [], np.linalg.norm(f, axis=1)
    while len(chosen) < count:                          # always the one farthest from all chosen so far, and from standing
        i = near.argmax(); chosen.append(f[i]); near = np.minimum(near, np.linalg.norm(f-f[i], axis=1))
    chosen = np.round(chosen, 2)
    reach = np.sort(np.linalg.norm(chosen[:, None]-chosen[None], axis=2), 1)[:, 1:4].mean(1)
    reach = np.maximum(reach, LEAST)*WIDTH
    K = lambda q: np.exp(-(np.linalg.norm(q[:, None]-chosen[None], axis=2)/reach)**2)
    w = weight[:, None]
    A = np.vstack([K(f)*w, 10*K(0*f[:1])])              # and nothing in the standing pose
    S = np.linalg.solve(A.T@A+DAMPED*np.eye(count), (K(f)*w).T@(off.reshape(len(off), -1)*w))
    out = K(f)@S
    e, U = np.linalg.eigh(out@out.T); U = U[:, ::-1][:, :keep]
    B = U.T@out                                         # the shapes that hold most of it, and the shares of the chosen poses in them
    much = S@B.T@np.linalg.inv(B@B.T)
    most = np.abs(K(f)@much).max(0)
    return chosen, reach, much/most, (B*most[:, None]).reshape(keep, -1, 3).astype('f')


def shares(d, M):
    """The shares of all shapes in poses given as matrices, as the drivers work them out."""
    f, region = features(M), np.array([c[0] for c in columns()])
    out = []
    for k in FEATURES:
        g = np.exp(-(np.linalg.norm(f[:, None, region == k]-d[f'{k}_chosen'][None], axis=2)/d[f'{k}_reach'])**2)
        out.append(g@d[f'{k}_much'])
    return np.concatenate(out, 1)


def shapes():
    """Everything the file needs, kept in out/: for every region the chosen poses, their reach, their shares in the shapes, and the shapes on the net of mesh.PLAIN."""
    import tempfile
    skip = {'blend.py', 'studio.py', 'film.py', 'web.py', 'coat.py', 'fur.py', 'paint.py', 'unwrap.py', 'take.py', 'panel.py', 'handles.py'}
    text = b''.join(p.read_bytes() for p in sorted(HERE.glob('*.py')) if p.name not in skip)+b''.join((mesh.S.DRAWINGS/f).read_bytes() for f in ('poses.py', 'panda.py', 'skin.py', 'lines.json'))
    text += made_()
    path = mesh.KEPT/f'correct_{hashlib.sha1(text).hexdigest()[:8]}.npz'
    if path.exists():
        return dict(np.load(path))
    import animal
    skin, coat, s, _ = animal.dress(mesh.PLAIN)
    r = rig.Rig(skin, coat, s.v, s.q, s.n)              # its weights are kept, so that the workers find them
    with tempfile.TemporaryDirectory() as t:
        off, M, weight = samples(Path(t))
    part, f, region = regions(r.v, r.w), features(M), np.array([c[0] for c in columns()])
    d, B = {}, []
    left = off.copy()
    for k in FEATURES:
        on = np.flatnonzero(part[k] > 1e-3)
        d[f'{k}_chosen'], d[f'{k}_reach'], d[f'{k}_much'], b = fit(f[:, region == k], off[:, on]*part[k][on, None], weight, MOMENTS[k], SHAPES[k])
        full = np.zeros((SHAPES[k], len(r.v), 3), 'f'); full[:, on] = b; B.append(full)
    d['shapes'] = np.concatenate(B)
    a = shares(d, M).astype('f')
    for i in range(0, len(off), 100):
        left[i:i+100] -= np.tensordot(a[i:i+100], d['shapes'], 1)
    e, own = np.linalg.norm(left, axis=2)*10, weight == 1
    print(f'skin by pose: {len(M)} poses, {len(d["shapes"])} shapes; off by {np.sqrt((e[own]**2).mean()):.1f} mm in the clips (999 of 1000 points within {np.percentile(e[own], 99.9):.0f}), {np.sqrt((e[~own]**2).mean()):.1f} ({np.percentile(e[~own], 99.9):.0f}) in changed ones; '
          f'bones alone {np.sqrt((np.linalg.norm(off, axis=2)**2).mean())*10:.1f}', flush=True)
    for old in mesh.KEPT.glob('correct_????????.npz'):
        old.unlink()
    np.savez(path, **d)
    return d


# ---------------------------------------------------------------- into Blender
TERMS = 14                                              # how many products one driver adds up: its expression may have 256 letters


def drive(bpy, rigged, skin, d, collection):
    """Drivers that bring about the shapes `pose00`, `pose01` ... of the skin. The numbers in between stand on an object of their own."""
    from mathutils import Matrix
    seen = {}
    cols = columns()
    bpy.context.view_layer.objects.active = rigged
    bpy.ops.object.mode_set(mode='EDIT')
    E = rigged.data.edit_bones
    name = lambda b: f'ctl_{b}' if b[:5] == 'blade' else b
    for _, space, bone, p, *_ in cols:
        for q in p:
            key = space, bone, tuple(np.round(q, 3))
            if key in seen:
                continue
            seen[key] = f'mch_seen{len(seen):02}'
            for k, parent in ((seen[key]+'_at', bone), (seen[key], space)):
                e = E.new(k); e.use_deform = False
                e.head, e.tail = (0, 0, 0), (0, 1, 0); m = np.eye(4); m[:3, 3] = C.TURN@q; e.matrix = Matrix(m.tolist())
                e.parent = E[name(parent)] if parent else None
    bpy.ops.object.mode_set(mode='OBJECT')
    for k in seen.values():
        c = rigged.pose.bones[k].constraints.new('COPY_LOCATION'); c.target, c.subtarget = rigged, k+'_at'
    o = bpy.data.objects.new('skin shapes', None); collection.objects.link(o)
    o.hide_render = True; o.hide_select = True; o.empty_display_size = .01

    def number(k, expression, variables):
        assert len(expression) < 256, expression
        o[k] = 0.
        x = o.driver_add(f'["{k}"]').driver
        x.type, x.expression = 'SCRIPTED', expression
        for n, v in variables.items():
            q = x.variables.new(); q.name = n
            if isinstance(v, str):
                q.type = 'SINGLE_PROP'; q.targets[0].id = o; q.targets[0].data_path = f'["{v}"]'
            else:
                q.type = 'TRANSFORMS'; t = q.targets[0]; t.id, t.bone_target, t.transform_space, t.transform_type = rigged, v[0], 'LOCAL_SPACE', 'LOC_'+v[1]
    letters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    names = {}
    for i, (region, space, bone, p, w, f) in enumerate(cols):
        way = 'Z' if w == 'H' else w.upper()
        v = {n: (seen[space, bone, tuple(np.round(q, 3))], way) for n, q in zip('ab', p)}
        number(f'f{i}', f'min(a+{p[0][2]:.3f},{LOW:g})-{min(p[0][2], LOW):.3f}' if w == 'H' else ('a-b' if len(p) > 1 else 'a') if f == 1 else f'{f}*a', v)
        names.setdefault(region, []).append(f'f{i}')
    keys, j = skin.data.shape_keys, 0
    for region in FEATURES:
        for i, (c, reach) in enumerate(zip(d[f'{region}_chosen'], d[f'{region}_reach'])):
            use = dict(zip(letters, names[region]))
            total = '+'.join(f'pow({n}{-x:+.4g},2)' for n, x in zip(use, c))      # `**` would need Python, which does not run in a file that is not trusted
            number(f'{region}_{i}', f'exp(-({total})/{reach**2:.5g})', use)
        much = d[f'{region}_much']
        for s in range(much.shape[1]):
            parts = []
            for a in range(0, len(much), TERMS):
                use = dict(zip(letters, [f'{region}_{i}' for i in range(a, min(a+TERMS, len(much)))]))
                parts.append(f's{j}_{a//TERMS}')
                number(parts[-1], ''.join(f'{x:+.5g}*{n}' for n, x in zip(use, much[a:a+TERMS, s])), use)
            k = keys.key_blocks[f'pose{j:02}']; k.slider_min, k.slider_max = -2, 2
            x = k.driver_add('value').driver; x.type = 'SUM'
            for p in parts:
                q = x.variables.new(); q.type = 'SINGLE_PROP'; q.targets[0].id = o; q.targets[0].data_path = f'["{p}"]'
            j += 1
    return o


if __name__ == '__main__':
    work(int(sys.argv[1]), *sys.argv[2:])
