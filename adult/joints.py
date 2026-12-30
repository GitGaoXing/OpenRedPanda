"""The skin for a game: every point goes with at most four bones, and there are no shapes that follow the pose.

What rig.py lays anew in every pose (armpits, haunches, throat, tail root) is done here by a few helper joints under the skin. They are found from how the skin moves in the clips: shares and
the ways of the new joints are improved in turns until the skin lies where the films have it (smooth skinning decomposition with rigid bones, Le and Deng 2012). In a clip the helpers are keyed like all
other joints, so an engine that blends two clips blends them too.
"""
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.sparse import coo_matrix, diags
import mesh
import motion
import unwrap

HERE = Path(__file__).resolve().parent
CLIPS = dict(idle='idle', walk='walk_side', yawn='yawn', threat='threat', eat='eat', leaves='leaves', sleep='sleep', tilt='tilt', glance='glance', **{k: k for k in motion.CLIPS if k not in motion.OWN})
HELPERS, ROUNDS, WORKERS, MOMENTS = 24, 15, 6, 210      # new joints; rounds of the fit; processes; poses the fit looks at
EVERY = dict(walk=1)                                    # every how many frames of a clip are worked out, otherwise 3
MOST = 4
SKIP = {'blend.py', 'studio.py', 'device.py', 'film.py', 'web.py', 'coat.py', 'fur.py', 'paint.py', 'take.py', 'panel.py', 'handles.py', 'correct.py', 'controls.py', 'cards.py', 'baked.py', 'match.py', 'game.py', 'glb.py'}      # these do not move the skin


def frames(name):
    c = motion.CLIPS[CLIPS[name]]; n = round(c.long*c.rate)
    return np.unique(np.r_[np.arange(0, n, EVERY.get(name, 3)), n])


def work(part, path):
    """One share of the frames: the skin without what the face does, and the bones."""
    import animal
    import blend
    import rig
    skin, coat, s, _ = animal.dress(mesh.PLAIN)
    r, eyes = rig.Rig(skin, coat, s.v, s.q, s.n), animal.eyes(skin)
    used = np.unique(unwrap.coarser(s.q))
    X, M = [], []
    for name, i in [(k, i) for k in CLIPS for i in frames(k)][part::WORKERS]:
        c = motion.CLIPS[CLIPS[name]]
        b, look, _ = c.at(i/c.rate)
        X.append(r.place(b, rig.Face(ears=look.ears))[0][used].astype('f')); M.append(blend.bones_of(b, look, r.rest, eyes)[:-2])
    np.savez(path, X=np.array(X), M=np.array(M))


def samples():
    n = sum(len(frames(k)) for k in CLIPS)
    with tempfile.TemporaryDirectory() as t:
        env = {**os.environ, **dict.fromkeys(('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'), '2')}
        ps = [subprocess.Popen([sys.executable, '-W', 'ignore', __file__, str(i), f'{t}/{i}.npz'], stdin=subprocess.DEVNULL, cwd=HERE, env=env) for i in range(WORKERS)]
        if any([p.wait() for p in ps]):
            raise RuntimeError('a share of the frames failed')
        d = [np.load(f'{t}/{i}.npz') for i in range(WORKERS)]
        X, M = np.empty((n, *d[0]['X'].shape[1:]), 'f'), np.empty((n, *d[0]['M'].shape[1:]), 'f')
        for i, k in enumerate(d):
            X[i::WORKERS], M[i::WORKERS] = k['X'], k['M']
            k.close()                                   # Windows does not delete an open file
    return X, M


def bound(r, v):
    """Shares of the bones of blend.skeleton, without the eyes, as the films and the Blender file have them."""
    W = np.c_[r.led[:, :46], np.zeros((len(v), 4), 'f'), r.led[:, 46:]]
    for j, sign in ((0, 1), (1, -1)):
        on = v[:, 1]*sign > 0
        W[:, 48+j] = r.pinna*on; W[:, 46+j] = np.maximum(r.scalp-r.pinna, 0)*on
        W[:, 7] -= W[:, 46+j]+W[:, 48+j]
    W[:, 7] = np.maximum(W[:, 7], 0)
    return (W/W.sum(1, keepdims=True)).astype('f')


def skinned(v, W, M, part=60):
    out = np.empty((len(M), len(v), 3), 'f')
    for a in range(0, len(M), part):
        T = np.tensordot(M[a:a+part], W, (1, 1))
        out[a:a+part] = np.einsum('fijv,vj->fvi', T[:, :, :3], v)+T[:, :, 3].transpose(0, 2, 1)
    return out


def brought(p, to, w):
    """Turn and shift for every frame that bring `p` (n, 3) nearest to `to` (frames, n, 3), weighted."""
    w = w/w.sum(); c, d = w@p, np.einsum('n,fni->fi', w, to)
    U, _, V = np.linalg.svd(np.einsum('n,ni,fnj->fij', w, p-c, to-d[:, None]))
    D = np.repeat(np.eye(3)[None], len(to), 0); D[:, 2, 2] = np.sign(np.linalg.det(U@V))
    R = V.transpose(0, 2, 1)@D@U.transpose(0, 2, 1)
    return np.concatenate([R, (d-np.einsum('fij,j->fi', R, c))[..., None]], 2).astype('f')


class Fit:
    def __init__(self, v, q, W, X, M):
        self.v, self.B = v, W.shape[1]
        e = np.r_[q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]
        N = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(v),)*2).tocsr(); N = ((N+N.T) > 0).astype('f')
        self.N = (diags(1/np.asarray(N.sum(1)).ravel())@N).tocsr().astype('f')
        # The poses that differ most from each other.
        f = X[:, ::97].reshape(len(X), -1); near = np.linalg.norm(f-f.mean(0), axis=1); pick = []
        for _ in range(min(MOMENTS, len(X))):
            pick.append(near.argmax()); near = np.minimum(near, np.linalg.norm(f-f[pick[-1]], axis=1))
        x, m = X[np.sort(pick)], M[np.sort(pick)]
        # Where the helpers begin: groups of points that the bones leave behind in the same way, seen from the bone that moves each most.
        main = W.argmax(1); left = x-skinned(v, W, m)
        y = np.einsum('fvji,fvj->fvi', m[:, :, :, :3][:, main], left).transpose(1, 0, 2).reshape(len(v), -1)
        much = np.linalg.norm(y, axis=1)/np.sqrt(len(x))
        u = np.linalg.svd(y[::3].T@y[::3])[0]
        z = np.c_[v/6., y@u[:, :12]/np.sqrt(len(x))/.8]
        i = np.random.default_rng(1).choice(len(v), 6000, p=much**1.5/(much**1.5).sum())
        seat = kmeans2(z[i].astype('f8'), HELPERS, minit='++', seed=3, iter=30)[0]
        of = ((z[:, None]-seat[None])**2).sum(2).argmin(1)
        w = much+.01
        self.parent = np.array([np.bincount(main[of == h], minlength=self.B).argmax() for h in range(HELPERS)])
        self.place = np.array([w[of == h]@v[of == h]/w[of == h].sum() for h in range(HELPERS)])
        new = np.stack([brought(v[of == h], x[:, of == h], w[of == h]) for h in range(HELPERS)], 1)
        m, W = np.concatenate([m, new], 1), np.c_[W, np.zeros((len(v), HELPERS), 'f')]
        for _ in range(ROUNDS):
            W = self.shares(W, m, x)
            m = self.ways(W, m, x, 2)
        self.W, self.M = W, self.ways(W, np.concatenate([M, M[:, self.parent]], 1), X, 5)

    def shares(self, W, m, x, smooth=.05, near=(6, 7)):
        """The best shares of at most MOST joints at every point, not far from those of its neighbours."""
        v, B = self.v, self.B
        mean = self.N@W
        old = np.argsort(-(W[:, :B]+.5*mean[:, :B]), 1)[:, :near[0]]
        new = np.argsort(np.linalg.norm(v[:, None]-self.place[None], axis=2)-3*(W[:, B:]+mean[:, B:]), 1)[:, :near[1]]
        C = np.c_[old, B+new]; n = C.shape[1]; out = np.zeros_like(W)
        for a in range(0, len(v), 500):
            k = slice(a, a+500); c = C[k]
            P = np.einsum('fvcij,vj->vcfi', m[:, c][..., :3], v[k])+m[:, c][..., 3].transpose(1, 2, 0, 3)
            D = (P-x[:, k].transpose(1, 0, 2)[:, None]).reshape(len(c), n, -1)
            A = np.einsum('vci,vdi->vcd', D, D).astype('f8')/len(x)+smooth*np.eye(n)
            b = smooth*np.take_along_axis(mean[k], c, 1).astype('f8')

            def solve(on):                              # shares that sum to 1; whatever would be below 0 is left out
                for _ in range(8):
                    Q = np.where(on[:, :, None] & on[:, None], A, 0)+np.eye(n)*(~on)[:, None]; one = on.astype('f8')
                    s, t = np.linalg.solve(Q, (b*on)[..., None])[..., 0], np.linalg.solve(Q, one[..., None])[..., 0]
                    w = s+t*((1-(s*one).sum(1))/(t*one).sum(1))[:, None]
                    bad = on & (w < 1e-4)
                    if not bad.any():
                        break
                    on = on & ~bad
                return np.where(on, np.maximum(w, 0), 0)
            w = solve(np.ones((len(c), n), bool))
            w = solve((w >= np.sort(w, 1)[:, -MOST][:, None]) & (w > .004))
            np.put_along_axis(out[k], c, (w/w.sum(1, keepdims=True)).astype('f'), 1)
        return out

    def ways(self, W, m, x, rounds, hold=.02):
        """The best ways of the helpers for given shares, each held a little by the bone it hangs on."""
        m = m.copy(); v = self.v
        for _ in range(rounds):
            for h in range(HELPERS):
                j = self.B+h; i = np.flatnonzero(W[:, j] > .01)
                if len(i) < 6:
                    continue
                T = np.tensordot(m, np.where(np.arange(m.shape[1]) == j, 0, W[i]), (1, 1)); w = W[i, j]
                rest = x[:, i]-np.einsum('fijv,vj->fvi', T[:, :, :3], v[i])-T[:, :, 3].transpose(0, 2, 1)
                by = m[:, self.parent[h]]; by = np.einsum('fij,nj->fni', by[:, :, :3], v[i])+by[:, None, :, 3]
                k = hold*w.mean()**2
                m[:, j] = brought(v[i], (rest*w[None, :, None]+by*k)/(w*w+k)[None, :, None], w*w+k)
        return m


def joints():
    """Shares `W` of all joints at the points of the net of level 1, `parent` and `place` of the helpers, and their matrices `M` in the `frames` of every clip. Kept in out/."""
    text = repr((HELPERS, ROUNDS, MOMENTS, EVERY)).encode()+b''.join(p.read_bytes() for p in sorted(HERE.glob('*.py')) if p.name not in SKIP)
    text += b''.join((mesh.S.DRAWINGS/f).read_bytes() for f in ('poses.py', 'panda.py', 'skin.py', 'lines.json'))+b''.join(p.read_bytes() for p in sorted((HERE/'clips').glob('*.npz')))
    path = mesh.KEPT/f'joints_{hashlib.sha1(text).hexdigest()[:8]}.npz'
    if not path.exists():
        import animal
        import rig
        t = time.time()
        skin, coat, s, _ = animal.dress(mesh.PLAIN)
        r = rig.Rig(skin, coat, s.v, s.q, s.n)          # its weights are kept, so that the workers find them
        X, M = samples()
        used = np.unique(unwrap.coarser(s.q))
        W0 = bound(r, s.v)[used]
        f = Fit(s.v[used].astype('f'), np.searchsorted(used, unwrap.coarser(s.q)), W0, X, M)
        before, off = (np.linalg.norm(skinned(f.v, W, m)-X, axis=2)*10 for W, m in ((W0, M), (f.W, f.M)))
        of = np.repeat(list(CLIPS), [len(frames(k)) for k in CLIPS])
        print(f'{len(X)} poses, {HELPERS} helper joints, {MOST} bones a point: {off.mean():.2f} mm off, 99 of 100 points within {np.percentile(off[:, ::3], 99):.1f} mm, farthest {off.max():.0f}; the bones alone {before.mean():.1f} mm.',
              {k: round(float(off[of == k].mean()), 2) for k in CLIPS}, round(time.time()-t), 's', flush=True)
        for old in mesh.KEPT.glob('joints_????????.npz'):
            old.unlink()
        np.savez(path, W=f.W, parent=f.parent, place=f.place, M=f.M[:, f.B:], used=used, of=of, worst=off.max(0))
    return dict(np.load(path))


if __name__ == '__main__':
    work(int(sys.argv[1]), sys.argv[2]) if len(sys.argv) > 2 else joints()
