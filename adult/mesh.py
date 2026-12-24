"""The skin of the animal as a closed mesh, kept in out/skin.npz until the code that shapes it changes. Usage: mesh.py [STEP FACE]"""
import hashlib
import sys
import time
from pathlib import Path
import numpy as np
import shape as S
import grid

HERE = Path(__file__).resolve().parent
KEPT = HERE/'out'
STEP, FACE = .13, .065                                 # width of a cell on the body and on the head


def normals(v, q):
    n = np.cross(v[q[:, 2]]-v[q[:, 0]], v[q[:, 3]]-v[q[:, 1]])
    out = np.zeros_like(v)
    for i in range(4):
        for k in range(3):
            out[:, k] += np.bincount(q[:, i], n[:, k], len(v))
    return out/(np.linalg.norm(out, axis=1)[:, None]+1e-12), n


def build(step=STEP, face=FACE):
    text = b''.join((HERE/f).read_bytes() for f in ('shape.py', 'grid.py', 'mesh.py'))+b''.join((S.DRAWINGS/f).read_bytes() for f in ('panda.py', 'surface.py', 'lines.json'))
    path = KEPT/f'skin_{step}_{face}_{hashlib.sha1(text).hexdigest()[:8]}.npz'
    if path.exists():
        d = np.load(path)
        return d['v'], d['q']
    f = S.Skin()
    v, q = grid.surface(f, (-36, -11, -.6), (58, 11, 31.5), step, ((41.6, -10.6, 13.6), (57.6, 10.6, 30.6), face))
    # What does not hang together with the body is dropped.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(q)*4, bool), (q.ravel(), np.roll(q, -1, 1).ravel())), (len(v),)*2)
    _, lab = connected_components(g, directed=False)
    big = lab == np.bincount(lab).argmax()
    new = np.cumsum(big)-1
    q = new[q[big[q[:, 0]]]]; v = v[big]
    # The cells leave ripples: the body is smoothed more than the face, the edges of lids, lips and nostrils hardly.
    h = S.own(v*[1, 1, 1]); h[:, 1] = abs(h[:, 1])
    head = S.step((v[:, 0]-42)/2)
    edge = np.zeros(len(v))
    k = np.linalg.norm(h-S.Eye().mid, axis=1) < 1.
    edge[k] = .5
    edge = np.maximum(edge, .6*((h[:, 0] > 10.) & (abs(S.M.above(h)) < .25)))
    v = grid.relax(v, q, 14, np.maximum(.45*head, np.maximum(edge, .5*(v[:, 2] < .9))))
    KEPT.mkdir(exist_ok=True)
    for old in KEPT.glob(f'skin_{step}_{face}_*.npz'):
        old.unlink()
    np.savez(path, v=v, q=q)
    return v, q


if __name__ == '__main__':
    t = time.time()
    v, q = build(*map(float, sys.argv[1:3]))
    print(len(v), 'vertices', len(q), 'faces', round(time.time()-t, 1), 's')
