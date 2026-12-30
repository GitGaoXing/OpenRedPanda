"""The skin of the animal, kept in out/ until the code that shapes it changes. Usage: mesh.py [LEVEL]

`build` gives the skin itself, the net of topo.py; `even` a closed net of cells of one size over the same surface, on which rig.py works out how the skin moves.
"""
import hashlib
import sys
import time
from pathlib import Path
import numpy as np
import shape as S
import grid
import topo

HERE = Path(__file__).resolve().parent
KEPT = HERE/'out'
FINE, MIDDLE, PLAIN = 4, 3, 2                           # how often the cage is refined: for close-ups, for the whole animal, for real time


def normals(v, q):
    n = np.cross(v[q[:, 2]]-v[q[:, 0]], v[q[:, 3]]-v[q[:, 1]])
    out = np.zeros_like(v)
    for i in range(4):
        for k in range(3):
            out[:, k] += np.bincount(q[:, i], n[:, k], len(v))
    return out/(np.linalg.norm(out, axis=1)[:, None]+1e-12), n


def kept(name, files, make):
    """What `make` returns, a dictionary of names and nets: from out/ if the code and the drawings are the same as when it was made."""
    text = b''.join((HERE/f).read_bytes() for f in files)+b''.join((S.DRAWINGS/f).read_bytes() for f in ('panda.py', 'surface.py', 'mouth.py', 'skin.py', 'lines.json'))
    path = lambda name: KEPT/f'{name}_{hashlib.sha1(text).hexdigest()[:8]}.npz'
    if not path(name).exists():
        KEPT.mkdir(exist_ok=True)
        for other, (v, q) in make().items():
            for old in KEPT.glob(f'{other}_????????.npz'):
                old.unlink()
            np.savez(path(other), v=v, q=q)
    d = np.load(path(name))
    return d['v'], d['q']


def build(level=FINE, lean=False):
    name = 'lean' if lean else 'skin'                    # shape.Skin
    return kept(f'{name}_{level}', ('shape.py', 'muscles.py', 'topo.py', 'lips.py'), lambda: {f'{name}_{n}': net for n, net in enumerate(topo.build(S.Skin(lean), level)) if n > 1})


def even(step, face, lean=False):
    """`step`, `face`: width of a cell on the body and on the head."""
    def make():
        v, q = grid.surface(S.Skin(lean), (-36, -11, -.6), (58, 11, 31.5), step, ((41.6, -10.6, 13.6), (57.6, 10.6, 30.6), face))
        # What does not hang together with the body is dropped.
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        g = coo_matrix((np.ones(len(q)*4, bool), (q.ravel(), np.roll(q, -1, 1).ravel())), (len(v),)*2)
        _, lab = connected_components(g, directed=False)
        big = lab == np.bincount(lab).argmax()
        new = np.cumsum(big)-1
        q = new[q[big[q[:, 0]]]]; v = v[big]
        # The cells leave ripples.
        head = S.step((v[:, 0]-42)/2)
        return {name: (grid.relax(v, q, 14, np.maximum(.45*head, .5*(v[:, 2] < .9))), q)}
    name = f'{"lean" if lean else "even"}_{step}_{face}'
    return kept(name, ('shape.py', 'grid.py', 'mesh.py'), make)


if __name__ == '__main__':
    t = time.time()
    v, q = build(*map(int, sys.argv[1:2]))
    print(len(v), 'vertices', len(q), 'faces', round(time.time()-t, 1), 's')
