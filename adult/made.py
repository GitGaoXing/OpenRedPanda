"""The clips that were made in Blender and read back by take.py: clips/NAME.npz, as clips like those of motion.py."""
from functools import lru_cache
from pathlib import Path
import numpy as np

KEPT = Path(__file__).resolve().parent/'clips'


class Controls:
    """What every control said in the file, so that the clip stands on the controls again when the file is made anew (as controls.Values)."""
    def __init__(self, d):
        self.out = {tuple(k.split('|')[1:]): d[k] for k in d if k[:4] == 'ctl|'}


def clip(path):
    from motion import Clip, camera
    d = dict(np.load(path))
    n, rate = len(d['bones']), int(d['rate'])

    @lru_cache(4)
    def pose(i):
        import posed
        from rig import Face
        b = posed.Posed(dict(zip(posed.BONES, d['bones'][i])), d['digits'][i])
        for name, group in (('food', 'apple'), ('twigs', 'twig')):
            some = [d[k][i] for k in sorted(d) if k.startswith(f'food_{group}')]
            if some:
                setattr(b, name, some)
        plain = lambda a: float(a) if np.ndim(a) == 0 else tuple(plain(x) for x in a)
        return b, Face(**{k: plain(d[f'face_{k}'][i]) for k in Face.__dataclass_fields__}), (0, 0, 0)

    def at(t):
        i = round(t*rate)
        return pose(i % (n-1) if d['loops'] and n > 1 else min(max(i, 0), n-1))
    # The camera takes in the whole animal in every frame.
    p = d['bones'][:, :, :, 3]+np.einsum('nbij,bj->nbi', d['bones'][:, :, :, :3], _places())
    low, high = p.min((0, 1)), p.max((0, 1))
    long, tall = float(np.linalg.norm((high-low)[:2]))+16, float(high[2])+18
    out = Clip((n-1)/rate, at, lambda t: camera(60, 8, (*(low+high)[:2]/2, tall/2-3), max(long, tall), max(long, tall)*.8), rate=rate, loops=bool(d['loops']))
    out.controls, out.title = Controls(d), str(d['title'])
    return out


def _places():
    """A point of every bone in the standing pose."""
    import posed
    import poses as P
    import rig
    m = {**dict(zip(posed.BONES, P.SPINE[1:8])), 'head': P.SKULL}
    for k, s in ((1, 'L'), (-1, 'R')):
        for names, chain in ((('blade', 'upperarm', 'forearm', 'hand', 'fingers'), P.FORE), (('thigh', 'shin', 'foot', 'toes'), P.HIND)):
            m.update({f'{a}.{s}': np.asarray(q)*[1, k, 1] for a, q in zip(names, chain)})
    _, tail, _ = rig.tail_frames(P.standing())
    m.update({f'tail{i+1:02}': q for i, q in enumerate(tail)})
    return np.array([m[k] for k in posed.BONES])


def clips():
    return {p.stem: clip(p) for p in sorted(KEPT.glob('*.npz'))}
