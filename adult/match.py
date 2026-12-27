"""Measures where a high quality still is brighter or redder than the same picture of the game page, and carries it over to the picture of the coat: match.npz, which baked.py uses.

    match.py STILLS PICTURES        two folders, each with A.png, B.png and D.png, the views below

Needed only when the light changes (web/pelt.js, web/game.js) or the way the hairs are baked. What match.npz holds goes into the measure, so a second or third round with new pictures comes closer.
    still:   film.py still STILLS/A.png idle@.5 VIEW PIXELS 48                      with VIEW as `62,4,50,0,20,32,26`
    picture: await game.shot(1, 'idle', .5, 62, 4, [50, 0, 20], 32, 26, PIXELS)     in the console of the game page; it returns the picture as a blob
Only stills taken from near the lamp count: the lamps of the stills stand still, those of the page go with the camera.
"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
import baked
import film
import fur
import mesh
import motion
import unwrap

VIEWS = dict(A=(62, 4, (50, 0, 20), 32, 26, 34), B=(90, 4, (50, 0, 20), 32, 26, 34), D=(62, 6, (14, 0, 17), 78, 46, 16))      # degrees round and up, centre, width, height in centimetres, pixels in one
N = 512


def read(path, size=None):
    a = Image.open(path).convert('RGB')
    return fur.linear(np.asarray(a if size in (None, a.size) else a.resize(size))).astype('f')


def compared(stills, pictures, p, n, along, had):
    """What was seen: face, logarithm of still against picture for each colour, weight. The other side of the animal is the mirror of this one."""
    out = []
    for name, (az, el, mid, wide, high, px) in VIEWS.items():
        a = read(stills/f'{name}.png'); b = read(pictures/f'{name}.png', a.shape[1::-1]); a, b = (np.dstack([gaussian_filter(z[..., k], (.2 if px > 20 else .3)*px) for k in range(3)]) for z in (a, b))
        az, el = np.radians((az, el)); to = np.array([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)]); right = np.array([-np.cos(az), np.sin(az), 0]); up = np.cross(to, right)
        for side in (1, -1):
            q = p*[1, side, 1]-mid; i, j, far, see = ((high/2-q@up)*px).astype(int), ((wide/2+q@right)*px).astype(int), q@to, (n*[1, side, 1])@to
            on = (i >= 0) & (i < a.shape[0]) & (j >= 0) & (j < a.shape[1]) & (see > .3)
            step = 10 if px < 20 else 20; front = np.full((a.shape[0]//step+1, a.shape[1]//step+1), -1e9); np.maximum.at(front, (i[on]//step, j[on]//step), far[on]); on[on] = far[on] >= front[i[on]//step, j[on]//step]-3.5
            on = np.flatnonzero(on); more = np.log((a[i[on], j[on]]+.004)/(b[i[on], j[on]]+.004))
            w = see[on]**2*(.5 if name == 'D' else np.clip((along[on]-32)/10, 0, 1)); out.append((on, more+had[on], w))
        print(name, 'still against picture, r g b', np.exp(np.median(more, 0)).round(2))
    on, more, w = (np.concatenate(a) for a in zip(*out)); k = w > 1e-3
    return on[k], more[k], w[k]


def main(stills, pictures):
    x = film.Actor(10, mesh.PLAIN); s = x.s; v = np.asarray(x.rig.place(*motion.CLIPS['idle'].at(.5)[:2])[0]); n = mesh.normals(v, s.q)[0]
    p = (v+n*(.8*x.coat.depth)[:, None])[s.q].mean(1); n = n[s.q].mean(1); n /= np.linalg.norm(n, axis=1)[:, None]; rest = s.v[s.q].mean(1)
    at = unwrap.places(s.q).mean(1); at = tuple((np.c_[1-at[:, 1], at[:, 0]]*N).astype(int).clip(0, N-1).T)
    had = np.log(np.load(baked.MATCH)['much'].astype('f')[at]); coat = fur.linear(baked.pictures()[0][..., :3]).astype('f')@baked.LUM
    tone = np.log(np.asarray(Image.fromarray(coat).resize((N, N), Image.BOX))[at]+.01)
    seen, more, w = compared(Path(stills), Path(pictures), p, n, rest[:, 0], had)
    # Smooth along the body and among fur of like colour: black, brown and the two colours of the rings each for itself.
    key = lambda far, much: np.c_[rest[:, 0]/far, abs(rest[:, 1])/far, rest[:, 2]/far, tone*much]

    def look(far, many):
        q = key(far, 4); d, i = cKDTree(q[seen]).query(q, k=many, workers=4); g = w[i]*np.exp(-.5*(d/np.maximum(1, d[:, many//4, None]))**2)+1e-9
        return (more[i]*g[..., None]).sum(1)/g.sum(1)[:, None]
    steps = np.linspace(tone.min(), tone.max(), 60); g = w*np.exp(-.5*((tone[seen]-steps[:, None])/.15)**2)+1e-12; alike = g@more/g.sum(1)[:, None]
    alike = np.stack([np.interp(tone, steps, alike[:, k]) for k in range(3)], 1)           # what was seen nowhere near goes by fur of the same colour, wherever it is
    q = key(1, 6); sure = np.clip((4.5-cKDTree(q[seen]).query(q, k=12, workers=4)[0][:, -1])/2.5, 0, 1)[:, None]; head = np.clip((rest[:, 0]-38)/8, 0, 1)[:, None]
    wide = look(13., 1500); body = wide+((look(6., 500)-wide)@[.35, .5, .15])[:, None]
    out = np.clip(sure*(head*look(1., 120)+(1-head)*body)+(1-sure)*alike, np.log(.4), np.log(6.))
    for _ in range(2):                                  # no steps along the body; the face keeps its fine differences
        q = np.c_[rest/2.6, tone/.45]; d, i = cKDTree(q).query(q, k=220, workers=4); g = np.exp(-.5*(d/np.maximum(d[:, 73, None], .35))**2); keep = np.clip((rest[:, 0]-45.5)/2, 0, 1)[:, None]
        out = keep*out+(1-keep)*(out[i]*g[..., None]).sum(1)/g.sum(1)[:, None]
    much, many = np.zeros((N, N, 3)), np.zeros((N, N)); np.add.at(much, at, out); np.add.at(many, at, 1)
    much = (much/np.maximum(many, 1)[..., None])[tuple(distance_transform_edt(many == 0, return_distances=False, return_indices=True))]
    much = np.exp(np.dstack([gaussian_filter(much[..., k], 1.) for k in range(3)])); print('5, 50, 95 of 100:', np.percentile(much.reshape(-1, 3), [5, 50, 95], 0).round(2).tolist())
    np.savez_compressed(baked.MATCH, much=much.astype('f2'))


if __name__ == '__main__':
    main(*sys.argv[1:])
