"""Lay the lines of the drawings over a picture made by animal.py. Usage: lines.py PICTURE VIEW OUT"""
import sys
import numpy as np
from PIL import Image, ImageDraw
import animal
import mesh
import sheet as D
from shape import A, H, back

MARKS = dict(eye=1, brow=1, cheek=1, tear=1, muzzle=1, nose=1, lid=1, fawn=1, mouth=0, underlip=0, ear_band=0, ear_lock=1, ear_root=0)


def draw(path, view, out):
    im = Image.open(path).convert('RGB')
    v, _ = mesh.build(*((mesh.STEP, mesh.FACE) if view in animal.HEADS else (.2, .11)))
    right, up, to, c, wide, high, *_ = animal.look(view, v)
    k = im.width/wide
    at = lambda p: [tuple(q) for q in np.c_[im.width/2+(p-c)@right*k, im.height/2-(p-c)@up*k]]
    d = ImageDraw.Draw(im)
    for name, closed in MARKS.items():
        for s in (1, -1):
            if to[1]*s < -.2 or (name == 'ear_root' and to[0] > .5):
                continue
            q = at(back(H[name])*[1, s, 1])
            d.line(q+q[:1]*closed, fill=(0, 230, 255), width=2)
    flat = dict(face='front', front='front', side='side', profile='side', top='top').get(view)
    if flat:
        i, j, sign = A.VIEWS[flat]
        for g in (D.shapes(flat)['body'], D.shapes(flat)['head']):
            for g in getattr(g, 'geoms', [g]):
                p = np.zeros((len(g.exterior.coords), 3)); p[:, [i, j]] = np.array(g.exterior.coords)
                d.line(at(p), fill=(60, 255, 60), width=2)
    im.save(out)


if __name__ == '__main__':
    draw(*sys.argv[1:4])
