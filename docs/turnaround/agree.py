"""Do the three drawn views show one animal? Every part is measured in each pair of views along the axis they share."""
import sys
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))
import numpy as np, panda as A
import earmove
earmove.place()                                 # the drawings show the ears at rest
v = {k: dict(A.parts(k)) for k in A.VIEWS}
worst = 0
rows = [('side', 'front', 1, 1, 'height'), ('side', 'top', 0, 0, 'length'), ('front', 'top', 0, 1, 'width')]
for a, b, i, j, what in rows:
    for n in v[a]:
        if n in v[b]:
            p, q = v[a][n].bounds, v[b][n].bounds
            d = max(abs(p[i]-q[j]), abs(p[i+2]-q[j+2]))*10
            worst = max(worst, d)
            if d > .5: print(f'{what:6s} {n:6s} {a} {p[i]:.2f}..{p[i+2]:.2f}  {b} {q[j]:.2f}..{q[j+2]:.2f}  differs {d:.1f} mm')
for n in v['bottom']:            # the view from below: same length as the side view, same width as the view from above
    q = v['bottom'][n].bounds
    d = []
    if n in v['side']: d.append(max(abs(v['side'][n].bounds[k]-q[k]) for k in (0, 2)))
    if n in v['top']: d.append(min(max(abs(v['top'][n].bounds[1]-a), abs(v['top'][n].bounds[3]-b)) for a, b in ((q[1], q[3]), (-q[3], -q[1]))))
    for e in d:
        worst = max(worst, e*10)
        if e > .05: print('bottom', n, 'differs %.1f mm' % (e*10))
print('largest difference between two views, mm:', round(worst, 1))
out = A.outline
import json
for n, limb in A.JOINTS.items():
    from shapely.geometry import Point
    for view in A.VIEWS:
        body = out(view)
        for name, q in limb:
            c = Point(A.flat(q, view)[0])
            if not body.contains(c): print('joint outside the outline:', n, name, view)
    L = [np.linalg.norm(np.subtract(b[1], a[1])) for a, b in zip(limb, limb[1:])]
    print(n, 'bone lengths', np.round(L, 1))
print('shoulder to hip', round(float(np.linalg.norm(np.subtract(A.JOINTS['fore'][1][1], A.JOINTS['hind'][0][1])[[0, 2]])), 1))
print('mirror: head, front view', round(v['front']['head'].symmetric_difference(__import__('shapely').affinity.scale(v['front']['head'], -1, 1, origin=(0, 0))).area, 4))
