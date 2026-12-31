"""Three test sheets for the skeleton and the length of the legs: a walk in eight pictures, the upright threat and standing still. Only joints turn (poses.py); every length is that of panda.py.
Usage: action.py   writes 8-walk, 9-threat and 10-idle (svg and png) beside itself."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from shapely import affinity
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union
import panda as A
import earmove
if __name__ == '__main__':                       # the drawings show the ears at rest
    earmove.place()
import poses as P
import sheet as S
from sheet import BONE, DARK, GUIDE, INK, PALE, RUST, SOFT, WHITE, Sheet, cut, edge

FAR, FARBONE = '#b9afa9', '#5f86a8'
BORDER = S.curve(S.BORDER, 120)[::-1]
NAMES = dict(hindL='左后', foreL='左前', hindR='右后', foreR='右前')
SEEN = dict(side=P.SIDE, front=P.FRONT)


def belly():
    """The black part of every ring of the trunk: from the border on one flank under the belly to the border on the other."""
    out = []
    for q in P.TRUNK:
        z = np.interp(q[0, 0], BORDER[:, 0], BORDER[:, 1])
        if q[0, 0] < BORDER[0, 0]:
            z = -9
        r = q[q[:, 1] >= 0]
        r = r[np.argsort(r[:, 2])]
        z = max(z, r[0, 2]+.01)
        h = np.linspace(r[0, 2], min(z, r[-1, 2]), 9)
        w = np.interp(h, r[:, 2], r[:, 1])
        half = np.c_[np.full(9, q[0, 0]), w, h]
        out.append(np.r_[half[::-1], half*[1, -1, 1]])
    return np.array(out)


def soften(shape, width=.35, step=.08):
    """The outline without the small corners that single rings and balls leave: a running mean along it, `width` cm wide."""
    out = []
    for g in S.each(shape):
        if g.geom_type != 'Polygon' or g.area < .5:
            out.append(g); continue
        n = max(int(g.exterior.length/step), 40)
        q = np.array([g.exterior.interpolate(i/n, normalized=True).coords[0] for i in range(n)])
        out.append(Polygon(gaussian_filter1d(q, width/step, axis=0, mode='wrap')).buffer(0))
    return unary_union(out)


def dark(leg, V):
    """The black part of a leg: below the border."""
    b, paw = leg.solid
    k = leg.black
    return unary_union([P.shadow(b.part(k), V), P.shadow(paw, V)]).buffer(.5).buffer(-1).buffer(.5)


def tail(s, b, V, start=-1, line=True):
    """`start`: how far from its joint the tail shows; before that it is part of the back. Without `line` the outline is left to the body."""
    shape = soften(P.shadow(b.tail[b.way > start], V)) if start < 0 else P.shadow(b.tail[b.way > start], V)
    s.fill(shape, RUST)
    edges = sorted({3.5, *[c+e*S.RINGWIDE/2 for c, _ in S.TAILRINGS for e in (-1, 1)], *np.linspace(*S.DUSK, 13)})
    eye = V[2]*(1 if abs(V[2][0]) > .5 else -1)                # the side and the top view are drawn mirrored, with the nose to the left
    n = np.gradient(b.tail_line, axis=0); n /= np.linalg.norm(n, axis=1, keepdims=True)
    f = eye-(n@eye)[:, None]*n; f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-6)          # the side of the tail that is turned to the eye
    r, u = np.linalg.norm(b.tail[:, 0]-b.tail_line, axis=1)*1.12, np.linspace(-np.pi/2, np.pi/2, 13)
    half = b.tail_line[:, None]+r[:, None, None]*(np.cos(u)[None, :, None]*(f+.08*n)[:, None]+np.sin(u)[None, :, None]*np.cross(n, f)[:, None])       # each ring bulges a little towards the tip, as on the turnaround sheet
    s.fill(P.shadow(b.tail[b.way >= edges[-1]], V).intersection(shape), S.coat(edges[-1]+1e-3))
    rows = list(zip(edges, edges[1:]+[None]))
    for a, e in rows if n[len(n)//2]@eye > -.3 else rows[::-1]:          # what is nearer to the eye is painted last
        k = np.flatnonzero((b.way >= a) & (b.way <= (99 if e is None else e+.25)))
        g = P.band(half[k[::2] if len(k) > 8 else k], V).buffer(.03)
        s.fill(g.intersection(shape), S.coat(a+1e-3 if e is None else (a+e)/2))
    if n[len(n)//2]@eye < -.3:                      # seen from the front the far end shows below the rings
        s.fill(shape.difference(P.shadow(b.tail[b.way <= edges[-13]], V).buffer(.03)), DARK)
    if line:
        s.line(edge(shape), INK, 2.2*s.k/22+.5)


def carried(shape, b, view):
    """A shape in the measure of the head, as large and where the head of this pose is."""
    old, new = A.flat(b.head.old, view)[0], A.flat(b.head.new, view)[0]
    shape = affinity.scale(shape, A.SIZE, A.SIZE, origin=tuple(old))
    shape = affinity.rotate(shape, np.degrees(np.arctan2(b.head.R[2, 0], b.head.R[0, 0])), origin=tuple(old))
    return affinity.translate(shape, *(new-old))


def head(s, b, view, body=None):
    """The head of the turnaround sheet, moved and turned as a whole. Its edge is not drawn where it lies inside `body`."""
    if body is not None:                            # the body as the head sees it
        old, new = A.flat(b.head.old, view)[0], A.flat(b.head.new, view)[0]
        body = affinity.translate(body, *(old-new))
        body = affinity.rotate(body, -np.degrees(np.arctan2(b.head.R[2, 0], b.head.R[0, 0])), origin=tuple(old))
        body = affinity.scale(body, 1/A.SIZE, 1/A.SIZE, origin=tuple(old))
    k, at, n = s.k, s.at, len(s.out)
    s.k, s.at = 22, (0, 0)
    p = S.of_head(S.shapes(view), view)
    h = p['head']
    if view == 'side':
        nape = S.curve(A.flat(S.NAPE, view), 80)
        low = A.resized(Polygon([*S.BORDER, (-3, 16), (-3, -1), (60, -1), (60, 16.4), (47.6, 18)]).buffer(0), view, 1/A.SIZE)
        s.fill(h.intersection(low).intersection(unary_union([box(nape[:, 0].min(), -9, 60, 17.2), Polygon(np.r_[nape, [(60, 12.0), (60, 31)]]).buffer(0).buffer(.1)])), DARK)               # throat and underside of the jaw; behind the nape the body has its own colours
        s.fill(h.intersection(Polygon(np.r_[nape, [(60, 12.0), (60, 31)]]).buffer(0)), PALE)
        s.hair(LineString(nape[24:]), lambda _: (-.7, -.7), 1.0, .5, .24, SOFT, 1.2, Polygon(np.r_[nape, [(60, 12.0), (60, 31)]]).buffer(0))
        m = S.ahead(view, 'muzzle', h)
        s.fill(m, WHITE); s.line(cut(edge(m), h.buffer(-.12)), SOFT, 1.1)
        s.line(cut(edge(h), box(45, -20, 70, 60), None if body is None else body.buffer(-.1)), INK, 3)
    else:
        s.fill(h, PALE)
        m, chin = S.muzzle_front()
        white = unary_union([m, chin]).buffer(.15).buffer(-.15)
        s.fill(white, WHITE); s.line(edge(white), SOFT, 1.1)
        s.line(cut(edge(h), None, unary_union([A.white(view, i) for i in (1, -1)])), INK, 2.6)
    for i in ((1,) if view == 'side' else (1, -1)):
        S.face(s, view, i)
    S.nose(s, view, h)
    for i in ((1,) if view == 'side' else (1, -1)):
        S.ear(s, view, i, p)
    old = s.px(A.flat(b.head.old, view))[0]
    turn = np.degrees(np.arctan2(b.head.R[2, 0], b.head.R[0, 0])) if view == 'side' else 0
    group = ''.join(s.out[n:]); del s.out[n:]
    s.k, s.at = k, at
    new = s.px(A.flat(b.head.new, view))[0]
    s.out.append(f'<g transform="translate({new[0]:.1f} {new[1]:.1f}) scale({k/22*A.SIZE:.4f}) rotate({turn:.2f}) translate({-old[0]:.1f} {-old[1]:.1f})">{group}</g>')


def bones(s, b, view, wide=3.2, near=('L', 'R')):
    V = SEEN[view][:2].T
    face = b.outline('head', SEEN[view]) if view == 'front' else Polygon()       # from the front the bones behind the face are only hinted at
    s.line(cut(LineString(b.line@V), None, face), BONE, wide)
    s.line(cut(LineString(b.tailbones()@V), None, face), BONE, wide*.8)
    for name, g in sorted(b.legs.items(), key=lambda t: t[0][-1] in near):
        c = BONE if name[-1] in near else FARBONE
        q = g.joints@V
        s.line(cut(LineString(q), None, face), c, wide*(1 if name[-1] in near else .8), '' if name[-1] in near else '7 6')
        s.line(cut(LineString(q), face) if not face.is_empty else LineString(), c, wide*.7, '4 7', .6)
        for p in q:
            s.dot(p, wide*1.35, c, hollow=True)


def lifted(b):
    """Whether the hands are up."""
    return b.legs['foreL'].joints[3][2] > b.legs['foreL'].joints[2][2]+5


def forearm(leg, V):
    """Forearm and hand alone: everything beyond the elbow."""
    b, paw = leg.solid
    k = P.LEGS['fore'][0][:, 2] < 10.0
    return unary_union([P.shadow(b.part(k), V), P.shadow(paw, V)]).buffer(9).buffer(-9)        # one tapering limb from elbow to hand, as on standing cats


def sleek(shape, a, z, width=3.2, step=.15):
    """The outline from a to z, the short way round (crown, nape, back, root of the tail), as one smooth line: long fur does not show the single joints under it."""
    ring = LineString(shape.exterior.coords)
    n = int(ring.length/step)
    q = np.array([ring.interpolate(k/n, normalized=True).coords[0] for k in range(n)])
    i, j = (int(np.linalg.norm(q-p, axis=1).argmin()) for p in (a, z))
    if (j-i) % n > n/2:
        q, i, j = q[::-1], n-1-i, n-1-j
    q = np.roll(q, -i, 0)
    m = (j-i) % n
    k = int(4*width/step)
    line = q[:m+1]
    long = np.vstack([2*line[0]-line[k:0:-1], line, 2*line[-1]-line[-2:-k-2:-1]])
    w = np.exp(-.5*(np.arange(-k, k+1)*step/width)**2); w /= w.sum()
    soft = np.c_[np.convolve(long[:, 0], w, 'valid'), np.convolve(long[:, 1], w, 'valid')]
    t = np.clip(np.minimum(np.arange(m+1), m-np.arange(m+1))*step/4, 0, 1)[:, None]
    q[:m+1] = line+(soft-line)*t*t*(3-2*t)
    return Polygon(q).buffer(0)


def claws(s, b, n, fill=DARK, line=INK):
    """Toes and claws of one foot from the left side, moved with the foot and with its toes, which roll over the tip of the sole."""
    g, kind, k = b.legs[n], n[:4], 1 if n[-1] == 'L' else -1

    def put(q, y):
        q = np.asarray(q, float)
        p = np.c_[q[:, 0], np.full(len(q), k*y), q[:, 1]]
        w = np.clip((p[:, 0]-P.TIP[kind][0]+1.4)/2.2, 0, 1)[:, None]
        return ((1-w)*g.frames[3](p)+w*g.toes(p))@SEEN['side'][:2].T
    S.toes(s, 'side', k, kind, put=put, fill=fill, line=line, width=max(s.k/22, .55))


THROAT = [(-6.2, -.9), (-5.5, -2.5), (-4.98, -4.4), (-4.68, -6.6), (-4.55, -9.)]          # outline of the throat of the raised pose, counted from the tip of the nose, after the 3D model


def paint(s, b, view):
    """The coat, from the back to the front."""
    V, w = SEEN[view], 2.2*s.k/22+.5
    for n, g in b.legs.items():
        g.black = P.LEGS[n[:4]][0][:, 2] < ((12.0 if lifted(b) else 13.2) if n[:4] == 'hind' else 13.0)
    black, trunk = P.band(P.move(P.stretched(BELLY, *b.neck), WEIGHTS, b.back+[b.head])[STUB], V), P.shadow(b.trunk[STUB], V)
    if view != 'side' or lifted(b):
        tail(s, b, V, 8.4 if view == 'side' else -1)
    if view == 'side':
        raised = lifted(b)
        for n in ('foreR', 'hindR'):
            g = soften(dark(b.legs[n], V).buffer(.8).buffer(-.8), .4); s.fill(g, FAR); s.line(edge(g), SOFT, w*.6)
            if not raised or n[:4] == 'hind':
                claws(s, b, n, FAR, SOFT)
        skull, root = carried(A.head('side'), b, 'side'), P.shadow(b.tail[(b.way > 1) & (b.way < 9)], V)
        torso = unary_union([trunk, skull]).buffer(2).buffer(-2)
        if raised:                                      # the back of the head, hidden by the neck on four feet, is round and runs into the nape
            x = (b.head(A.grown(A.HEAD+[3.5, 0, 0]))@V[:2].T)[0]
            behind = box(min(x, x-99*V[0, 0]), -9, max(x, x-99*V[0, 0]), 999)
            skull = unary_union([skull.difference(behind.buffer(-.05)), skull.buffer(-3.4).buffer(3.4)])
            torso = unary_union([trunk.buffer(-3).buffer(3), skull])
            torso = unary_union([torso.buffer(2).buffer(-2), torso.buffer(9).buffer(-9).intersection(behind)])
        fill = torso.difference(unary_union([trunk, skull]))
        nose = b.head(A.grown([A.TIP, 0, A.HEAD[2]-7]))@V[:2].T
        throat = [g for g in S.each(fill) if g.area > .02 and not (raised and g.centroid.within(behind)) and b.chest.R[:, 2]@(np.array([g.centroid.x, 0, g.centroid.y])-b.line[5]) < 0]       # hair between chin and chest is black
        near = [b.outline(n, V) for n in ('hindL', 'foreL')]
        own = [soften(dark(b.legs[n], V).buffer(.8).buffer(-.8), .4) for n in ('hindL', 'foreL')]
        if not raised:                                  # on the trunk the border is that of the table, whatever leg lies there
            own = [g.difference(trunk.difference(black)) for g in own]
        if raised:
            shoulder = b.legs['foreL'].solid[0].part(~b.legs['foreL'].black)
            near[1] = P.shadow(shoulder, V)
        whole = unary_union([torso, root, *near]).buffer(1.6).buffer(-1.6)
        if raised:
            whole = unary_union([whole.buffer(2).buffer(-4).buffer(2), whole.intersection(box(-99, -9, 99, 9)), skull, root])
            whole = sleek(whole, b.head(A.grown(A.HEAD+[3.4, 0, 2.6]))@V[:2].T, max(b.tail[np.searchsorted(b.way, 9.)]@V[:2].T, key=lambda q: q[1]))
            jut = nose+S.curve([(4, -1.6), (-3.4, -1.6), (-6.2, -.9)], 30)            # loose skin and fur fill the corner between chin and chest: from under the jaw the throat runs into the chest in one line
            jut = Polygon(np.vstack([jut, nose+S.curve(THROAT, 40), nose+np.array([(4, THROAT[-1][1])])]))
            whole = whole.difference(jut.buffer(0).difference(skull))
            kink = S._point(nose+THROAT[-1]).buffer(2.6)
            whole = whole.difference(kink).union(soften(whole, .7).intersection(kink)).buffer(.03).buffer(-.03)
            whole = whole.union(P.shadow(b.tail[(b.way > 8.4) & (b.way < 9)], V))
        else:                                           # body and tail have one outline
            whole = soften(whole.buffer(-1).buffer(1)).union(skull)
            tip = soften(P.shadow(b.tail, V))
            joined = unary_union([whole, tip])
            fills = lambda r: [g for g in S.each(joined.buffer(r).buffer(-r).difference(joined)) if g.distance(tip) < .02 and g.distance(whole) < .02 and g.area > .003]
            z = (b.tail_line[0]@V[:2].T)[1]
            web = unary_union([g for g in fills(1.5) if g.centroid.y < z]).buffer(.05)          # the fur that fills the corner under the root of the tail
            over = unary_union([g for g in fills(25) if g.centroid.y > z and g.area < 6]).buffer(.05)            # back and tail run into each other
            joined = unary_union([joined, web, over])
            face = skull.buffer(.3)
            tailed = unary_union([soften(joined, .25).difference(face), joined.intersection(face)]).buffer(.02).buffer(-.02)
            whole = whole.union(over)
        s.fill(whole if raised else tailed, RUST)
        chin = b.head(A.grown(A.HEAD+[7.5, 0, -8.6]))@V[:2].T            # everything in front of the chest and under the chin is throat
        rest = whole.difference(unary_union([torso, root]).buffer(.02))
        throat += [g for g in S.each(rest) if g.centroid.distance(S._point(chin)) < 7 and g.centroid.y < chin[1]+.5]
        if not raised:
            throat.append(rest.intersection(box(b.line[5][0], -9, 99, chin[1]+3)))
        fur = unary_union([black, *throat, own[0], *([] if raised else own[1:]), near[0].difference(torso.buffer(.2)), *([] if raised else [near[1].difference(torso.buffer(.2))])]).buffer(1.8).buffer(-1.8)
        if raised:                                      # no corner where the black of the thigh ends under the tail
            rear = box(-99, -9, (b.legs['hindL'].joints[0]@V[:2].T)[0]-1, 99)
            fur = unary_union([fur.difference(rear), fur.intersection(whole).buffer(-1.5).buffer(1.5).intersection(rear), fur.intersection(rear).intersection(box(-99, -9, 99, (b.legs['hindL'].joints[0]@V[:2].T)[1]-8))])
        else:                                           # it ends under the tail, as on the turnaround sheet
            fur = unary_union([fur.buffer(.8).buffer(-1.5).buffer(.7), fur.intersection(box(-99, -9, 99, 15)), *own])
            fur = unary_union([fur.difference(P.shadow(b.tail, V).buffer(-.1)), web]).buffer(1.2).buffer(-1.5).buffer(.3).union(fur.intersection(box(-99, -9, 99, 15)))
            x, y = b.tail_line[0]@V[:2].T               # the border runs as one soft line: the empty page below counts as black while it is smoothed
            under = P.shadow(b.tail, V).buffer(-.1)
            below = unary_union([box(-99, -20, 99, 15), box(x-6, -20, x+5, y-1)]).difference(tailed)
            fur = unary_union([soften(unary_union([fur, below]).difference(under).buffer(-.4).buffer(.4), .8).intersection(tailed).difference(under), fur.intersection(box(-99, -9, 99, 12.6))]).buffer(.02)
            tail(s, b, V, line=False)
        s.fill(fur.intersection(whole if raised else tailed), DARK)
        s.line(cut(edge(whole), None, P.shadow(b.tail[b.way > 8.4], V).buffer(-.03)) if raised else edge(tailed), INK, w)
        s.line(cut(edge(unary_union(own if not raised else own[:1])), torso.buffer(-.3).intersection(fur.buffer(-.4))), INK, w*.5, opacity=.55)
        for n in ('hindL',) if raised else ('hindL', 'foreL'):
            claws(s, b, n)
        head(s, b, view, whole)
        if raised:
            s.line(edge(whole).intersection(S._point(b.head(A.grown(A.HEAD+[4.2, 0, 2.7]))@V[:2].T).buffer(1.6)), INK, w)     # the crown behind the ear
        if raised:                                      # a raised arm is nearer to the eye than the head
            low, elbow = forearm(b.legs['foreL'], V), b.legs['foreL'].joints[2]@V[:2].T
            fore = unary_union([low, own[1].intersection(box(-99, elbow[1], 99, 999))]).buffer(-.8).buffer(1.6).buffer(-.8)
            s.fill(low.union(fore.intersection(box(elbow[0], -9, elbow[0]+99, 999))), DARK)          # behind the forearm nothing of the upper arm shows
            on = fur.intersection(whole).difference(skull).buffer(-.3)
            s.line(cut(edge(low), on), INK, w*.5, opacity=.55)              # black fur on black fur shows little of an edge
            claws(s, b, 'foreL')
            s.line(cut(edge(low), None, on), INK, w)    # the forearm reads as a limb of its own, the upper arm stays under the fur of the chest
        return
    legs = {n: b.outline(n, V).buffer(.6).buffer(-.6) for n in ('hindR', 'hindL')}
    legs |= {n: forearm(b.legs[n], V) for n in ('foreR', 'foreL')}                    # the upper arm stays inside the outline of the chest
    torso = trunk.buffer(.8).buffer(-.8)
    whole = unary_union([torso, *legs.values()])
    whole = whole.union(whole.buffer(3).buffer(-3).intersection(box(-99, b.line[1][2]-6, 99, b.legs['foreL'].joints[2][2]))).union(whole.buffer(7).buffer(-7).intersection(box(-99, b.legs['foreL'].joints[2][2]-9, 99, b.legs['foreL'].joints[2][2]))).buffer(.7).buffer(-1.4).buffer(.7)      # long fur fills armpits and groins
    if lifted(b):                                       # the neck is narrow between raised arms: a gap in the shape of a V sets each forearm off from the head
        for n in ('foreR', 'foreL'):
            m, limb = (1 if n[-1] == 'L' else -1), legs[n].buffer(-.2).buffer(.2)
            tip = b.legs[n].joints[2][2]+6.7
            inner = [min(abs(x) for x, _ in limb.intersection(box(-99, z-.05, 99, z+.05)).envelope.exterior.coords) for z in np.arange(tip, tip+6.1, .5)]
            gap = Polygon([(m*6.9, tip+6), (m*6.8, tip+3), (m*(inner[0]-.35), tip)]+[(m*x, z) for x, z in zip(inner, np.arange(tip, tip+6.1, .5))])
            whole = whole.difference(gap.buffer(0).difference(limb))
        whole = whole.buffer(.3).buffer(-.3)
        for n in ('foreR', 'foreL'):                    # the forearm runs into the chest in one slope, no bulge outside the elbow (red strokes of the review, drawn when the elbow lay closer to the ribs; from the joint, outwards and up)
            m, e = (1 if n[-1] == 'L' else -1), b.legs[n].joints[2]@V[:2].T
            slope = S.curve([(7., 6.6), (5.9, 5.7), (4.75, 4.4), (3.85, 2.8), (3.05, .9), (2.2, -1.4), (1.5, -3.8), (1., -6.2)], 60)
            off = Polygon(np.r_[slope, [(12, -6.2), (12, 6.6)]]*[m, 1]+e).buffer(0)
            x = abs(e[0])-.5; near = box(*(e+[-9, -8]), *(e+[9, 6.2])).difference(unary_union([box(-x, e[1], x, 999), box(-min(x, 7.), -9, min(x, 7.), e[1])]))          # below the elbow as far in as the flank, however far out the elbow stands
            cutdown = whole.difference(off)
            whole = unary_union([cutdown.difference(near), soften(cutdown.buffer(.8).buffer(-3.3).buffer(2.5), .9).intersection(near.buffer(.02))]).buffer(.02).buffer(-.02)
    s.fill(whole, DARK)
    flank = torso.difference(unary_union([black, *legs.values()]).buffer(1.2).buffer(-1.2))
    flank = unary_union([g for g in S.each(flank) if g.area > 3 and abs(g.centroid.x) > 3]).intersection(box(-99, b.line[1][2], 99, 999))
    s.fill(soften(flank.buffer(-.5).buffer(.5), 1.1).buffer(.05).intersection(whole), RUST)
    s.line(edge(whole), INK, w)
    for n in ('foreR', 'foreL') if lifted(b) else ():       # the inner edge of the forearm runs on a little way into the fur
        m, e = (1 if n[-1] == 'L' else -1), b.legs[n].joints[2]@V[:2].T
        s.line(cut(edge(legs[n]).intersection(box(*sorted((0, e[0]))[:1], e[1]+1, sorted((0, e[0]))[1], e[1]+4.0)), whole.buffer(-.1)), INK, w*.5, opacity=.55)
    for n in ('foreR', 'foreL'):
        k, g = 1 if n[-1] == 'L' else -1, b.legs[n]
        S.underside(s, 'fore', lambda q, g=g, k=k: g.frames[3](P.hand(np.c_[np.asarray(q, float)[:, 0], k*np.asarray(q, float)[:, 1], np.full(len(q), .1)]))@V[:2].T, .8)
    for n in ('hindR', 'hindL'):            # toes of the feet that stand on the ground
        k, g = 1 if n[-1] == 'L' else -1, b.legs[n]
        for x, y, r in S.paw('hind')[1]:
            q = g.frames[3](np.array([x, k*y, 0]))@V[:2].T
            s.line(S.curve([q+[-.55*r, .3], q+[-.45*r, 1.2*r], q+[0, 1.6*r], q+[.45*r, 1.2*r], q+[.55*r, .3]], 20), INK, w*.5)
            c = Polygon([q+[-.17*r, .95*r], q+[0, .1], q+[.17*r, .95*r]]); s.fill(c.buffer(.03), WHITE)
    head(s, b, view)


def ahead(s, b):
    """The animal on four feet from the front: tail, hind legs, trunk, forelegs, head."""
    V, w = SEEN['front'], 2.2*s.k/22+.5
    P2 = V[:2].T
    tail(s, b, V)

    def leg(n, fill, line, width):
        kind, k, g = n[:4], 1 if n[-1] == 'L' else -1, b.legs[n]
        g.black = P.LEGS[kind][0][:, 2] < 13.0
        q = dark(g, V)
        s.fill(q, fill); s.line(cut(edge(q), box(-99, -9, 99, 9.6)) if fill == DARK else edge(q), line, width)
        hangs = g.toes.R[2, 0] < -.5
        for x, y, r in sorted(S.paw(kind)[1], key=lambda t: t[0]):          # toes and claws follow the foot, also where it turns in or hangs down
            at = lambda *p: g.toes(np.array(p, float)*[1, k, 1])@P2
            u = np.linspace(-.1, np.pi+.1, 14)
            if hangs:                                   # seen from its back: a row of toe tips, the claws beyond them
                s.line(np.array([at(x+.2*r+.95*r*max(np.sin(a), 0), y+.5*r*np.cos(a), .9*r) for a in u]), line, width*.6)
            else:
                s.line(np.array([at(x+.5*r, y+.56*r*np.cos(a), .3+1.25*r*max(np.sin(a), 0)) for a in u]), line, width*.6)
            c = np.array([at(x+.75*r, y-.17*r, .95*r), at(x+1.5*r, y, .1), at(x+.75*r, y+.17*r, .95*r)] if not hangs else [at(x+1.05*r, y-.15*r, .8*r), at(x+1.8*r, y, .4*r), at(x+1.05*r, y+.15*r, .8*r)])
            if fill == DARK:
                s.fill(Polygon(c).buffer(.03), WHITE)
    for n in sorted(('hindL', 'hindR'), key=lambda n: b.legs[n].joints[2][0]):
        leg(n, FAR, SOFT, w*.7)
    fore = sorted(('foreL', 'foreR'), key=lambda n: b.legs[n].joints[3][0])
    body = unary_union([b.outline('trunk', V), *[b.outline(n, V).intersection(box(-99, 8, 99, 99)) for n in fore]]).buffer(1).buffer(-1)
    s.fill(body, RUST)
    rise = (b.chest(b.chest.old)-b.chest.old)[2]
    yoke = S.curve(S.YOKE, 90)+[0, rise]
    s.fill(body.intersection(Polygon(np.r_[yoke, [(12, -1), (-12, -1)]]).buffer(0)), DARK)
    s.line(cut(edge(body), box(-99, 9.5, 99, 99)), INK, w)
    for n in fore:
        leg(n, DARK, INK, w*.8)
    head(s, b, 'front')


STUB = P.TRUNK[:, 0, 0] > A.RUMP-.6              # behind this the tail takes over
BELLY = belly()
_w = P.soft(P.TRUNK[:, 0, 0], P.MIDDLE, .8)
_n = np.clip((P.TRUNK[:, 0, 0]-44)/3, 0, 1)*.7
WEIGHTS = np.c_[_w*(1-_n)[:, None], _n]


def curve_table():
    """Joint angles of the left legs over a stride."""
    t = np.linspace(0, 1, 41)
    out = {}
    for x in t:
        b = P.walk(x)
        for n in ('hindL', 'foreL'):
            for k, v in b.legs[n].angles.items():
                out.setdefault((n[:4], k), []).append(v)
            out.setdefault((n[:4], 'stretch'), []).append(b.legs[n].stretch*100)
    return t, {k: np.array(v) for k, v in out.items()}


CAT = dict(shoulder=136, elbow=144, hip=122, knee=146)          # mean range of motion, degrees, of 100 awake cats (Lascelles et al. 2012, doi 10.1186/1746-6148-8-10, table 4, right side)
WORD = dict(hip='髋', knee='膝', ankle='踝', shoulder='肩', elbow='肘', wrist='腕')


# Swing of the joints over a stride in a walking dog (motion capture of Zhang et al. 2018, angles taken as here) and in walking cats (doi 10.1371/journal.pone.0197837).
SWINGS = dict(hip=('55°', '46°'), knee=('40°', '37°'), ankle=('28°', '27°'), shoulder=('20°', '—'), elbow=('51°', '—'))


def walk(stem='8-walk'):
    k = 10.4
    s = Sheet(4240, 3460, k)
    s.text(60, 66, '走路的八个关键帧', 36, bold=True)
    s.text(60, 106, '骨头和肉的尺寸全部来自五视图的尺寸表，只转关节。从左侧看，往左走；一步分成八等份，从左后脚落地开始。红线是左侧的骨头，蓝虚线是右侧的。', 23, SOFT)
    say = ['左后脚落地', '右后脚要离地', '左前脚刚落地', '右前脚要离地', '右后脚落地', '左后脚要离地', '右前脚刚落地', '左前脚要离地']
    for i in range(8):
        b = P.walk(i/8)
        x, y = 640+(i % 4)*1040, 590+(i//4)*560
        s.view('side', x, y)
        paint(s, b, 'side'); bones(s, b, 'side', 3.4, ('L',))
        s.raw(x-590, y, x+390, y, INK, 2, '')
        s.text(x-580, y-360, str(i+1), 34, bold=True)
        s.text(x-540, y-362, f'{i/8*100:.0f}%  {say[i]}'.replace('12%', '12.5%').replace('38%', '37.5%').replace('62%', '62.5%').replace('88%', '87.5%'), 23)
        feet = '、'.join(NAMES[n] for n in P.LANDS if b.down[n])
        s.text(x-580, y+52, '着地：'+feet, 21, SOFT)
        for n in P.LANDS:
            if b.down[n]:
                q = b.legs[n].solid[1]; q = q[q[..., 2] < .35][:, 0]          # what touches the ground
                (x0, _), (x1, _) = s.px([(q.min(), 0), (q.max(), 0)])
                s.raw(x0, y+(6 if n[-1] == 'L' else 13), x1, y+(6 if n[-1] == 'L' else 13), BONE if n[-1] == 'L' else FARBONE, 5, '')
    # the same eight poses from the front
    s.text(60, 1330, '正面', 30, bold=True)
    s.text(140, 1330, '同样八帧，正对着它看。头按平视画，没有画低头；浅灰的是后腿。', 21, SOFT)
    for i in range(8):
        b = P.walk(i/8)
        x, y = 330+i*512, 1840
        s.k = 14
        s.view('front', x, y)
        ahead(s, b); bones(s, b, 'front', 2.6, ('L',))
        s.raw(x-215, y, x+215, y, INK, 2, ''); s.text(x-215, y-450, str(i+1), 28, bold=True)
        s.raw(x, y-6, x, y+22, INK, 2, '')
    s.k = k
    prints(s, 330, 2110, 17)
    # when each foot is on the ground
    X, Y, W = 260, 2400, 1500
    s.text(60, Y-50, '每只脚什么时候踩地（一步 = 100%）', 27, bold=True)
    for j, n in enumerate(('hindL', 'foreL', 'hindR', 'foreR')):
        y = Y+j*58
        s.text(X-24, y+26, NAMES[n]+'脚', 23, anchor='end')
        s.raw(X, y+18, X+W, y+18, '#e4ddd3', 30, '')
        a = P.LANDS[n]
        for u, v in ((a, min(a+P.DUTY, 1)), (0, a+P.DUTY-1)):
            if v > u:
                s.raw(X+u*W, y+18, X+v*W, y+18, BONE if n[-1] == 'L' else FARBONE, 30, '')
    for i in range(9):
        s.raw(X+i/8*W, Y-12, X+i/8*W, Y+4*58, GUIDE); s.text(X+i/8*W, Y+4*58+28, str(i % 8+1), 21, SOFT, 'middle')
    # joints over a stride
    t, J = curve_table()
    for row, (kind, names) in enumerate((('hind', ('hip', 'knee', 'ankle')), ('fore', ('shoulder', 'elbow', 'wrist')))):
        x0, y0, w, h = 260+row*800, 2800, 700, 380
        s.text(x0-10, y0-22, '左后腿关节角度' if row == 0 else '左前腿关节角度', 25, bold=True)
        for d in range(30, 181, 30):
            y = y0+h-(d-20)/170*h
            s.raw(x0, y, x0+w, y); s.text(x0-10, y+7, f'{d}°', 18, SOFT, 'end')
        s.raw(x0+P.DUTY*w if row == 0 else x0+P.PHASE*w, y0, x0+P.DUTY*w if row == 0 else x0+P.PHASE*w, y0+h, INK, 1.4)
        s.text(x0+(P.DUTY if row == 0 else P.PHASE)*w+6, y0+18, '脚离地' if row == 0 else '脚落地', 18, SOFT)
        last = []
        for n, c in sorted(zip(names, (BONE, '#3d7fc0', '#7a8a3a')), key=lambda p: -J[kind, p[0]][-1]):
            v = J[kind, n]
            q = np.c_[x0+t*w, y0+h-(v-20)/170*h]
            s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q)+f'" fill="none" stroke="{c}" stroke-width="4"/>')
            y = q[-1, 1]
            while any(abs(y-z) < 24 for z in last):
                y += 6
            last.append(y); s.text(x0+w+8, y+7, WORD[n], 21, c, bold=True)
    x, y = 2010, Y-50
    s.text(x, y, '核对结果', 27, bold=True)
    rest = P.standing().legs
    r = lambda kind, n: f'{J[kind, n].min():.0f}–{J[kind, n].max():.0f}°'
    rows = [('步幅', f'{P.STRIDE:.1f} 厘米', '鼻尖到尾根的 0.71 倍，真实小熊猫平地走路的平均值'),
            ('走一整步', f'{P.TIME:.1f} 秒', '贝果三段走路是 0.92、1.14 和 1.19 秒，取平均'),
            ('每只脚踩地的时间', f'{P.DUTY*100:.1f}%', f'同侧后脚落地后再过 {P.PHASE*100:.0f}%，前脚落地；三只圈养小熊猫的平均值'),
            ('后腿最多伸直到', f"{J['hind', 'stretch'].max():.0f}%", '100% 是大腿和小腿成一条直线。没有拉直，说明后腿够长'),
            ('前腿最多伸直到', f"{J['fore', 'stretch'].max():.0f}%", f'肩胛骨绕靠近上缘的一点前后摆 {P.BLADE[0]-P.BLADE[1]}°，并在胸廓上滑 {P.GLIDE[0]-P.GLIDE[1]:.0f} 厘米，带着肩关节走'),
            ('髋', r('hind', 'hip'), f"站立 {rest['hindL'].angles['hip']:.0f}°；摆动 {np.ptp(J['hind', 'hip']):.0f}°，家猫这个关节平均能活动 {CAT['hip']}°"),
            ('膝', r('hind', 'knee'), f"站立 {rest['hindL'].angles['knee']:.0f}°；摆动 {np.ptp(J['hind', 'knee']):.0f}°，家猫 {CAT['knee']}°"),
            ('肩', r('fore', 'shoulder'), f"站立 {rest['foreL'].angles['shoulder']:.0f}°；摆动 {np.ptp(J['fore', 'shoulder']):.0f}°，家猫 {CAT['shoulder']}°"),
            ('肘', r('fore', 'elbow'), f"站立 {rest['foreL'].angles['elbow']:.0f}°；摆动 {np.ptp(J['fore', 'elbow']):.0f}°，家猫 {CAT['elbow']}°"),
            ('前爪内八', f"{-P.YAW['fore']}°", f"趾骨尖落在身体中线外 {TOE:.1f} 厘米，几乎走成一条线；摆腿时绕开站着的那条腿"),
            ('后脚印和前脚印', f'超过 {-gap():.1f} 厘米', '后脚踩在同侧前脚刚离开的脚印上，脚尖略微超过；前脚这时已经抬走')]
    for i, (a, v, c) in enumerate(rows):
        yy = y+52+i*46
        s.text(x, yy, a, 22); s.text(x+400, yy, v, 22, anchor='end', bold=True); s.text(x+430, yy, c, 21, SOFT)
        s.raw(x, yy+14, 4120, yy+14, '#ddd5ca', 1, '')
    yy = y+52+len(rows)*46+34
    for q in ('步幅、踩地时间和落脚顺序：Plocek 和 Dunham 2023（doi 10.1002/jez.2725）表 3，平地。家猫关节活动范围：Lascelles 等 2012（doi 10.1186/1746-6148-8-10）表 4。',
              '背的姿态和前脚怎么翻起，照一只成年小熊猫走路的侧面画面（BV1xNUnzgEx7，37.0–37.3 秒、47.5–47.9 秒）；',
              '后脚踩地的前一半整个脚掌贴地，照 BV1RkzTB5EQZ（38.8–39.6 秒）和 BV1Ki42197qX（0.1–1.0 秒）；步速、头的高低、前脚的前后位置、后脚抬多高和尾巴照贝果（BV1i4oHBYEip）。',
              '肩胛骨怎么摆、前脚怎么翻，以狗的动作捕捉数据（Zhang 等 2018）为雏形，按小熊猫的步幅和腿长微调；小熊猫自己的没有实测。',
              '走路时腿一直弯着，骨头长一点短一点都能走，所以这张图只能证明“够长、不别扭”；骨头长度的依据是成年骨架的实测。',
              '前爪内八的角度：正面走路的画面和照片估出来大约 15–25°，取 20°；后脚外撇 8° 只有一条视频标题“后腿外八”支持，没有量到，把握不大。',
              '骨盆左右转 13°、胸口左右转 6°、尾巴左右摆：怎么量的见“腰、背和尾巴的活动”那张图。'):
        s.text(x, yy, q, 20, SOFT); yy += 34
    yy += 40
    s.text(x, yy, '一步里关节摆动多少度，和猫、狗比', 27, bold=True)
    for j, w in enumerate(('图上', '狗', '猫')):
        s.text(x+400+j*150, yy+42, w, 21, SOFT, 'end')
    for i, (kind, n) in enumerate((('hind', 'hip'), ('hind', 'knee'), ('hind', 'ankle'), ('fore', 'shoulder'), ('fore', 'elbow'))):
        z = yy+82+i*40
        s.text(x, z, WORD[n], 22)
        for j, w in enumerate((f'{np.ptp(J[kind, n]):.0f}°', *SWINGS[n])):
            s.text(x+400+j*150, z, w, 22, anchor='end', bold=j == 0)
        s.raw(x, z+12, x+740, z+12, '#ddd5ca', 1, '')
    for i, q in enumerate((f'小熊猫腿短、步子相对大：脚踩地时身体往前走的距离是髋高的 {P.DUTY*P.STRIDE/P.HIND[0][2]:.2f} 倍，这只狗是 0.91 倍，', '所以踝、肩、肘摆得比猫狗大是应该的；髋和膝跟它们差不多。', '猫：3 只，PLoS ONE 2018（doi 10.1371/journal.pone.0197837）表 2，没有测前腿。', '狗：1 只，85 个后腿步、87 个前腿步。')):
        s.text(x+800, yy+82+i*34, q, 20, SOFT)
    s.save(stem)


def prints(s, x0, y0, k):
    """The track from above over two strides: every print with its direction, and the midline."""
    s.text(60, y0-130, '脚印（从上往下看，往右走，两步）', 27, bold=True)
    s.raw(x0-60, y0, x0+2.25*P.STRIDE*k, y0, INK, 1.5, '12 8')
    s.text(x0-70, y0+7, '中线', 20, SOFT, 'end')
    for name, start in P.LANDS.items():
        kind, side = name[:4], 1 if name[-1] == 'L' else -1
        whole, _, _ = S.paw(kind)
        tip = P.TIP[kind]+[0, (A.FOREFOOT if kind == 'fore' else A.HINDFOOT)[-3, 2], 0]
        for i in (-1, 0, 1):
            at = np.array([(start+i)*P.STRIDE+P.SHIFT[kind]+P.DUTY*P.STRIDE/2+P.TIP[kind][0]-14, side*P.TRACK[kind]])
            q = np.c_[np.array(whole.exterior.coords), np.zeros(len(whole.exterior.coords))]-tip
            q = (q@P.turn(P.YAW[kind], 'z').T)*[1, side, 1]
            q = np.c_[x0+(at[0]+q[:, 0])*k, y0-(at[1]+q[:, 1])*k]
            if q[:, 0].max() > x0+2.25*P.STRIDE*k or q[:, 0].min() < x0-60:
                continue
            c = BONE if side == 1 else FARBONE
            s.out.append('<path d="M'+'L'.join(f'{a:.1f} {b:.1f}' for a, b in q)+f'Z" fill="{c}" fill-opacity="{.45 if kind == "fore" else .12}" stroke="{c}" stroke-width="2.5"/>')
            d = P.turn(P.YAW[kind], 'z')@np.array([1., 0, 0])*[1, side, 1]
            a = np.array([x0+at[0]*k, y0-at[1]*k])
            u = np.array([d[0], -d[1]])*k
            s.raw(*(a-u*5), *(a+u*3.2), INK, 2, '')
    x = x0+2.25*P.STRIDE*k+90
    for i, q in enumerate(('深色是前爪，浅色是后脚；红是左边，蓝是右边。短黑线是脚的朝向。',
                           f"前爪朝里转 {-P.YAW['fore']}°，趾骨尖离中线 {TOE:.1f} 厘米；后脚朝外撇 {P.YAW['hind']}°，离中线 {P.TRACK['hind']:.1f} 厘米。",
                           '手肘不往里收：小臂从外面的手肘斜着往里落到中线旁，所以从正面看是内八。',
                           '依据：BV1Za4y1A7jk（7.35、7.95、8.1 秒）、BV1fr4y1s73Y（10.8、11.2 秒）的正面画面，和一张动物园的正面走路照片。',
                           '角度从照片上估，动物很少正对镜头，扣掉身体朝向后大约 15–25°。')):
        s.text(x, y0-70+i*38, q, 21, SOFT if i else INK)


def gap():
    """How far behind the last print of the forefoot the hind foot of the same side lands (toe to toe)."""
    fore, hind = P.footstep('fore', 0)[0][0]+A.FOREFOOT[-1, 0]-P.FORE[3][0], P.footstep('hind', 0)[0][0]+A.HINDFOOT[-1, 0]-P.HIND[2][0]
    return fore-(1-P.PHASE)*P.STRIDE-hind


def threat(stem='9-threat'):
    k = 22
    earmove.place(up=.9, fore=6)                    # both ears raised, as in the clip
    s = Sheet(3560, 2060, k)
    b = P.threat()
    s.text(60, 66, '站起来恐吓', 36, bold=True)
    s.text(60, 106, '骨头和肉的尺寸全部来自五视图的尺寸表，只转关节。单位厘米，量到毛的外沿。后脚整个脚掌踩平，后腿接近伸直；骨盆前倾，腰往后弯，胸口竖直；尾巴斜着拖到地上。大臂在胸口两侧往下、往外，小臂往上、往外举，手在头两边。', 23, SOFT)
    gy = 1920
    crown = b.skull[..., 2].max()
    ears = b.head(A.grown(A.LINES['ear_tip']))[:, 2].max()+.6
    hand = max(g.solid[1][..., 2].max() for n, g in b.legs.items() if n[:4] == 'fore')
    marks = [('地面', 0), ('尾根下缘', None), ('髋关节', b.legs['hindL'].joints[0][2]), ('肩关节', b.legs['foreL'].joints[1][2]), ('头顶', crown), ('手尖', hand)]
    for n, z in marks:
        if z is None:
            continue
        s.raw(60, gy-z*k, 2420, gy-z*k, dash='' if z == 0 else '7 6', width=2 if z == 0 else 1.2)
        s.text(2432, gy-z*k+8, f'{n} {z:.1f}' if z else n, 22, SOFT)
    for view, x, n in (('front', 500, '正面'), ('side', 1500, '侧面（左侧）')):
        s.view(view, x, gy)
        paint(s, b, view)
        bones(s, b, view, 3.4, ('L', 'R') if view == 'front' else ('L',))
        s.text(x, gy+60, n, 27, anchor='middle', bold=True)
    # the same animal on four feet, a third of the size
    stand = P.standing()
    s.k = 9
    s.view('side', 3200, 640)
    paint(s, stand, 'side'); bones(s, stand, 'side', 2.6, ('L',))
    s.raw(2700, 640, 3500, 640, INK, 2, ''); s.text(3100, 684, '同一套骨头，四脚站立', 23, anchor='middle')
    g, f = b.legs['hindL'], b.legs['foreL']
    x, y = 2700, 800
    s.text(x, y, '核对结果', 27, bold=True)
    rows = [('头顶高', f'{crown:.1f}'), ('手尖高', f'{hand:.1f}'), ('四脚站立时的背高', f'{A.BACK:.1f}'), ('后腿伸直到', f'{g.stretch*100:.0f}%')]
    rows += [(WORD[n]+'（站立恐吓 / 四脚站）', f'{v:.0f}° / {stand.legs["hindL" if n in g.angles else "foreL"].angles[n]:.0f}°') for n, v in [*list(g.angles.items())[:2], *list(f.angles.items())[:2]]]
    com = centre(b)
    sole = g.solid[1]; sole = sole[sole[..., 2] < .35][:, 0]; turned = g.frames[3].R[:, 0]; flat = (g.solid[1][g.solid[1][..., 2] < .35])@turned
    rows.append(('重心在脚尖后方', f'{sole.max()-com:.1f}'))
    for i, (a, v) in enumerate(rows):
        yy = y+50+i*44
        s.text(x, yy, a, 22); s.text(x+760, yy, v, 22, anchor='end', bold=True); s.raw(x, yy+13, x+760, yy+13, '#ddd5ca', 1, '')
    yy = y+50+len(rows)*44+30
    out = f.joints[2]-f.joints[1]
    for q in (f'大臂往下、往外，张开 {np.degrees(np.arctan2(out[1], -out[2])):.0f}°，离开胸口，看得出单独的一段；',
              '举起来的是小臂。手肘比下巴低，离开胸廓，手在耳朵外侧。',
              '小臂从侧面看是竖直的，从正面看往外斜 30°，手掌比它竖一点。',
              f'骨盆只抬起 43°（四脚站是 0°），剩下的靠腰往后弯，所以后腰是凹的。',
              '身体和腿的角度照用户给的侧面照片；',
              f'图上身子特意短 3 厘米，头顶所以是 {crown:.0f}。另外五张照片蹲得更低：头顶 55–67。',
              '头往前探、低 14°，后颈到后背是一条弧，照 BV1fXm2BJEZm 的侧面站立；',
              '下巴和胸口之间被松皮和厚毛填满，没有尖缺口；肘下到胸口是黑的。',
              '手尖的高低每次不同，从耳朵根到头顶上面一点都有。',
              f'重心按体积估算。脚掌着地长 {np.ptp(flat):.1f} 厘米，重心落在脚掌中间，不靠尾巴也站得住。',
              '姿态参考（都不是贝果）：',
              'BV1aw411R7Y7 7.5 秒、9.5 秒、16.5 秒；BV1VvWC6rENZ 64 秒；',
              'BV1J84y1X7pc 1.5 秒、29.5 秒；BV1fXm2BJEZm 40.7–41.2 秒；',
              '小红书号 42955415459 的一张。',
              '正面图里头是平视的。照片多半从上往下拍、头又低着，',
              '所以照片里头显得更大、身子显得更短。',
              '四肢骨长以成年骨架的实测为准，照片定不出骨长。'):
        s.text(x, yy, q, 21, SOFT); yy += 34
    s.save(stem)


CATS = dict(shoulder='102–116°', elbow='135–139°', wrist='175°', knee='101–106°', ankle='105–129°')      # read off two drawings of a standing cat's skeleton
CATLINE = dict(back=[(165, 265), (195, 330), (225, 385), (300, 378), (400, 372), (500, 350), (600, 340), (700, 360), (790, 375)], fore=[(330, 350), (252, 445), (355, 575), (347, 740), (340, 790), (300, 808)],
               hind=[(738, 398), (655, 545), (812, 680), (808, 795), (770, 808)])          # one of them, joints in pixels; ground at 815, back at 318


def idle(stem='10-idle'):
    k = 22
    s = Sheet(3900, 1590, k)
    b, table = P.idle(), P.standing()
    s.text(60, 66, '站定不动时的骨架', 36, bold=True)
    s.text(60, 106, '骨头长度、身高和头的位置都和五视图一样，单位厘米。和五视图的站姿比，只改了脚：前爪往后收 2，朝里转 5°；后脚朝外 5°。', 23, SOFT)
    gy = 900
    s.raw(60, gy, 3840, gy, INK, 2, '')
    for x, view, n in ((1330, 'side', '侧面（左侧）'), (2480, 'front', '正面')):
        s.view(view, x, gy)
        (paint(s, b, view) if view == 'side' else ahead(s, b)); bones(s, b, view, 3.6, ('L',) if view == 'side' else ('L', 'R'))
        s.text(x-(200 if view == 'side' else 0), gy+50, n, 27, anchor='middle', bold=True)
    for n, z in ((f'背 {A.BACK:.1f}', A.BACK), (f'肚皮 {A.UNDER:.1f}', A.UNDER)):
        s.raw(60, gy-z*k, 2150, gy-z*k); s.text(66, gy-z*k-8, n, 20, SOFT)
    s.view('side', 1330, gy)
    for n, (i, kind) in dict(肩=(1, 'foreL'), 肘=(2, 'foreL'), 腕=(3, 'foreL'), 髋=(0, 'hindL'), 膝=(1, 'hindL'), 踝=(2, 'hindL')).items():
        x, y = s.px(b.legs[kind].joints[i]@SEEN['side'][:2].T)[0]
        d = -1 if n == '腕' else 1
        s.text(x+18*d, y-10, n, 24, '#fff' if n not in '肩髋' else BONE, 'start' if d > 0 else 'end', True)
    m = A.BACK/(815-318)*k
    for name, q in CATLINE.items():
        q = np.array([(2850+(a-90)*m, gy-(815-c)*m) for a, c in q])
        s.out.append('<path d="M'+'L'.join(f'{a:.1f} {c:.1f}' for a, c in q)+f'" fill="none" stroke="{FARBONE}" stroke-width="5"/>')
        if name != 'back':
            for a, c in q:
                s.out.append(f'<circle cx="{a:.1f}" cy="{c:.1f}" r="7" fill="white" stroke="{FARBONE}" stroke-width="2.5"/>')
    s.text(3320, gy+50, '猫站着的骨架（缩放到一样的背高）', 27, anchor='middle', bold=True)
    x, y = 60, 1040
    s.text(x, y, '关节角度', 27, bold=True)
    for j, n in enumerate(('站定', '五视图', '猫')):
        s.text(x+(330, 500, 710)[j], y+42, n, 21, SOFT, 'end')
    f, g, ft, gt = b.legs['foreL'], b.legs['hindL'], table.legs['foreL'], table.legs['hindL']
    note = dict(shoulder='和猫差不多：大臂都往后斜，藏在胸口的毛里', elbow='比猫弯：小熊猫站得低，腿短而粗', wrist='猫的手腕几乎是直的，用趾头站；小熊猫整个手掌贴地，手腕要折',
                hip='大腿都往前斜约 30–38°；猫的读数取不到同样的参照，不列', knee='比猫弯一点', ankle='差别最大：猫的脚跟抬在半空，小熊猫的脚跟落地')
    for i, n in enumerate(note):
        z = y+86+i*46
        s.text(x, z, WORD[n], 23)
        now, was = (f.angles[n], ft.angles[n]) if n in f.angles else (g.angles[n], gt.angles[n])
        for j, v in enumerate((f'{now:.0f}°', f'{was:.0f}°', CATS.get(n, '—'))):
            s.text(x+(330, 500, 710)[j], z, v, 23, anchor='end', bold=j == 0)
        s.text(x+750, z, note[n], 21, SOFT); s.raw(x, z+14, x+1560, z+14, '#ddd5ca', 1, '')
    s.text(x, y+410, '可以照搬猫的：肩、大臂、大腿、小腿的走向。不能照搬的：手掌和脚掌——猫踮着脚，小熊猫踩平。', 24, bold=True)
    x = 1760
    s.text(x, y, '头、手掌和腿的比例', 27, bold=True)
    for j, n in enumerate(('图上', '照片')):
        s.text(x+620+j*310, y+42, n, 21, SOFT, 'end')
    for i, (a, v, p, c) in enumerate(PARTS):
        z = y+86+i*46
        s.text(x, z, a, 23); s.text(x+620, z, v, 23, anchor='end', bold=True); s.text(x+930, z, p, 23, anchor='end'); s.text(x+970, z, c, 21, SOFT)
        s.raw(x, z+14, x+2060, z+14, '#ddd5ca', 1, '')
    z = y+86+len(PARTS)*46+20
    for q in ('照片一栏是各张的中间值，括号里是单次读数的范围；都不是贝果。照片里手和头离镜头不一样远，单张可以差一成。',
              '猫的角度从两张站立猫的骨架图上量，不是实测；小熊猫站着的肘角从照片定不准：身子高 2 厘米、肘 137° 也套得上，这里用五视图定下的身高。',
              '前爪往后收 2 厘米，来自两帧站着的画面（BV1xNUnzgEx7，48.5 和 50.0 秒）和猫的小臂更竖直；前爪内扣来自三张站着的正面照片，左右平均约 2–8°，取 5°；走起来才明显。后脚朝外 5° 没有量到。',
              '左右脚站齐是为了看清骨架，真的站着时常有一只脚靠前或靠后。'):
        s.text(x, z, q, 20, SOFT); z += 34
    s.save(stem)


# Head against paws and legs, everything as a share of the width of the head: drawing, photos (range and middle).
TOE = P.walk(.4).legs['foreL'].joints[4][1]           # how far beside the midline the bones of the front toes end
share = lambda cm: f'{cm/(2*A.SIZE*A.SKULL[:, 3].max()):.2f}'
PARTS = [('举起的手掌宽 ÷ 头宽', share(6.4), '0.42（0.30–0.45）', '五张；图上宽 6.4 厘米，在范围内'),
         ('举起的手长 ÷ 头宽', share(7.5), '0.52（0.39–0.54）', '四张；掌根的毛到趾尖，图上 7.5 厘米，在范围内'),
         ('踩地的手掌宽 ÷ 头宽', share(6.6), '0.42（0.41–0.55）', '五张，正面看；略低于范围，因为头特意画大了'),
         ('小臂下段粗 ÷ 头宽', share(5.3), '0.37（0.34–0.38）', '四张，连毛；略低于范围，原因同上'),
         ('两只前爪的间距 ÷ 头宽', share(8.5), '0.62', '只有一张正对镜头的照片能量')]


def centre(b):
    """Forward place of the centre of the volume of trunk, head, tail and legs."""
    V = M = 0.
    for name, solids in b.solids().items():
        for q in solids:
            if isinstance(q, P.Balls):
                level = np.cross(*q.axes)
                v, c = np.pi*q.cut[:, 0]*q.cut[:, 1]*abs((level*np.gradient(q.c, axis=0)).sum(1)), q.c[:, 0]
            else:
                a, d = np.roll(q, -1, 1)-q, q-q.mean(1, keepdims=True)
                area = .5*np.linalg.norm(np.cross(d, a).sum(1), axis=1)
                c = q.mean(1)
                v = area*np.linalg.norm(np.gradient(c, axis=0), axis=1); c = c[:, 0]
            V += v.sum(); M += (v*c).sum()
    return M/V


if __name__ == '__main__':
    import sys
    for f in ((walk, idle, threat) if len(sys.argv) < 2 else (globals()[sys.argv[1]],)):
        f()
