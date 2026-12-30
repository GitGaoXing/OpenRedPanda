"""The animal for a game engine: out/game/red-panda-lod0.glb to -lod3.glb and what it eats, red-panda-food.glb. Usage: game.py [LEVEL ... | food]

Every file is complete by itself: skeleton, skin, fur on cards (cards.py), eyes, mouth, claws, sliders of the face and all clips. All have the same skeleton and the same names, so an engine can
use the clips of one for all. A point goes with at most four joints; the helper joints (joints.py) are keyed in the clips like the others, so clips can be blended. Metres, y up, the nose
towards +x. The walk stays in place; `extras` of the scene tell how fast the ground has to run by.
"""
import heapq
import io
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import animal
import baked
import blend
import cards
import film
import fur
import joints
import mesh
import motion
import paint
import poses as P
import rig
import unwrap
from glb import Glb
from rig import Face
from shape import back, unit
from studio import eyeball

HERE = Path(__file__).resolve().parent
OUT = mesh.KEPT/'game'
TURN = np.array([[1., 0, 0], [0, 0, 1], [0, -1, 0]])    # z up to y up
CM = .01
FACE = dict(**{blend.mouth_name(a): dict(mouth=a) for a in blend.MOUTH}, **{'blink.L': dict(shut=(1, 0)), 'blink.R': dict(shut=(0, 1))}, nose=dict(nose=1.), brow=dict(brow=1.), puff=dict(puff=1.), breath=dict(breath=.3))
MOUTH = [dict(lining=1100, ridge=600, gums=500, teeth=2200, tongue=800), dict(lining=240, ridge=0, gums=60, teeth=620, tongue=150), dict(lining=220, ridge=0, gums=60, teeth=220, tongue=110), dict(lining=160, ridge=0, gums=0, teeth=0, tongue=60)]      # triangles
CLAW = [([0, 1, 4, 8, 12, 16, 18], 3), ([0, 6, 18], 6), ([0, 6, 18], 6), None]                 # which rings of a claw stay, and every how many points round it
SIZE = 4096, 2048, 1024, 1024                           # pixels of the picture of the coat
EYE = [(20, 28), (12, 16), (8, 10), (6, 8)]             # rings and points round each
END = 3.                                                # so far from the end of the tail, in centimetres, reach the faces that are cut in four at the light levels
CUT = .3                                                # a layer of Game.shells is there where alpha times that of COLOR_0 is more than this
IRIS = 1.35                                             # radians from the middle of the eye to the edge of its picture
SHEEN = dict(KHR_materials_sheen=dict(sheenColorFactor=[.032, .018, .012], sheenRoughnessFactor=.45))      # light that shines through the tips along the outline
CLOSE = .02, .0003                                      # what thinning the keys of a clip may change: centimetres, and parts of a turn (as a quaternion)


def shrunk(a, size, light=False):
    """A picture of bytes made smaller, as a file: .jpg, or .png where it has alpha. Colours are added up as light; `light`: the numbers are no colours."""
    n = len(a)//size; mean = lambda v: v.reshape(size, n, size, n, -1).mean((1, 3)); c = a[..., :3]
    c = np.dstack([mean(c) if light else paint.srgb(mean(fur.linear(c).astype('f'))), *([mean(a[..., 3])] if a.shape[2] > 3 else [])])
    b = io.BytesIO(); how = dict(format='PNG', compress_level=9) if a.shape[2] > 3 else dict(format='JPEG', quality=92, subsampling=0)
    Image.fromarray(c.round().clip(0, 255).astype('u1')).save(b, **how); return b.getvalue()


def yup(p):
    return p@TURN.T


def few(W):
    """At most four joints at each point: numbers and shares."""
    i = np.argsort(-W, 1)[:, :joints.MOST]
    w = np.take_along_axis(W, i, 1); w = w/w.sum(1, keepdims=True)
    b = np.round(w*65535).astype(int); b[:, 0] += 65535-b.sum(1)
    return np.where(b > 0, i, 0).astype('u1'), b.astype('u2')


def fewer(p, t, most, more=None):
    """Triangles `t` of points `p` thinned to `most` by drawing edges together, always the one that changes the form least (quadric error). Points that stay do not move, so shapes stay right."""
    if len(t) <= most:
        return t
    if not most:
        return t[:0]
    Q = np.zeros((len(p), 4, 4))
    n = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]); a = np.linalg.norm(n, axis=1); n = n/(a[:, None]+1e-12)
    pl = np.c_[n, -(n*p[t[:, 0]]).sum(1)]; k = pl[:, :, None]*pl[:, None]*a[:, None, None]
    for j in range(3):
        np.add.at(Q, t[:, j], k)
    e = np.sort(np.r_[t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]], 1); e, c = np.unique(e, axis=0, return_counts=True)
    for i, j in e[c == 1]:                              # an open edge is held by a wall that stands on it
        f = np.flatnonzero((t == i).any(1) & (t == j).any(1))[0]; m = np.cross(p[j]-p[i], n[f]); l = np.linalg.norm(m); m = m/(l+1e-12); w = np.r_[m, -m@p[i]]; w = np.outer(w, w)*l*l*3
        Q[i] += w; Q[j] += w
    faces = {i: set(f) for i, f in enumerate(t.tolist()) if len(set(f)) == 3}; at = [set() for _ in p]
    corner = {i: list(f) for i, f in enumerate(t.tolist())}
    for i, f in faces.items():
        for v in f:
            at[v].add(i)
    h = np.c_[p, np.ones(len(p))]; stamp = np.zeros(len(p), int); heap = []

    def push(i, j):
        for a_, b_ in ((i, j), (j, i)):
            q = Q[a_]+Q[b_]; heapq.heappush(heap, (float(h[b_]@q@h[b_])+1e-9*float(((p[a_]-p[b_])**2).sum()), a_, b_, stamp[a_], stamp[b_]))
    for i, j in e.tolist():
        push(i, j)
    while len(faces) > most and heap:
        _, i, j, si, sj = heapq.heappop(heap)
        if stamp[i] != si or stamp[j] != sj or not at[i]:
            continue
        flips = False
        for f in at[i]-at[j]:
            c = corner[f]; q0 = p[c]; q1 = p[[j if v == i else v for v in c]]
            if np.dot(np.cross(q0[1]-q0[0], q0[2]-q0[0]), np.cross(q1[1]-q1[0], q1[2]-q1[0])) <= 0:
                flips = True; break
        if flips:
            continue
        for f in list(at[i]):
            if f in at[j]:
                for v in corner[f]:
                    at[v].discard(f)
                del faces[f]
            else:
                corner[f] = [j if v == i else v for v in corner[f]]; at[j].add(f)
        at[i] = set(); Q[j] = Q[j]+Q[i]; stamp[i] = -1; stamp[j] += 1
        for v in {v for f in at[j] for v in corner[f]}-{j}:
            push(j, v)
    return np.array([corner[f] for f in faces])


def thin(t, x, close, turns=False):
    """Which keys (n, k) are needed so that straight lines between them stay `close`."""
    n = len(x); keep = {0, n-1}; todo = [(0, n-1)]
    if np.abs(x-x[0]).max() < close/2:
        return np.array([0])
    while todo:
        a, b = todo.pop()
        if b-a < 2:
            continue
        f = ((t[a+1:b]-t[a])/(t[b]-t[a]))[:, None]; y = x[a]*(1-f)+x[b]*f
        if turns:
            y = y/np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-6)       # after a full turn the last key is the first with the other sign: nothing lies between the two
        off = np.abs(y-x[a+1:b]).max(1); i = int(off.argmax())
        if off[i] > close:
            i += a+1; keep.add(i); todo += [(a, i), (i, b)]
    return np.array(sorted(keep))


def eye_pictures(n=256):
    """The iris, and the light that is always in the eye: without it an animal in the shade looks dead. Seen along the axis of the eye."""
    y, x = np.mgrid[:n, :n]; x, y = (x+.5)/n*2-1, 1-(y+.5)/n*2
    a, t = np.hypot(x, y)*IRIS, np.arctan2(y, x)
    mix = lambda lo, hi: np.clip((a-lo)/(hi-lo), 0, 1)
    rays = 1+.14*np.sin(23*t+2*np.sin(5*t))*np.sin(41*t+1)+.07*np.sin(97*t)
    iris = cards.OPEN*np.array([.031, .0112, .0058])*(.95*rays*np.clip(1-.62*np.clip(a/.75, 0, 1)*np.sin(t), .25, 1.7))[..., None]
    iris = .0012+(iris-.0012)*((.04+.96*mix(.47, .70))*(1-.72*mix(.72, .92)))[..., None]
    spot = lambda px, py, w, s: np.clip(1-(np.hypot((x-px)/w, (y-py)/w)-1)/s, 0, 1)[..., None]
    light = .85*spot(.10, .30, .066, 1.2)*np.ones(3)+.034*spot(.04, .36, .26, .9)*[.80, .88, 1.08]+.006*spot(-.05, -.46, .24, .9)*[1., .7, .5]
    out = []
    for c in (iris, light):
        b = io.BytesIO(); Image.fromarray(np.round(paint.srgb(c)).clip(0, 255).astype('u1')).save(b, 'PNG'); out.append(b.getvalue())
    return out


class Game:
    def __init__(self):
        x = self.x = film.Actor(10, mesh.PLAIN); s = x.s
        self.furred = paint.furred(x.coat)
        p, _, c, *_ = x.hairs['guard']                  # where the hairs are white
        self.white = np.clip((c[cKDTree(p[:, 0]).query(s.v, k=6)[1]][:, :, c.shape[1]//2].mean(1)@[.21, .72, .07]-.2)/.3, 0, 1)
        d = joints.joints()
        self.eyes = animal.eyes(x.skin); bones = blend.skeleton(x.rig, self.eyes)
        self.bones = [(n, p, np.asarray(a, float)) for n, p, a, _ in bones[:-2]]+[(f'help{h:02}', bones[k][0], c) for h, (k, c) in enumerate(zip(d['parent'], d['place'].astype(float)))]+[(n, p, np.asarray(a, float)) for n, p, a, _ in bones[-2:]]
        self.index = {b[0]: i for i, b in enumerate(self.bones)}
        self.up = [self.index[p] if p else -1 for _, p, _ in self.bones]
        self.at = np.array([b[2] for b in self.bones])
        self.used, W = d['used'], np.c_[d['W'], np.zeros((len(d['W']), 2), 'f')]
        # Shares at the points of the finer net that the roots of the cards are counted from.
        gap, i = cKDTree(np.c_[s.v, .8*s.n][self.used]).query(np.c_[s.v, .8*s.n], k=4); w = 1/(gap+1e-3)**2
        self.W = np.einsum('ij,ijk->ik', w/w.sum(1)[:, None], W[i]).astype('f'); self.W[self.used] = W
        self.d, self.uv = d, None
        self.stand = P.standing()
        self.tufts, self.spot = cards.tufts()
        self.poses = {k: x.rig.place(self.stand, Face(ears=rig.UP, **f)) for k, f in FACE.items()}
        self.normals = {k: mesh.normals(v, s.q)[0] for k, (v, _) in self.poses.items()}
        lips = s.v[(s.bare > .3) & (s.v[:, 0] > 47) & (s.v[:, 2] < 17.5)]
        self.free = np.clip((cKDTree(lips).query(s.v)[0]-.25)/.8, 0, 1)        # the skin is not lifted at the lips: it would close over their dark edge
        self.sole = np.clip((-s.n[:, 2]-.1)/.4, 0, 1)*np.clip((4.5-s.v[:, 2])/1.5, 0, 1)
        self.lid = np.clip(np.linalg.norm(x.rig.place(self.stand, Face(ears=rig.UP, shut=(1, 1)))[0]-s.v, axis=1)/.3, 0, 1)*(s.v[:, 0] > 47)        # a shut lid is stretched skin: dark, or the few places it is painted from show as streaks
        self.lip = (np.linalg.norm(x.rig.place(self.stand, Face(ears=rig.UP, mouth=max(blend.MOUTH)))[0]-s.v, axis=1) > .5) & (self.white > .15) & (x.coat.length < .8)       # the white of the lower lip: when the mouth opens cards would sink into it
        self.place, self.depth, self.pelt, self.lit, self.eye = paint.Place(s.v, s.q), cards.Depth(s, x.hairs), *baked.pictures(), eye_pictures()
        self.coat = fur.linear(self.pelt[..., :3]).astype('f'); self.plain = self.pelt, self.coat

    # ------------------------------------------------------------ parts: points, normals, triangles, joints, colour or place on the picture, shapes
    def deep(self, level):
        """So far the skin is lifted into the fur, in centimetres. At level 0 it lies higher under the rings: seen from behind, hairs would otherwise stand over the skin of the next ring and break the rings up. At level 3 it is all one sees, and lies lower there, or the tail were thicker than at the others."""
        s, coat, L = self.x.s, self.x.coat, cards.LEVELS[level]
        deep = (coat.deep+L['lift']*coat.depth*np.clip(coat.length/.6, 0, 1))*self.furred*(1-.6*coat.ear)*(1+[.75, 0, 0, -.16][level]*coat.rings)*self.free*(1-.85*self.sole)
        if L.get('white'):                              # on the white of the ear, where its fur parts, there are few hairs to stand over it
            deep = deep*(1-cards.parted(s, coat, self.white))
        if 'rise' in L:                                 # not where the lock comes out below the ear, and less at the end of the tail, where the coarse net would be a flat face
            deep = deep*(1-(coat.ear > .02)*np.clip((25.2-s.v[:, 2])/.8, 0, 1))*(1-.75*np.clip((s.v[:, 0].min()+4.5-s.v[:, 0])/4.5, 0, 1)**1.5)
        return deep

    def net(self, level):
        """The skin of a level: points of the finest net, their places on the picture, triangles. The net of level 1, or the cage with some faces cut in four: at level 1 those of the face and the ears, beyond it those at the end of the tail, which would be cut off flat."""
        s, coat = self.x.s, self.x.coat
        q = unwrap.coarser(s.q); uv = unwrap.places(q); corners = []          # corners: every one as (point, place)
        if level:
            cage, at = unwrap.coarser(q), unwrap.coarser(uv); n, half = len(cage), len(q)//2; part = half//4
            kids = np.concatenate([np.stack([a+np.arange(n//2)+k*part for k in range(4)], 1) for a in (0, half)])            # the four small faces of each large one, in the order of its corners
            x = s.v[cage][..., 0]; cut = (x.mean(1) > 44.5) | (coat.ear[cage].max(1) > .02) if level == 1 else x.min(1) < s.v[:, 0].min()+END
            middle = [{} for _ in range(n)]             # of the edges of each large face: point and place, by the corner before and the one after
            for f in range(n):
                for c in kids[f]:
                    k = int(np.flatnonzero(np.isin(q[c], cage[f]))[0])
                    for j in ((k+1) % 4, (k-1) % 4):
                        middle[f].setdefault(q[c, j], []).append((q[c, k], uv[c, j]))
            ends = [{frozenset(a for a, _ in two): (p, two[0][1]) for p, two in m.items()} for m in middle]
            held = {p for f in np.flatnonzero(cut) for p in middle[f]}
            t = []

            def fan(ring):                              # a face as triangles round its first corner
                b = len(corners); corners.extend(ring); t.extend((b, b+i, b+i+1) for i in range(1, len(ring)-1))
            for f in range(n):
                if cut[f]:
                    for c in kids[f]:
                        fan(list(zip(q[c], uv[c])))
                else:                                   # next to a cut face it takes the points in the middle of their common edges, so that nothing tears
                    ring = []
                    for k in range(4):
                        ring.append((cage[f, k], at[f, k])); p, place = ends[f][frozenset((cage[f, k], cage[f, (k+1) % 4]))]
                        if p in held:
                            ring.append((p, place))
                    k = next((i for i, (p, _) in enumerate(ring) if p in held and len(ring) > 4), 0); fan(ring[k:]+ring[:k])
            t = np.array(t); points, places = np.array([p for p, _ in corners]), np.array([u for _, u in corners])
        else:
            points, places = q.ravel(), uv.reshape(-1, 2); i = np.arange(len(points)).reshape(-1, 4); t = np.concatenate([i[:, [0, 1, 2]], i[:, [0, 2, 3]]])
        _, first, i = np.unique(np.c_[points, np.round(places*1e5)], axis=0, return_index=True, return_inverse=True)
        return points[first], places[first], i.ravel()[t]

    def skin(self, level):
        """The net lifted into the fur: what one sees between the cards is fur, not skin."""
        x = self.x; s, coat = x.s, x.coat
        k, uv, t = self.net(level); deep = self.deep(level)[:, None]; v = s.v+s.n*deep; n = mesh.normals(v, s.q)[0]
        shapes = {name: ((p+self.normals[name]*deep-v)[k], (self.normals[name]-s.n)[k]) for name, (p, _) in self.poses.items()}
        way = unit(s.way)*(self.furred*np.interp(coat.length, (0, .35, 1.6), (0, .55, 1)))[:, None]         # its length says how much of a fur it is
        sh = self.depth(v[k]+n[k]*.12); i, j = ((a*len(self.coat)).astype(int).clip(0, len(self.coat)-1) for a in (1-uv[:, 1], uv[:, 0])); much = cards.shade(sh, self.coat[i, j])
        much = 1-(1-much)*np.clip(np.linalg.norm(way[k], axis=1)/.55, 0, 1)
        return dict(p=v[k], n=n[k], t=t, W=self.W[k], uv=np.c_[uv[:, 0], 1-uv[:, 1]], tint=(1-self.lid[k, None]*[.62, .72, .74])*much[:, None], way=np.c_[way[k], much/cards.TONE.max()], sh=sh, shapes=shapes)

    def shells(self, level):
        """Thin layers one above the other over the skin, each cut out where no hair reaches so high: between the skin and the cards the fur has depth."""
        x = self.x; s, coat = x.s, x.coat; q = unwrap.coarser(s.q); at = unwrap.coarser(unwrap.places(q)); q = unwrap.coarser(q); out = []; base = 0; layers = cards.LEVELS[level].get('shells', {})
        high = (coat.deep+baked.REACH*coat.depth)*self.furred*self.free*(1-.7*self.lid); way = unit(s.way)*(self.furred*np.interp(coat.length, (0, .35, 1.6), (0, .55, 1)))[:, None]; head = s.v[q].mean(1)[:, 0] > cards.HEAD
        for part, on in (('head', head), ('body', ~head)):
            on = on & (self.sole[q].max(1) < .2) & (high[q].max(1) > .04) & (self.furred[q].min(1) > .1) & (coat.ear[q].max(1) < .3)         # the ear has its fringe
            for j, f in enumerate(layers.get(part, ())):
                points, places = q[on].ravel(), at[on].reshape(-1, 2); i = np.arange(len(points)).reshape(-1, 4); t = np.concatenate([i[:, [0, 1, 2]], i[:, [0, 2, 3]]])
                _, first, i = np.unique(np.c_[points, np.round(places*1e5)], axis=0, return_index=True, return_inverse=True); k, uv, t = points[first], places[first], i.ravel()[t]
                d = (coat.deep+f*(high-coat.deep))[:, None]; v = s.v+s.n*d; n = mesh.normals(v, s.q)[0]
                comes = np.clip((s.v[k, 0]-cards.HEAD)/5, 0, 1) if part == 'head' and j < len(layers['head'])-len(layers['body']) else np.ones(len(k))            # a layer that only the head has comes in gently
                out.append(dict(p=v[k], n=n[k], t=t+base, W=self.W[k], uv=np.c_[uv[:, 0], 1-uv[:, 1]], tint=np.c_[np.ones((len(k), 3)), CUT/f*comes], way=np.c_[way[k], np.full(len(k), 1/cards.TONE.max())], sh=self.depth(v[k]+n[k]*.12),
                                shapes={name: ((p+self.normals[name]*d-v)[k], None) for name, (p, _) in self.poses.items()})); base += len(k)
        if not out:
            return {}
        return dict(shell={**{a: np.concatenate([o[a] for o in out]) for a in ('p', 'n', 't', 'W', 'uv', 'tint', 'way', 'sh')}, 'shapes': {n: (np.concatenate([o['shapes'][n][0] for o in out]), None) for n in self.poses}})

    def fur(self, level):
        """The cards, and the single hairs, as two meshes each: those near the face, which follow its sliders, and the others."""
        x = self.x
        c = cards.Cards(x.s, x.coat, x.hairs, x.share, self.spot, self.white, level, self.deep(level), self.lip)
        if not c.strips:
            return {}, c.count
        c.light(self.place, self.coat, self.depth); self.tuft = cards.files(self.tufts, c.pictures)
        # In every look of the face the cards go where the films would put hairs in their place: they turn with the skin, grow short at the lips and keep out of the mouth.
        all_ = {**c.strips, **{f'single {k}': a for k, a in c.strands.items()}}; kept = x.hairs
        x.hairs = {f'{k} {e}': (a.p[:, :, e].astype('f'), None, None, a.corner, a.share) for k, a in all_.items() for e in (0, 1)}
        x.watch()
        moved = {}
        for look, f in FACE.items():
            h = x.pose(self.stand, Face(ears=rig.UP, **f))[1]
            moved[look] = {k: np.stack([h[f'{k} 0'], h[f'{k} 1']], 2)-a.p for k, a in all_.items()}
        x.hairs = kept; x.watch()
        out = {}
        near = {k: np.max([np.abs(moved[look][k]).max((1, 2, 3)) for look in FACE if look != 'breath'], 0) > .015 for k in all_}
        for part, on, names in [(kind+end, on, some) for kind, some in (('fur', list(c.strips)), ('hair', [f'single {k}' for k in c.strands])) if some for end, on in (('', {k: ~near[k] for k in some}), ('_face', near)) if any(on[k].any() for k in some)]:
            single = part.startswith('hair'); m = {k: [] for k in ('p', 'n', 't', 'W', 'tint', 'way', 'sh')+(() if single else ('uv', 'coat'))}; base = 0
            for name in names:
                a, o = all_[name], on[name]; n, l = a.p[o].shape[:2]; two = lambda v: np.repeat(v[o], 2, 1).reshape(-1, v.shape[-1])         # the same on both edges
                i = (np.arange(n)[:, None]*2*l+2*np.arange(l-1)[None]).ravel()+base; base += 2*n*l
                t = np.stack([i, i+1, i+3, i, i+3, i+2], 1).reshape(-1, 3)
                m['t'].append(t[np.arange(len(t)) % (2*l-2) != 2*l-3] if single else t)                  # the last pair of points of a hair is one point
                m['p'].append(a.p[o].reshape(-1, 3)); m['n'].append(two(a.n)); m['tint'].append(a.tint[o].reshape(-1, 3)); m['way'].append(two(a.way)); m['sh'].append(two(a.sh))
                m['W'].append(np.repeat(np.einsum('ij,ijk->ik', a.share[o], self.W[a.corner[o]]), 2*l, 0))
                if not single:
                    m['uv'].append(a.uv[o].reshape(-1, 2)); m['coat'].append(a.coat[o].reshape(-1, 2))
            m = {k: np.concatenate(v) for k, v in m.items()}
            m['shapes'] = {look: (np.concatenate([moved[look][k][on[k]].reshape(-1, 3) for k in names]), None) for look in FACE if (look == 'breath') == (not part.endswith('_face'))}
            P, t = m['p'], m['t']                       # the front of every triangle faces out of the coat like its normals: engines turn the normals of the back round, which would be dark
            back = (np.cross(P[t[:, 1]]-P[t[:, 0]], P[t[:, 2]]-P[t[:, 0]])*m['n'][t].mean(1)).sum(1) < 0; t[back] = t[back][:, ::-1]
            if single:
                keep, t = np.unique(t, return_inverse=True)
                m = {**{k: v[keep] for k, v in m.items() if k not in ('t', 'shapes')}, 't': t.reshape(-1, 3), 'shapes': {k: (v[keep], None) for k, (v, _) in m['shapes'].items()}}
            out[part] = m
        return out, c.count

    def hard(self, level):
        """Claws and the inside of the mouth in one mesh. While the mouth is shut its inside is drawn together behind the lips, as in blend.py."""
        x = self.x; parts = []
        if CLAW[level]:
            rings, step = CLAW[level]
            for k, (p, _, tint, _) in x.claws.items():
                p, tint = (np.broadcast_to(a, (19*18, 3)).reshape(19, 18, 3)[rings][:, ::step].reshape(-1, 3) for a in (p, tint))
                m, r = 18//step, len(rings); i, j = np.meshgrid(np.arange(r-1), np.arange(m), indexing='ij'); f = lambda i, j: i*m+j % m
                q = np.stack([f(i, j), f(i+1, j), f(i+1, j+1), f(i, j+1)], -1).reshape(-1, 4)
                parts.append((p, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), tint, np.tile(self.W[x.beds[k]].mean(0), (len(p), 1)), {}))
        small = lambda k, w: w if k in ('teeth', 'tongue') else (w-[9.6, 0, -7.6])*[.72, .72, .45]+[9.6, 0, -7.6]
        head = np.eye(len(self.bones), dtype='f')[7]
        opened = {name: x.mouth(a) for name, a in zip(map(blend.mouth_name, blend.MOUTH), blend.MOUTH)}
        tongue = lambda *a: back(x.tongue(*a)[0])
        inside = x.within_mouth()
        for k, (w, t, tint, _) in inside.items():
            t = np.asarray(t); t = np.concatenate([t[:, [0, 1, 2]], t[:, [0, 2, 3]]]) if t.shape[1] == 4 else t
            t = fewer(back(x.mouth(16.)[k][0]), t, MOUTH[level][k])
            if not len(t):
                continue
            keep, t = np.unique(t, return_inverse=True); t = t.reshape(-1, 3)
            p = back(small(k, w)); shapes = {n: back(o[k][0])-p for n, o in opened.items()}
            if k == 'tongue':
                w0, at = back(opened['mouth01'][k][0]), tongue(8.)
                shapes.update({f'lick{j+1}': w0+tongue(8., 0., much)-at-p for j, much in enumerate(blend.LICKS)}, tongue_out=w0+tongue(26., .5)-tongue(26.)-p)
            far = np.clip((back(opened[blend.mouth_name(max(blend.MOUTH))][k][0])[:, :1]-43)/8, 0, 1)         # towards the throat it gets dark; engines do not see that by themselves
            tint = tint*((.55+.30*far) if k == 'teeth' else (.10+.42*far))
            parts.append((p[keep], t, tint[keep], np.tile(head, (len(keep), 1)), {n: a[keep] for n, a in shapes.items()}))
        names = list(dict.fromkeys(n for *_, sh in parts for n in sh))
        sizes = np.cumsum([0]+[len(a[0]) for a in parts])
        n = np.concatenate([mesh_normals(p, t) for p, t, *_ in parts])
        return dict(p=np.concatenate([a[0] for a in parts]), n=n, t=np.concatenate([a[1]+b for a, b in zip(parts, sizes)]), tint=cards.expose(np.concatenate([a[2] for a in parts])), W=np.concatenate([a[3] for a in parts]),
                    shapes={k: (np.concatenate([a[4].get(k, np.zeros_like(a[0])) for a in parts]), None) for k in names})

    def balls(self, level):
        out = []
        for j, (c, d, r) in enumerate(self.eyes):
            p, q, _ = eyeball(c, d, r, *EYE[level]); t = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
            t = t[((p-c)@d > -.1*r)[t].any(1)]; keep, t = np.unique(t, return_inverse=True); p = p[keep]
            n = unit(p-c); a = np.arccos(np.clip(n@d, -1, 1))/IRIS; side = unit(np.cross([0, 0, 1.], d)); flat = unit(n-(n@d)[:, None]*d+1e-9)
            out.append((p, n, t.reshape(-1, 3), np.c_[.5+.5*a*(flat@side), .5-.5*a*(flat@np.cross(d, side))], np.tile(np.eye(len(self.bones), dtype='f')[len(self.bones)-2+j], (len(p), 1))))
        return dict(p=np.concatenate([a[0] for a in out]), n=np.concatenate([a[1] for a in out]), t=np.concatenate([out[0][2], out[1][2]+len(out[0][0])]), uv=np.concatenate([a[3] for a in out]), W=np.concatenate([a[4] for a in out]), shapes={})

    def gloss(self, size=512):
        """The nose is wet: roughness (green) and strength of the reflection (alpha) against fur, lips and lids."""
        pix, face, st = paint.atlas()
        c = np.zeros((paint.N, paint.N), 'f'); c[pix[:, 0], pix[:, 1]] = 1-paint.spread(self.furred[:, None], self.x.s.q, face, st)[:, 0]; tip = self.x.s.v[self.x.s.v[:, 0].argmax()]
        c[pix[:, 0], pix[:, 1]] *= np.linalg.norm(paint.spread(self.x.s.v, self.x.s.q, face, st)-tip, axis=1) < 2.2
        c = c.reshape(size, paint.N//size, size, paint.N//size).max((1, 3))
        b = io.BytesIO(); Image.fromarray(np.dstack([np.zeros_like(c), 255*(.80-.50*c), np.zeros_like(c), 255*(.22+.10*c)]).round().astype('u1')).save(b, 'PNG', optimize=True); return b.getvalue()

    # ------------------------------------------------------------ clips
    def clip(self, name):
        """Times and values for every joint and every slider of the face."""
        if not hasattr(self, 'clips'):
            self.clips = {}
        if name in self.clips:
            return self.clips[name]
        c = motion.CLIPS[joints.CLIPS[name]]; n = round(c.long*c.rate)+1; B = len(self.bones)
        T, face, shift = np.empty((n, B-joints.HELPERS, 3, 4)), [], []
        for i in range(n):
            b, look, go = c.at(i/c.rate)
            T[i] = blend.bones_of(b, look, self.x.rig.rest, self.eyes); shift.append(np.asarray(go, float))
            face.append({**blend.opening(look.mouth), 'blink.L': look.shut[0], 'blink.R': look.shut[1], 'breath': look.breath/.3, 'nose': look.nose, 'brow': look.brow, 'puff': look.puff, 'tongue_out': look.tongue/.5, **blend.licking(look.lick)})
        T[..., 3] += np.array(shift)[:, None]
        some = joints.frames(name); H = self.d['M'][self.d['of'] == name].astype(float); H[..., 3] += np.array(shift)[some][:, None]
        t = np.arange(n)/c.rate; old = B-joints.HELPERS-2
        way = lambda j: (T[:, j], np.arange(n)) if j < old else (H[:, j-old], some) if j < B-2 else (T[:, j-joints.HELPERS], np.arange(n))
        out = []
        for j in range(B):                              # each in the space of the joint it hangs on
            m, when = way(j); R, p = m[..., :3], np.einsum('nij,j->ni', m[..., :3], self.at[j])+m[..., 3]
            if self.up[j] >= 0:
                u, _ = way(self.up[j]); u = u[when] if len(u) != len(when) else u
                p = np.einsum('nji,nj->ni', u[..., :3], p-np.einsum('nij,j->ni', u[..., :3], self.at[self.up[j]])-u[..., 3]); R = np.einsum('nji,njk->nik', u[..., :3], R)
            q = Rotation.from_matrix(TURN@R@TURN.T).as_quat(); flip = np.cumprod(np.r_[1, np.where((q[1:]*q[:-1]).sum(1) < 0, -1, 1)]); q = q*flip[:, None]
            p = yup(p)
            a, b_ = thin(t[when], p, CLOSE[0]), thin(t[when], q, CLOSE[1], True)
            rest = yup(self.at[j]-(self.at[self.up[j]] if self.up[j] >= 0 else 0))
            if len(a) > 1 or np.abs(p[0]-rest).max() > CLOSE[0]:
                out.append((j, 'translation', t[when][a], (p[a]*CM).astype('f')))
            if len(b_) > 1 or np.abs(np.abs(q[0])-[0, 0, 0, 1]).max() > 1e-4:
                out.append((j, 'rotation', t[when][b_], q[b_].astype('f')))
        face = {k: np.clip([f[k] for f in face], 0, 1) for k in face[0]}
        self.clips[name] = out, t, face
        return self.clips[name]

    def pace(self):
        """How fast the ground runs by under the walk, metres in a second: the points of the paws that stand."""
        c = motion.CLIPS[joints.CLIPS['walk']]; n = round(c.long*c.rate); low = self.x.s.v[:, 2] < 4
        p = np.array([self.x.rig.place(c.at(i/c.rate)[0])[0][low] for i in range(n)])
        d = np.roll(p, -1, 0)-p; still = (p[..., 2] < .8) & (np.abs(d[..., 2]) < .004)
        return float(-np.median(d[..., 0][still])*c.rate*CM)

    # ------------------------------------------------------------ the file
    def combed(self):
        """The same without the whorl in the white of the ear where its fur parts: there the colours around run into each other."""
        pelt, coat = self.plain; s, c = self.x.s, self.x.coat; n = len(coat); much = cards.parted(s, c, self.white); at = self.place(s.v)[0]; here = np.flatnonzero(much > 0)
        x, y = (np.clip((a*n).astype(int), 0, n-1) for a in (at[:, 0], 1-at[:, 1])); d, i = cKDTree(s.v).query(s.v[here], k=60); w = np.exp(-(d/.15)**2)[..., None]
        calm = (coat[y, x][i]*w).sum(1)/w.sum(1); coat = coat.copy(); pelt = pelt.copy(); mask, fill = np.zeros((n, n), 'f'), np.zeros((n, n, 3), 'f'); r = 3*n//400
        near = np.zeros((n, n), bool); near[y[here], x[here]] = True; Y, X = np.nonzero(maximum_filter(near, 2*r+1)); d, i = cKDTree(at).query(np.c_[(X+.5)/n, 1-(Y+.5)/n], workers=6); full = np.zeros((len(s.v), 3), 'f'); full[here] = calm
        ok = d < .01; mask[Y, X] = much[i]*ok; fill[Y, X] = full[i]*mask[Y, X, None]; k = n/1400; mask = gaussian_filter(mask, k); fill = np.dstack([gaussian_filter(fill[..., j], k) for j in range(3)])
        y, x = np.nonzero(mask > .004); m = mask[y, x, None]; coat[y, x] = coat[y, x]*(1-m)+fill[y, x]; pelt[y, x, :3] = np.round(paint.srgb(coat[y, x])).astype(pelt.dtype)
        return pelt, coat

    def bright(self, level):
        """The picture of the coat for this level, as bytes and as light. The white cheeks lie in the shade of the head, and the stills show them brighter than the page would."""
        white = cards.LEVELS[level].get('white')
        pelt, coat = self.combed()
        if not white:
            return pelt, coat
        s, c = self.x.s, self.x.coat; n = len(coat); pale = np.clip((coat.min(-1)-.2)/.2, 0, 1); y, x = np.nonzero(pale > 0)
        on = (s.v[:, 0] > cards.HEAD)*(c.ear < .02)*np.clip((c.length-.7)/.3, 0, 1); d, i = cKDTree(self.place(s.v)[0]).query(np.c_[(x+.5)/n, 1-(y+.5)/n], workers=6)
        much = np.zeros((n, n), 'f'); much[y, x] = on[i]*(d < .01); much = gaussian_filter(much, n/1000)*pale
        coat = np.minimum(coat*(1+(white['glow'][2]*np.array([1.01, .985, .965], 'f')-1)*much[..., None]), np.maximum(coat, .86))
        pelt = pelt.copy(); y, x = np.nonzero(much > .002); pelt[y, x, :3] = np.round(paint.srgb(coat[y, x])).astype(pelt.dtype)
        return pelt, coat.astype('f')

    def write(self, level, extras):
        self.pelt, self.coat = self.bright(level)
        g = Glb('red panda, game.py')
        parts = dict(skin=self.skin(level)); fur, count = self.fur(level); parts.update(fur); parts.update(self.shells(level)); parts.update(hard=self.hard(level), eyes=self.balls(level))
        dull = lambda f: dict(KHR_materials_specular=dict(specularFactor=f)); g.j['extensionsUsed'] = ['KHR_materials_specular', 'KHR_materials_sheen']
        picture = lambda b, kind, name: dict(index=g.image(b, kind, name))
        size = SIZE[level]; lit = picture(shrunk(self.lit, size//2, light=True), 'image/jpeg', 'light on the hairs'); shell = 'shell' in parts
        coat = picture(shrunk(self.pelt if shell else self.pelt[..., :3], size), 'image/png' if shell else 'image/jpeg', 'coat')
        wet = g.image(self.gloss(), 'image/png', 'gloss')
        looks = dict(skin=g.put('materials', name='skin', pbrMetallicRoughness=dict(baseColorTexture=coat, metallicRoughnessTexture=dict(index=wet), metallicFactor=0, roughnessFactor=1), occlusionTexture=lit, extensions=dict(KHR_materials_specular=dict(specularFactor=1, specularTexture=dict(index=wet)))),
                     hard=g.put('materials', name='hard', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.3), doubleSided=True),
                     eyes=g.put('materials', name='eyes', pbrMetallicRoughness=dict(baseColorTexture=picture(self.eye[0], 'image/png', 'eye'), metallicFactor=0, roughnessFactor=.08), emissiveTexture=picture(self.eye[1], 'image/png', 'light in the eye'), emissiveFactor=[1, 1, 1], extensions=dull(.07)))
        if shell:
            looks['shell'] = g.put('materials', name='shell', pbrMetallicRoughness=dict(baseColorTexture=coat, metallicFactor=0, roughnessFactor=.6), occlusionTexture=lit, alphaMode='MASK', alphaCutoff=CUT, extensions=dull(.22))
        if fur:
            looks['fur'] = looks['fur_face'] = g.put('materials', name='fur', pbrMetallicRoughness=dict(baseColorTexture=picture(self.tuft[0], 'image/png', 'tufts'), metallicFactor=0, roughnessFactor=.62), occlusionTexture=picture(self.tuft[1], 'image/png', 'light in the tufts'), alphaMode='MASK', alphaCutoff=.4, doubleSided=True, extensions={**dull(.22), **SHEEN})
        if 'hair' in fur:
            looks['hair'] = looks['hair_face'] = g.put('materials', name='hair', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.55), doubleSided=True, extensions={**dull(.3), **SHEEN})
        # Skeleton.
        for j, (name, _, at) in enumerate(self.bones):
            g.put('nodes', name=name, translation=[round(float(a), 6) for a in yup(at-(self.at[self.up[j]] if self.up[j] >= 0 else 0))*CM])
        for j, u in enumerate(self.up):
            if u >= 0:
                g.j['nodes'][u].setdefault('children', []).append(j)
        still = np.tile(np.eye(4), (len(self.bones), 1, 1)); still[:, 3, :3] = -yup(self.at)*CM      # columns first
        root = g.put('nodes', name='red_panda', children=[j for j, u in enumerate(self.up) if u < 0])
        body = g.put('skins', name='red_panda', joints=list(range(len(self.bones))), inverseBindMatrices=g.add(still.reshape(-1, 16).astype('f'), plain=True), skeleton=root)
        nodes, sliders, triangles = [root], {}, {}; small = lambda v: np.round(32767*np.clip(v, -1, 1)).astype('i2')
        for name, m in parts.items():
            i, w = few(m['W'])
            a = dict(POSITION=g.add((yup(m['p'])*CM).astype('f'), bounds=True), NORMAL=g.add(yup(unit(m['n'])).astype('f')), JOINTS_0=g.add(i), WEIGHTS_0=g.add(w, norm=True))
            if 'uv' in m:
                a['TEXCOORD_0'] = g.add(m['uv'].astype('f'))
            if 'sh' in m:                               # for web/pelt.js
                a['_HAIR'] = g.add(small(np.c_[yup(m['way'][:, :3]), m['way'][:, 3]]), norm=True); a['_SH'] = g.add(small(np.c_[m['sh'][:, 0], yup(m['sh'][:, 1:])]/cards.DEEPEST), norm=True)
            if 'coat' in m:
                a['_COAT'] = g.add(np.round(65535*m['coat'].clip(0, 1)).astype('u2'), norm=True)
            if 'tint' in m:
                a['COLOR_0'] = g.add(np.round(65535*np.clip(np.c_[m['tint'], np.ones((len(m['tint']), 4-m['tint'].shape[1]))], 0, 1)).astype('u2'), norm=True)
            t = m['t'].astype('u2' if len(m['p']) < 65535 else 'u4')
            prim = dict(attributes=a, indices=g.add(t.ravel(), index=True), material=looks[name]); more = {}
            if m['shapes']:
                prim['targets'] = [dict(POSITION=g.add((yup(p)*CM).astype('f'), bounds=True), **({} if n is None else dict(NORMAL=g.add(yup(n).astype('f'))))) for p, n in m['shapes'].values()]
                more = dict(weights=[0.]*len(m['shapes']), extras=dict(targetNames=list(m['shapes'])))
            k = g.put('nodes', name=name, mesh=g.put('meshes', name=name, primitives=[prim], **more), skin=body)
            nodes.append(k); triangles[name] = len(t)
            if m['shapes']:
                sliders[k] = list(m['shapes'])
        g.j['scenes'][0].update(nodes=nodes, extras=extras)
        # Clips.
        for name in joints.CLIPS:
            tracks, t, face = self.clip(name); ch, sa, times = [], [], {}

            def track(node, path, when, value):
                key = when.tobytes()
                if key not in times:
                    times[key] = g.add(when.astype('f'), bounds=True, plain=True)
                sa.append(dict(input=times[key], output=g.add(value, plain=True), interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1, target=dict(node=node, path=path)))
            for j, path, when, value in tracks:
                track(j, path, when, value)
            for k, names in sliders.items():
                x = np.stack([face[n] for n in names], 1); i = thin(t, x, .004)
                track(k, 'weights', t[i], x[i].astype('f').ravel())
            g.put('animations', name=name, channels=ch, samplers=sa)
        path = OUT/f'red-panda-lod{level}.glb'
        size = g.save(path)
        print(f'{path.name}: {sum(triangles.values())} triangles {triangles}, cards {count}, {size/1e6:.1f} MB', flush=True)

    def food(self):
        """Apple slices and twigs with the clips `eat` and `leaves` of the same length: to be played together with those of the animal, from the same place."""
        g = Glb('red panda, game.py'); look = g.put('materials', name='food', pbrMetallicRoughness=dict(metallicFactor=0, roughnessFactor=.45), doubleSided=True); nodes = []
        for name in ('eat', 'leaves'):
            c = motion.CLIPS[name]; n = round(c.long*c.rate)+1; t = np.arange(n)/c.rate
            all_ = [film.props(c.at(k)[0]) for k in t]; ch, sa = [], []
            for k in all_[0]:
                p, M, shapes, share = blend.carried(k, [np.asarray(m[k], float) for m in all_])
                q, tone, _ = film.looks(k); q = np.asarray(q); f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]) if q.shape[1] == 4 else q
                prim = dict(attributes=dict(POSITION=g.add((yup(p)*CM).astype('f'), bounds=True), NORMAL=g.add(yup(mesh_normals(p, f)).astype('f')), COLOR_0=g.add(np.round(65535*np.clip(np.c_[cards.expose(tone), np.ones(len(tone))], 0, 1)).astype('u2'), norm=True)), indices=g.add(f.astype('u2').ravel(), index=True), material=look)
                more = {}
                if len(shapes):
                    prim['targets'] = [dict(POSITION=g.add((yup(a)*CM).astype('f'), bounds=True)) for a in shapes]; more = dict(weights=[0.]*len(shapes))
                node = g.put('nodes', name=f'{name}_{k}', mesh=g.put('meshes', name=f'{name}_{k}', primitives=[prim], **more)); nodes.append(node)
                turn = Rotation.from_matrix(TURN@M[:, :3, :3]@TURN.T).as_quat(); turn = turn*np.cumprod(np.r_[1, np.where((turn[1:]*turn[:-1]).sum(1) < 0, -1, 1)])[:, None]; go = yup(M[:, :3, 3])
                for path, x, close in (('translation', go*CM, CLOSE[0]*CM), ('rotation', turn, CLOSE[1]), ('weights', share, .003)):
                    if x.shape[1]:
                        i = thin(t, x, close, path == 'rotation')
                        sa.append(dict(input=g.add(t[i].astype('f'), bounds=True, plain=True), output=g.add(x[i].astype('f') if path != 'weights' else x[i].astype('f').ravel(), plain=True), interpolation='LINEAR')); ch.append(dict(sampler=len(sa)-1, target=dict(node=node, path=path)))
            g.put('animations', name=name, channels=ch, samplers=sa)
        g.j['scenes'][0]['nodes'] = nodes
        print(f"red-panda-food.glb: {g.save(OUT/'red-panda-food.glb')/1e6:.1f} MB", flush=True)


def mesh_normals(p, t):
    n = np.cross(p[t[:, 1]]-p[t[:, 0]], p[t[:, 2]]-p[t[:, 0]]); out = np.zeros_like(p, float)
    for j in range(3):
        np.add.at(out, t[:, j], n)
    return unit(out)


def page():
    """The page that plays the files (web/game.html) with the parts of three.js it needs, beside them."""
    three = HERE/'node_modules'/'three'
    if not three.exists():
        return print('no page: three.js is missing, run `npm install` in this folder')
    for f in ('game.html', 'game.js', 'pelt.js', 'steady.js'):
        (OUT/f).write_bytes((HERE/'web'/f).read_bytes())
    (OUT/'lib').mkdir(exist_ok=True)
    for f in ('build/three.webgpu.js', 'build/three.tsl.js', 'build/three.nodes.js', 'build/three.core.js', 'examples/jsm/loaders/GLTFLoader.js', 'examples/jsm/controls/OrbitControls.js', 'examples/jsm/utils/BufferGeometryUtils.js', 'examples/jsm/utils/SkeletonUtils.js'):
        (OUT/'lib'/Path(f).name).write_text((three/f).read_text(encoding='utf-8').replace("'../utils/", "'./"), encoding='utf-8')


def main(*levels):
    t0 = time.time(); say = lambda *a: print(*a, round(time.time()-t0, 1), 's', flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    page()
    G = Game(); say('dressed')
    extras = dict(walk_metres_per_second=round(G.pace(), 3), loops=[k for k in joints.CLIPS if motion.CLIPS[joints.CLIPS[k]].loops])
    for what in levels or (*range(len(cards.LEVELS)), 'food'):
        G.food() if what == 'food' else G.write(int(what), extras); say(what)
    say('done')


if __name__ == '__main__':
    main(*sys.argv[1:])
