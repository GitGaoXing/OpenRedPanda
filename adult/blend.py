"""Writes a Blender file one can open and play: skin with a skeleton, shape keys for mouth and lids, thinned fur that follows the skin, studio, and the clips as actions.

    blend.py OUT.blend [PIXELS_PER_CM the fur is thinned for]

The films are not made from this file but by film.py, which also keeps the flesh round at sharply bent joints and lets the tips of the hair hang back.
"""
import sys
import time
import numpy as np
import film
import motion
import rig
import poses as P
import face as F
from rig import Face
from shape import M, SIZE, back, own

PLAY = """# Choose a clip: walk, idle, yawn or threat. Then press the play button of this text editor.
NAME = 'threat'

import bpy
clip = bpy.data.actions[NAME]
for o in bpy.data.objects:
    for owner, slot in ((o, 'OB'+o.name), (getattr(o.data, 'shape_keys', None), 'KE'+o.name)):
        if owner and owner.animation_data and owner.animation_data.action:
            owner.animation_data.action = clip
            owner.animation_data.action_slot = next(s for s in clip.slots if s.identifier == slot)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, int(clip.frame_range[1])-1
scene.frame_set(1)
"""
BACK = 'pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2'
LEG = dict(fore=('shoulder', 'upperarm', 'forearm', 'hand', 'fingers'), hind=('hip', 'thigh', 'shin', 'foot', 'toes'))


WAY = 0., .3, .45, .6, .72, .82, .91, 1.                    # moments of the raise at which the skin of the arms is kept as shape keys


def raising(b):
    """Shares of the shape keys of the two arms in a pose: by how far the hands are raised, and for the last two by how far the shoulder blade has moved up or down with a raised hand
    (motion.rearing notes both). On four feet and in clips without raised hands there are none."""
    if not hasattr(b, 'hands'):
        return np.zeros((2, len(WAY)+2))
    out = []
    for hand, bob in zip(b.hands, b.bob):
        w = np.maximum(1-np.abs(np.arange(len(WAY))-np.interp(hand, motion.soft(np.array(WAY)), np.arange(len(WAY)))), 0)*b.reared
        more = np.clip(np.array([bob, -bob])/motion.BOB, 0, 1)*w[-1]
        w[-1] -= more.sum()
        out.append(np.r_[w, more])
    return np.array(out)


def skeleton(r):
    """Name, parent, place and end of every bone in the standing pose, in the order of rig.matrices; then the two ears."""
    b, out = r.rest, []
    s = P.SPINE[1:]
    for i, name in enumerate(BACK):
        out.append((name, BACK[i-1] if i else None, s[i], s[i+1]))
    out.append(('head', BACK[-1], P.SKULL, back([[14.5, 0, -6.5]])[0]))
    for k in rig.KINDS:
        chain = [p*np.array([1, 1 if k[4] == 'L' else -1, 1.]) for p in (P.FORE if k[:4] == 'fore' else P.HIND)]
        tip = P.TIP[k[:4]]+[0, chain[-1][1], .6]
        names = [f'{n}.{k[4]}' for n in LEG[k[:4]]]
        ends = [(chain[0], chain[1]), (chain[1], chain[2]), (chain[2], chain[3]), (chain[3], tip), (tip, tip+[2.2, 0, 0])] if k[:4] == 'fore' else \
               [(s[0], chain[0]), (chain[0], chain[1]), (chain[1], chain[2]), (chain[2], tip), (tip, tip+[2.2, 0, 0])]
        for i, (n, (a, e)) in enumerate(zip(names, ends)):
            out.append((n, names[i-1] if i else ('chest' if k[:4] == 'fore' else 'pelvis'), a, e))
    at, p, _ = rig.tail_frames(b)
    for i in range(rig.TAILS):
        e = p[i+1] if i+1 < rig.TAILS else p[i]+(p[i]-p[i-1])*.6
        out.append((f'tail{i+1:02}', f'tail{i:02}' if i else 'pelvis', p[i], e))
    for s_, n in ((1, 'L'), (-1, 'R')):
        o = back([F.AXIS*[1, s_, 1]])[0]
        out.append((f'ear.{n}', 'head', o, o+[-1, 1.5*s_, 3.]))
    for s_, n in ((1, 'L'), (-1, 'R')):                 # helper bones that make half of the turn of a joint, in the order of rig.helpers
        for name, parent, joint in (('elbow_half', 'upperarm', 2), ('wrist_half', 'forearm', 3)):
            o = P.FORE[joint]*np.array([1, s_, 1.])
            out.append((f'{name}.{n}', f'{parent}.{n}', o, o+[0, 0, 2.]))
    return out


def ears(T, look):
    """Matrices of the ears: the head's, after the turn within the head."""
    out = []
    for s, (turn, lay) in zip((1, -1), look.ears):
        f = rig.ear_turn(s, turn, lay)
        q = back(f(own(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]))))
        m = np.c_[(q[1:]-q[0]).T, q[0]]
        out.append(np.c_[T[7][:, :3]@m[:, :3], T[7][:, :3]@m[:, 3]+T[7][:, 3]])
    return np.array(out)


def bearer(bpy, hair, collection):
    """A mesh with one small square per hair, at its middle; the map 'roots' gives each square a cell of its own."""
    k, half = len(hair), .04
    mid = hair[:, hair.shape[1]//2]
    square = np.array([[0, -half, -half], [0, half, -half], [0, half, half], [0, -half, half]])
    me = bpy.data.meshes.new('lock bearer')
    me.from_pydata((mid[:, None]+square).reshape(-1, 3).tolist(), [], np.arange(4*k).reshape(-1, 4).tolist())
    n = int(np.ceil(np.sqrt(k)))
    cell = np.c_[np.arange(k) % n, np.arange(k)//n]
    corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*.9+.05
    me.uv_layers.new(name='roots').data.foreach_set('uv', ((cell[:, None]+corner)/n).astype('f').ravel())
    o = bpy.data.objects.new('lock bearer', me); collection.objects.link(o)
    o.add_rest_position_attribute = True
    o.hide_render = True; o.display_type = 'BOUNDS'
    return o


def main(out, px=9.):
    t0 = time.time()
    say = lambda *a: print(*a, round(time.time()-t0, 1), 's', flush=True)
    x = film.Actor(px, fine=False)
    r, s = x.rig, x.s
    for name, n in dict(guard=2, middle=4, under=6).items():                  # fewer and thicker hairs, so that the file opens and plays
        p, w, *more = x.hairs[name]
        x.hairs[name] = (p[::n], w[::n]*n**.55, *(m[::n] for m in more))
    small = lambda k, w: w if k in ('teeth', 'tongue') else (w-[9.6, 0, -7.6])*[.72, .72, .45]+[9.6, 0, -7.6]
    # The fur of the lower lip grows on a skin that only the open mouth shows; it waits with that skin behind the lips.
    row, column = x._grown[:2]
    p, *more = (a[:len(row)] for a in x.hairs['apron'])
    n = max(1, len(p)//4000)
    foot = lambda a: own(x.apron_curves(a)[:len(row)])
    x.hairs['apron'] = back(small('apron', foot(1.).reshape(-1, 3))).reshape(p.shape).astype('f')[::n], *(m[::n] for m in more)
    x.roots = np.c_[column/(len(M.rim())+2*film.EXT-1), row/(len(x.apron(1.))-1)][::n]
    from studio import Studio
    b, look = P.standing(), Face()
    solids = dict(x.claws)
    inside = x.within_mouth()
    # While the mouth is shut its lining is drawn together behind the lips.
    for k, (w, *more) in inside.items():
        solids[k] = back(small(k, w)), *more
    keep = x.lips()
    s.q, whole = s.q[keep], s.q
    st = Studio(s, x.coat, x.hairs, solids, x.eyes(b, look, np.zeros(3)), 64, ground=0.)
    s.q = whole
    bpy = st.bpy
    from mathutils import Matrix, Vector
    say('scene')
    bones = skeleton(r)
    arm = bpy.data.armatures.new('skeleton'); arm.display_type = 'STICK'
    rigged = bpy.data.objects.new('skeleton', arm); st.scene.collection.objects.link(rigged)
    rigged.show_in_front = True
    bpy.context.view_layer.objects.active = rigged
    bpy.ops.object.mode_set(mode='EDIT')
    for name, parent, a, e in bones:
        k = arm.edit_bones.new(name); k.head, k.tail = Vector(a), Vector(e)
        if parent:
            k.parent = arm.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    rest = np.array([np.array(arm.bones[n[0]].matrix_local) for n in bones])
    index = {n[0]: i for i, n in enumerate(bones)}
    up = [index[n[1]] if n[1] else -1 for n in bones]
    # Weights.
    W = np.c_[r.led[:, :46], np.zeros((len(s.v), 2), 'f'), r.led[:, 46:]]
    for j, sign in ((0, 1), (1, -1)):
        e = r.pinna*(s.v[:, 1]*sign > 0)
        W[:, 46+j] = e; W[:, 7] -= e
    W[:, 7] = np.maximum(W[:, 7], 0)
    skin = st.skins[0]
    skin.name = 'skin'

    def bind(o, W):
        for j, (name, *_) in enumerate(bones):
            g = o.vertex_groups.new(name=name)
            w = np.round(W[:, j]*200).astype(int)
            for k in np.unique(w[w > 0]):
                g.add(np.flatnonzero(w == k).tolist(), k/200, 'REPLACE')
        m = o.modifiers.new('skeleton', 'ARMATURE'); m.object = rigged
        o.parent = rigged
    # Mouth and lids are shape keys on the skin, worked out by the same functions as in the films.
    skin.shape_key_add(name='rest')

    def key(o, name, v):
        o.shape_key_add(name=name, from_mix=False).data.foreach_set('co', np.asarray(v, 'f').ravel())
    for name, f in (('mouth_half', Face(mouth=13.)), ('mouth_open', Face(mouth=26.)), ('blink.L', Face(shut=(1, 0))), ('blink.R', Face(shut=(0, 1))), ('breath', Face(breath=.3)), ('nose', Face(nose=1.)), ('brow', Face(brow=1.)), ('puff', Face(puff=1.))):
        key(skin, name, r.place(b, f)[0])
    for side, n in ((1, 'L'), (-1, 'R')):               # the skin behind a turned ear slides after it
        key(skin, f'ear_drag.{n}', back(r.h+r.trail(r.h, np.arange(len(r.h)), side)))
    # The skin of a raised arm is laid anew in every pose of the films (rig.Flesh); here it is kept at some moments of the raise.
    ups, near = [motion.rearing(1., a) for a in WAY]+[motion.rearing(1., 1., bob=(k, k)) for k in (motion.BOB, -motion.BOB)], rig.step((s.v[:, 0]-20)/4)*(r.w[:, 7] < .5)
    for j, b_ in enumerate(ups):
        to = r.unposed(b_)-s.v
        for side, n in ((1, 'L'), (-1, 'R')):
            key(skin, f'raise{j}.{n}', s.v+to*(near*(s.v[:, 1]*side > 0))[:, None])
    # So is the throat below a bent head (Flesh.throat), as far as it goes with the head and not with the keys above.
    key(skin, 'throat', s.v+(r.unposed(ups[len(WAY)-1])-s.v)*((1-near)*rig.step((s.v[:, 0]-33)/3))[:, None])
    bind(skin, W)
    m = skin.modifiers.new('round joints', 'CORRECTIVE_SMOOTH'); m.iterations, m.factor = 12, .5
    say('skin')
    for name, o in st.solid.items():
        n = len(o.data.vertices)
        w = np.zeros((n, len(bones)), 'f')
        if name[:4] == 'claw':
            w[:] = W[x.beds[name]].mean(0)
        else:
            w[:, 7] = 1
            o.shape_key_add(name='rest')
            for k, angle in (('mouth_half', 13.), ('mouth_open', 26.)):
                key(o, k, back(x.mouth(angle)[name][0]))
            if name == 'tongue':                        # over the nose, with the lips a little apart
                key(o, 'lick', back(x.mouth(1., 0., 1.)[name][0]))
        bind(o, w)
    for o, n in zip(st.balls, 'LR'):
        o.name = f'eye.{n}'
        w = np.zeros((len(o.data.vertices), len(bones)), 'f'); w[:, 7] = 1
        bind(o, w)
    # Fur: every hair knows its place on the skin by a map in which each face has a cell of its own.
    q = s.q[keep]
    n = int(np.ceil(np.sqrt(len(q))))
    cell = np.c_[np.arange(len(q)) % n, np.arange(len(q))//n].astype(float)
    corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*.9+.05
    uv = (cell[:, None]+corner[None])/n
    layer = skin.data.uv_layers.new(name='roots')
    layer.data.foreach_set('uv', uv.astype('f').ravel())
    skin.add_rest_position_attribute = True
    code = lambda c: c[:, 0].astype(np.int64)*len(s.v)+c[:, 2]
    order = np.argsort(code(q)); known = code(q)[order]
    tree = bpy.data.node_groups.new('fur on skin', 'GeometryNodeTree')
    tree.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    tree.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    a, d, z = tree.nodes.new('NodeGroupInput'), tree.nodes.new('GeometryNodeDeformCurvesOnSurface'), tree.nodes.new('NodeGroupOutput')
    tree.links.new(a.outputs[0], d.inputs[0]); tree.links.new(d.outputs[0], z.inputs[0])
    from scipy.spatial import cKDTree
    middle = cKDTree(s.v[q].mean(1))
    for name, c in st.hair.items():
        _, _, _, corners, w = x.hairs[name]
        o = next(o for o in bpy.data.objects if o.data == c)
        o.name = f'fur {name}'
        if name == 'tufts':
            # The lock goes with the ear (see film.py), but the skin below it does not, so each hair gets a small unseen face of its own.
            under_ = bearer(bpy, x.hairs[name][0], st.scene.collection)
            bind(under_, np.einsum('ij,ijk->ik', w, W[corners]).repeat(4, 0))
            m_ = int(np.ceil(np.sqrt(len(w))))
            at = (np.c_[np.arange(len(w)) % m_, np.arange(len(w))//m_]+.5)/m_
            c.surface, c.surface_uv_map = under_, 'roots'
            c.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE').data.foreach_set('vector', at.astype('f').ravel())
            o.parent = under_
            o.modifiers.new('fur on skin', 'NODES').node_group = tree
            continue
        if name == 'apron':
            under_ = st.solid['apron']
            rows, columns = len(x.apron(1.)), len(M.rim())+2*film.EXT
            i = np.zeros(len(under_.data.loops), int); under_.data.loops.foreach_get('vertex_index', i)
            under_.data.uv_layers.new(name='roots').data.foreach_set('uv', np.c_[i % columns/(columns-1), i//columns/(rows-1)].astype('f').ravel())
            under_.add_rest_position_attribute = True
            c.surface, c.surface_uv_map = under_, 'roots'
            c.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE').data.foreach_set('vector', np.clip(x.roots, .001, .999).astype('f').ravel())
            o.parent = under_
            o.modifiers.new('fur on skin', 'NODES').node_group = tree
            continue
        if name in ('tufts', 'fans', 'whiskers', 'bristles'):
            f = middle.query(x.hairs[name][0][:, 0])[1]
            at = np.full((len(f), 2), .5)
        else:
            k = np.clip(np.searchsorted(known, code(corners)), 0, len(known)-1)
            f = order[k]
            lost = known[k] != code(corners)
            f[lost] = middle.query(x.hairs[name][0][lost, 0])[1]
            at = np.c_[w[:, 1]+w[:, 2], w[:, 2]+w[:, 3]]
            at[lost] = .5
        c.surface, c.surface_uv_map = skin, 'roots'
        c.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE').data.foreach_set('vector', ((cell[f]+.05+.9*np.clip(at, .01, .99))/n).astype('f').ravel())
        o.parent = skin
        o.modifiers.new('fur on skin', 'NODES').node_group = tree
    say('fur')
    # Clips.
    st.scene.render.fps = 30
    inv = np.linalg.inv
    local = np.array([rest[i] if u < 0 else inv(rest[u])@rest[i] for i, u in enumerate(up)])
    keyed = [skin, *(st.solid[k] for k in inside)]
    for name in ('walk', 'idle', 'yawn', 'threat'):
        clip = motion.CLIPS['walk_side' if name == 'walk' else name]
        frames = round(clip.long*clip.rate)+1
        pose, faces = [], []
        for i in range(frames):
            b, look, shift = clip.at(i/clip.rate)
            T = rig.matrices(b, r.rest)
            T = np.concatenate([T, ears(T, look), rig.helpers(T)])
            T = np.concatenate([T, np.tile([[[0, 0, 0, 1.]]], (len(T), 1, 1))], 1)
            now = T@rest
            pose.append(np.array([inv(local[j])@(now[j] if u < 0 else inv(now[u])@now[j]) for j, u in enumerate(up)]))
            half = look.mouth/13
            arms = {f'raise{j}.{n}': w for n, side in zip('LR', raising(b)) for j, w in enumerate(side)}
            faces.append(dict(**arms, mouth_half=min(half, 1)-max(half-1, 0), mouth_open=max(half-1, 0), throat=r.flesh.bowed(b), **{'blink.L': look.shut[0], 'blink.R': look.shut[1], 'breath': look.breath/.3, 'nose': look.nose, 'brow': look.brow, 'puff': look.puff, 'lick': look.lick},
                              **{f'ear_drag.{n}': r.lag(turn, lay) for n, (turn, lay) in zip('LR', look.ears)}))
        act = bpy.data.actions.new(name); act.use_fake_user = True
        rigged.animation_data_create().action = act
        slot = act.slots.new(id_type='OBJECT', name='skeleton'); rigged.animation_data.action_slot = slot
        strip = act.layers.new('all').strips.new(type='KEYFRAME')
        bag = strip.channelbag(slot, ensure=True)

        def curve(bag, path, i, values):
            c = bag.fcurves.new(path, index=i)
            c.keyframe_points.add(frames)
            c.keyframe_points.foreach_set('co', np.c_[np.arange(frames)+1, values].astype('f').ravel())
            c.update()
        pose = np.array(pose)
        for j, (bone, *_) in enumerate(bones):
            turns = [Matrix(p.tolist()).to_quaternion() for p in pose[:, j]]
            for g, h in zip(turns, turns[1:]):
                if g.dot(h) < 0:
                    h.negate()
            for i in range(3):
                curve(bag, f'pose.bones["{bone}"].location', i, pose[:, j, i, 3])
            for i in range(4):
                curve(bag, f'pose.bones["{bone}"].rotation_quaternion', i, [g[i] for g in turns])
        for o in keyed:
            ks = o.data.shape_keys
            slot = act.slots.new(id_type='KEY', name=o.name)
            ks.animation_data_create().action = act
            ks.animation_data.action_slot = slot
            bag = strip.channelbag(slot, ensure=True)
            for k in faces[0]:
                if k in ks.key_blocks:
                    ks.key_blocks[k].slider_min = -1
                    curve(bag, f'key_blocks["{k}"].value', 0, [f[k] for f in faces])
    st.scene.frame_start, st.scene.frame_end = 1, frames-1
    # A camera to begin with, and quick settings.
    cam = motion.CLIPS['threat'].camera(0.)
    st.scene.render.filepath = '//'
    bpy.data.texts.new('choose clip').write(PLAY)
    say('clips')
    st.place(cam, 11.)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    say('saved')


if __name__ == '__main__':
    from pathlib import Path
    main(Path(sys.argv[1]).resolve(), *map(float, sys.argv[2:3]))
