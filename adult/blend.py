"""Writes a Blender file one can open and play: skin with a skeleton, shape keys for mouth and lids, thinned fur that follows the skin, studio, and the clips as actions on controls
(controls.py) that an animator can go on with. take.py reads what was made there back.

    blend.py OUT.blend [PIXELS_PER_CM the fur is thinned for]
    blend.py OUT.glb                                             the same animal without fur as glTF, in metres, for other programs: a lighter skin in the colours of the fur, skeleton, shape keys, clips

The films are not made from this file but by film.py, which also keeps the flesh round at sharply bent joints and lets the tips of the hair hang back.
"""
import sys
import time
import numpy as np
import digits
import animal
import controls
import correct
import film
import handles
import mesh
import motion
import paint
import rig
import poses as P
import face as F
from rig import Face
from shape import back, own

MOST = 8                                                # bones that may move a point: more than that many programs do not read
BACK = 'pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2'
LEG = dict(fore=('shoulder', 'upperarm', 'forearm', 'hand', 'fingers'), hind=('hip', 'thigh', 'shin', 'foot', 'toes'))


MOUTH = 1., 2., 4., 8., 16., 26.                          # openings (degrees) kept as shape keys: the lips part fast at first, so the first ones lie close together


def opening(angle):
    """Shares of the keys of MOUTH for an opening: only the two beside it are used."""
    return dict(zip(map(mouth_name, MOUTH), np.maximum(1-np.abs(np.arange(1, len(MOUTH)+1)-np.interp(angle, (0, *MOUTH), np.arange(len(MOUTH)+1))), 0)))


def mouth_name(angle):
    return f'mouth{angle:02.0f}'


LICKS = .25, .5, .75, 1.                                  # moments of the tongue on its way over the nose


def licking(much):
    """Shares of the keys of LICKS, in the same way."""
    return {f'lick{j+1}': w for j, w in enumerate(np.maximum(1-np.abs(np.arange(1, len(LICKS)+1)-np.interp(much, (0, *LICKS), np.arange(len(LICKS)+1))), 0))}


WAY = 0., .3, .45, .6, .72, .82, .91, 1.                    # moments of the raise at which the skin of the arms is kept as shape keys


def raising(b):
    """Shares of the shape keys of the two arms in a pose: by how far the hands are raised, and for the last two by how far the shoulder blade has moved up or down with a raised hand
    (motion.rearing notes both). On four feet and in clips without raised hands there are none."""
    if not hasattr(b, 'reared'):
        return np.zeros((2, len(WAY)+2))
    out = []
    for hand, bob in zip(b.hands, b.bob):
        w = np.maximum(1-np.abs(np.arange(len(WAY))-np.interp(hand, motion.soft(np.array(WAY)), np.arange(len(WAY)))), 0)*b.reared
        more = np.clip(np.array([bob, -bob])/motion.BOB, 0, 1)*w[-1]
        w[-1] -= more.sum()
        out.append(np.r_[w, more])
    return np.array(out)


LAID = 'walk', 'eat', 'leaves', 'sleep', 'tilt', 'glance', *(k for k in motion.CLIPS if k not in motion.OWN)         # clips in which the skin of the whole body is laid anew in every pose: the rump and the thighs of a sitting animal, the curled trunk, the neck of one that looks back, the elbows of a walking one; and all clips made in Blender
SHAPES, NEAR = 40, .1                                     # of these every third frame is worked out; what the bones leave over is kept as shape keys, at most so many, as few as bring 999 of 1000 points this near, in cm


def settled(r, clips):
    """What bones and helper bones leave over of the skin in the clips of LAID, as the few shapes that hold most of it: shapes (k, points, 3), and for each clip the shares of them in every frame."""
    import hashlib
    from scipy.interpolate import CubicSpline
    text = repr((LAID, SHAPES, NEAR)).encode()+b''.join(p.read_bytes() for p in sorted(mesh.HERE.glob('*.py')) if p.name not in ('blend.py', 'studio.py', 'film.py', 'web.py', 'coat.py', 'fur.py', 'paint.py', 'unwrap.py', 'controls.py', 'correct.py', 'take.py', 'handles.py', 'panel.py'))+correct.made_()+(mesh.S.DRAWINGS/'panda.py').read_bytes()+(mesh.S.DRAWINGS/'skin.py').read_bytes()+(mesh.S.DRAWINGS/'lines.json').read_bytes()
    path = mesh.KEPT/f'laid_{len(r.v)}_{hashlib.sha1(text).hexdigest()[:8]}.npz'
    if path.exists():
        d = np.load(path)
        return upwards(d['shapes'], {k: d[k] for k in LAID})
    X, at = correct.along(['walk_side' if k == 'walk' else k for k in LAID]), [correct.thirds(clips[k]) for k in LAID]
    X = X.reshape(len(X), -1)
    e, U = np.linalg.eigh((X@X.T).astype(float)); U = U[:, ::-1][:, :SHAPES]
    B = U.T.astype('f')@X
    for k in range(8, SHAPES+1, 4):
        off = np.linalg.norm((X[::7]-U[::7, :k].astype('f')@B[:k]).reshape(-1, len(r.v), 3), axis=2)
        if np.percentile(off, 99.9) < NEAR:
            break
    U, B = U[:, :k], B[:k]
    print(f'laid skin: {len(X)} poses, {k} shapes, 999 of 1000 points within {np.percentile(off, 99.9)*10:.1f} mm, farthest {off.max()*10:.1f} mm', flush=True)
    most = np.abs(U).max(0)                              # so that no slider goes beyond 1
    shares, a = {}, 0
    for name, i in zip(LAID, at):
        shares[name] = CubicSpline(i, U[a:a+len(i)]/most)(np.arange(i[-1]+1)); a += len(i)
    B = (B*most[:, None]).reshape(k, -1, 3)
    for old in mesh.KEPT.glob(f'laid_{len(r.v)}_????????.npz'):
        old.unlink()
    np.savez(path, shapes=B, **shares)
    return upwards(B, shares)


def upwards(B, shares):
    """The same with shares from 0 to 1 only, as programs that read the .glb cut off what lies below: one more shape, the first, is there in full all through these clips and holds what that takes away."""
    every = np.concatenate(list(shares.values()))
    low = np.minimum(every.min(0), 0); most = every.max(0)-low
    return np.concatenate([np.tensordot(low, B, 1)[None], B*most[:, None, None]]).astype('f'), {k: np.c_[np.ones(len(s)), (s-low)/most] for k, s in shares.items()}


def carried(name, frames):
    """An apple slice or a twig through a clip, `frames` being its points in every frame: its resting form, the way of its bone as (n, 4, 4) from the first frame on, and what is left of its movement (bites, bending leaves) as shapes and shares."""
    P0 = frames[0]; c0 = P0.mean(0)
    M, rest = [], []
    for p in frames:
        c = p.mean(0)
        u, _, vt = np.linalg.svd((P0-c0).T@(p-c))
        R = vt.T@np.diag([1, 1, np.sign(np.linalg.det(vt.T@u.T))])@u.T
        m = np.eye(4); m[:3, :3] = R; m[:3, 3] = c-R@c0
        M.append(m); rest.append(((p-m[:3, 3])@R-P0).ravel())
    X = np.array(rest)
    if np.abs(X).max() < 1e-3:
        return P0, np.array(M), np.zeros((0, *P0.shape)), np.zeros((len(M), 0))
    U, S, B = np.linalg.svd(X, full_matrices=False)
    left = np.sqrt(np.maximum(1-np.cumsum(S**2)/np.sum(S**2), 0))*np.linalg.norm(X)/np.sqrt(len(X)*len(P0))
    k = min(int(np.argmax(left < .015))+1 if (left < .015).any() else 60, 60)
    off = np.linalg.norm((X-(U[:, :k]*S[:k])@B[:k]).reshape(len(X), -1, 3), axis=2)
    print(f'{name}: {k} shapes, farthest point {off.max()*10:.1f} mm off', flush=True)
    share = U[:, :k]*S[:k]; low, most = share.min(0), np.ptp(share, axis=0)
    # Shares from 0 to 1 only: programs that read the .glb cut off what lies below. What that takes away is part of the resting form.
    return P0+(low@B[:k]).reshape(P0.shape), np.array(M), (B[:k]*most[:, None]).reshape(k, *P0.shape), (share-low)/most


def skeleton(r, eyes_=()):
    """Name, parent, place and end of every bone in the standing pose, in the order of rig.matrices; then scalp and ear of both sides, the helper bones, the digits and the eyes."""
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
    for name, parent, at in (('scalp', 'head', F.ROOT), ('ear', 'scalp', F.CORNER)):       # an ear is let down or raised with the scalp round it, and turns by itself on that
        for s_, n in ((1, 'L'), (-1, 'R')):
            o = back([at*[1, s_, 1]])[0]
            out.append((f'{name}.{n}', parent if parent == 'head' else f'{parent}.{n}', o, o+[-1, 1.5*s_, 3.]))
    for s_, n in ((1, 'L'), (-1, 'R')):                 # helper bones that make half of the turn of a joint, in the order of rig.helpers
        for name, parent, joint in (('elbow_half', 'upperarm', 2), ('wrist_half', 'forearm', 3)):
            o = P.FORE[joint]*np.array([1, s_, 1.])
            out.append((f'{name}.{n}', f'{parent}.{n}', o, o+[0, 0, 2.]))
    for s_, n in ((1, 'L'), (-1, 'R')):                 # in the order of digits.bones
        m = np.array([1, s_, 1.])
        for go, a, e in zip(digits.GO, digits.ROOT, digits.MIDDLE):
            name = digits.NAMES[2*sum(o[0][:5] == 'digit' and o[0][-1] == n and '_' not in o[0] for o in out)]
            out += [(f'{name}.{n}', f'hand.{n}', a*m, e*m), (f'{name}_tip.{n}', f'{name}.{n}', e*m, (e+go)*m)]
        out.append((f'false_thumb.{n}', f'hand.{n}', P.A.FALSE_THUMB*m, (P.A.FALSE_THUMB+[1., 0, 0])*m))
    for (c, *_), n in zip(eyes_, 'LR'):
        out.append((f'eye.{n}', 'head', c, c+[2., 0, 0]))
    return out


def looking(T, eyes_, look):
    """Matrices of the eyes: the head's, after the turn within it (as film.Actor.eyes)."""
    return np.array([np.c_[T[7][:, :3]@R, T[7][:, :3]@(c-R@c)+T[7][:, 3]] for (c, *_), R in zip(eyes_, (P.turn(a, 'z')@P.turn(e) for a, e in look.gazes()))])


def bones_of(b, look, rest, eyes_):
    """The matrices of all bones of `skeleton` in a pose."""
    T = rig.matrices(b, rest)
    return np.concatenate([T, ears(T, look), rig.helpers(T), digits.bones(b), looking(T, eyes_, look)])


def ears(T, look):
    """Matrices of the scalp round both ears and of the ears: the head's, after the movement within the head."""
    out = []
    for f in [F.settled(s, min(1-up, 1.)) for s, (_, up, _) in zip((1, -1), look.ears)]+[F.moved(s, *ear) for s, ear in zip((1, -1), look.ears)]:
        q = back(f(own(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]]))))
        m = np.c_[(q[1:]-q[0]).T, q[0]]
        out.append(np.c_[T[7][:, :3]@m[:, :3], T[7][:, :3]@m[:, 3]+T[7][:, 3]])
    return np.array(out)


def refined(s):
    """Reads values at the points of the net of mesh.PLAIN at those of the skin `s`."""
    v, q = mesh.build(mesh.PLAIN)
    coat = animal.dress(mesh.PLAIN)[2]
    if len(coat.v) == len(s.v):
        return lambda p: p
    m = rig.read(coat.v, coat.n, s.v, s.n)
    return lambda p: m@p


def faces_driven(rigged, objects):
    """Drivers from the sliders of the face to the shape keys of skin and mouth: what `opening` and `licking` work out."""
    def hats(at):
        at = [0., *at]
        for i in range(1, len(at)):
            up = f'(a-{at[i-1]:g})/{at[i]-at[i-1]:g}'
            yield f'max(min({up},({at[i+1]:g}-a)/{at[i+1]-at[i]:g}),0)' if i+1 < len(at) else f'clamp({up},0,1)'
    says = {mouth_name(a): ('mouth', x) for a, x in zip(MOUTH, hats(MOUTH))}
    says.update({f'lick{j+1}': ('lick', x) for j, x in enumerate(hats(LICKS))})
    says.update({'blink.L': ('blink_L', 'a'), 'blink.R': ('blink_R', 'a'), 'breath': ('breath', 'a/.3'), 'tongue_out': ('tongue', 'a/.5'), **{k: (k, 'a') for k in ('nose', 'brow', 'puff')}})
    for o in objects:
        for k in o.data.shape_keys.key_blocks:
            if k.name in says:
                k.slider_min, k.slider_max = -2, 2
                prop, x = says[k.name]
                controls.drive(k.driver_add('value').driver, rigged, x, dict(a=('ctl_face', prop)))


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


def grow(bpy, st, x, skin, bind, W):
    """The hairs as curves that follow the skin."""
    s = x.s
    # Fur: every hair knows its place on the skin by a map in which each face has a cell of its own.
    q = s.q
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


def patterned(bpy, skin, q):
    """Lays the pattern with its painted layer on the skin as a texture, through the map 'pattern'. Returns the picture."""
    skin.data.uv_layers.new(name='pattern').data.foreach_set('uv', paint.unwrap.places(q).astype('f').ravel())
    im = bpy.data.images.load(str(paint.write()))
    im.name = 'pattern'; im.pack()
    n = skin.data.materials[0].node_tree.nodes.new('ShaderNodeTexImage')               # to be joined to the base colour by whoever wants to see it on the bare skin: under the fur the skin is darker
    n.name = n.label = 'pattern'; n.image = im
    return im


def export(bpy, out, objects, rigged, pattern):
    """Writes the objects as glTF. It knows no hair, no nodes and only metres."""
    from mathutils import Matrix
    unit = .01
    for o in objects:
        for name in ('nose', 'rough'):
            if name in o.data.attributes:
                o.data.attributes.remove(o.data.attributes[name])
        rough = o.data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value
        mat = bpy.data.materials.new(o.name); mat.use_nodes = True
        n = mat.node_tree.nodes; b = n['Principled BSDF']; b.inputs['Roughness'].default_value = .8 if o.name == 'skin' else rough
        if o.name == 'skin':
            a = n.new('ShaderNodeTexImage'); a.image = pattern
            o.data.color_attributes.remove(o.data.color_attributes['tint'])
        else:
            a = n.new('ShaderNodeVertexColor'); a.layer_name = 'tint'
            o.data.color_attributes.active_color_index = o.data.color_attributes.render_color_index = list(o.data.color_attributes.keys()).index('tint')
        mat.node_tree.links.new(a.outputs[0], b.inputs['Base Color'])
        o.data.materials.clear(); o.data.materials.append(mat)
        keys = o.data.shape_keys
        for data in [o.data.vertices]+([k.data for k in keys.key_blocks] if keys else []):
            v = np.empty(3*len(data), 'f'); data.foreach_get('co', v); data.foreach_set('co', v*unit)
        o.data.update()
    bpy.context.view_layer.objects.active = rigged
    bpy.ops.object.mode_set(mode='EDIT')
    ends = [(k, k.head*unit, k.tail*unit) for k in rigged.data.edit_bones]
    for k, a, e in ends:
        k.head, k.tail = a, e
    bpy.ops.object.mode_set(mode='OBJECT')
    for act in bpy.data.actions:
        for bag in act.layers[0].strips[0].channelbags:
            for c in bag.fcurves:
                p = np.empty(2*len(c.keyframe_points), 'f'); c.keyframe_points.foreach_get('co', p)
                if c.data_path.endswith('.location'):
                    p[1::2] *= unit
                c.keyframe_points.foreach_set('co', p)
                for k in c.keyframe_points:
                    k.interpolation = 'LINEAR'
                c.update()
    bpy.context.scene.unit_settings.scale_length = 1.
    # A clip moves the skeleton and the shape keys of several objects: tracks of one name become one clip.
    for owner, kind in [(rigged, 'OBJECT')]+[(o.data.shape_keys, 'KEY') for o in objects if o.data.shape_keys]:
        name = 'skeleton' if kind == 'OBJECT' else next(o.name for o in objects if o.data.shape_keys == owner)
        owner.animation_data.action = None
        for act in bpy.data.actions:
            track = owner.animation_data.nla_tracks.new(); track.name = act.name
            strip = track.strips.new(act.name, 1, act)
            strip.action_slot = next(s for s in act.slots if s.target_id_type == kind and s.name_display == name)
            strip.action_frame_start, strip.action_frame_end = act.frame_range              # before it had a slot it was one frame long
            strip.frame_start, strip.frame_end = act.frame_range
    for k in rigged.pose.bones:                         # without a clip it stands, and there is no food
        k.matrix_basis = Matrix.Identity(4)
        if k.name[:-1] in film.PROPS:
            k.scale = (.001,)*3
    bpy.ops.object.select_all(action='DESELECT')
    for o in (rigged, *objects):
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(out), export_format='GLB', use_selection=True, export_yup=True, export_animation_mode='NLA_TRACKS', export_force_sampling=False, export_morph=True, export_morph_normal=False, export_rest_position_armature=False,
                              export_all_influences=True, export_vertex_color='MATERIAL', export_extras=False, export_optimize_animation_size=True)


def main(out, px=9.):
    t0 = time.time()
    say = lambda *a: print(*a, round(time.time()-t0, 1), 's', flush=True)
    plain = str(out).endswith('.glb')
    x = film.Actor(px, mesh.PLAIN if plain else mesh.MIDDLE)
    r, s = x.rig, x.s
    if plain:
        x.hairs = {}
    for name, n in dict(guard=2, middle=4, under=6).items() if not plain else ():                  # fewer and thicker hairs, so that the file opens and plays
        p, w, *more = x.hairs[name]
        x.hairs[name] = (p[::n], w[::n]*n**.55, *(m[::n] for m in more))
    small = lambda k, w: w if k in ('teeth', 'tongue') else (w-[9.6, 0, -7.6])*[.72, .72, .45]+[9.6, 0, -7.6]
    from studio import Studio
    b, look = P.standing(), Face()
    solids = dict(x.claws)
    inside = x.within_mouth()
    # While the mouth is shut its lining is drawn together behind the lips.
    for k, (w, *more) in inside.items():
        solids[k] = back(small(k, w)), *more
    CLIPS = {k: motion.CLIPS['walk_side' if k == 'walk' else k] for k in ('walk', 'idle', 'yawn', 'threat', *LAID)}
    laid, shares = settled(r, CLIPS) if plain else (np.zeros((0, len(s.v), 3)), {})
    say('laid skin')
    # Each apple slice and each twig hangs on a bone of its own and is drawn small as a grain of dust in the clips that have none.
    held, eats = {}, {}
    for name in LAID:
        c = CLIPS[name]
        moments = [film.props(c.at(i/c.rate)[0]) for i in range(round(c.long*c.rate)+1)]
        for k in moments[0]:
            held[k], eats[k] = carried(k, [np.asarray(m[k], float) for m in moments]), name
            solids[k] = held[k][0], *film.looks(k)
    st = Studio(s, x.coat, x.hairs, solids, x.eyes(b, look, np.zeros(3)), 64, ground=0.)
    bpy = st.bpy
    from mathutils import Matrix, Vector
    say('scene')
    eyes_ = animal.eyes(x.skin)
    bones = skeleton(r, eyes_)
    limbs = len(bones)
    bones += [(k, None, p[0].mean(0), p[0].mean(0)+[0, 0, 2.]) for k, p in held.items()]
    if plain:
        arm = bpy.data.armatures.new('skeleton'); arm.display_type = 'STICK'
        rigged = bpy.data.objects.new('skeleton', arm); st.scene.collection.objects.link(rigged)
        bpy.context.view_layer.objects.active = rigged
        bpy.ops.object.mode_set(mode='EDIT')
        for name, parent, a, e in bones:
            k = arm.edit_bones.new(name); k.head, k.tail = Vector(a), Vector(e)
            if parent:
                k.parent = arm.edit_bones[parent]
        bpy.ops.object.mode_set(mode='OBJECT')
        axes = np.eye(4)
    else:
        rigged = controls.build(bpy, st.scene.collection, bones)
        arm, axes = rigged.data, np.linalg.inv(controls.TURNED)
    rest = np.array([np.array(arm.bones[n[0]].matrix_local) for n in bones])
    index = {n[0]: i for i, n in enumerate(bones)}
    up = [index[n[1]] if n[1] and plain else -1 for n in bones]
    # Weights.
    W = np.c_[r.led[:, :46], np.zeros((len(s.v), 4), 'f'), r.led[:, 46:], np.zeros((len(s.v), 2+len(held)), 'f')]
    for j, sign in ((0, 1), (1, -1)):
        on = s.v[:, 1]*sign > 0
        W[:, 48+j] = r.pinna*on; W[:, 46+j] = np.maximum(r.scalp-r.pinna, 0)*on
        W[:, 7] -= W[:, 46+j]+W[:, 48+j]
    W[:, 7] = np.maximum(W[:, 7], 0)
    W[W < np.sort(W, 1)[:, -MOST][:, None]] = 0            # what a point of the toes loses by that is at most half a millimetre of its way
    W /= W.sum(1, keepdims=True)
    skin = st.skin
    skin.name = 'skin'
    pattern = patterned(bpy, skin, s.q)
    say('pattern')

    def bind(o, W):
        for j, (name, *_) in enumerate(bones):
            g = o.vertex_groups.new(name=name)
            w = np.round(W[:, j]*200).astype(int)
            for k in np.unique(w[w > 0]):
                g.add(np.flatnonzero(w == k).tolist(), k/200, 'REPLACE')
        m = o.modifiers.new('skeleton', 'ARMATURE'); m.object = rigged
        o.parent = rigged
        o.matrix_parent_inverse = rigged.matrix_world.inverted()
    # Mouth and lids are shape keys on the skin, worked out by the same functions as in the films.
    skin.shape_key_add(name='rest')

    def key(o, name, v):
        o.shape_key_add(name=name, from_mix=False).data.foreach_set('co', np.asarray(v, 'f').ravel())
    for name, f in (*((mouth_name(a), dict(mouth=a)) for a in MOUTH), ('blink.L', dict(shut=(1, 0))), ('blink.R', dict(shut=(0, 1))), ('breath', dict(breath=.3)), ('nose', dict(nose=1.)), ('brow', dict(brow=1.)), ('puff', dict(puff=1.))):
        key(skin, name, r.place(b, Face(ears=rig.UP, **f))[0])
    if plain:
        # The skin of a raised arm is laid anew in every pose of the films (rig.Flesh); here it is kept at some moments of the raise.
        ups, near = [motion.rearing(1., a) for a in WAY]+[motion.rearing(1., 1., bob=(k, k)) for k in (motion.BOB, -motion.BOB)], rig.step((s.v[:, 0]-20)/4)*(r.w[:, 7] < .5)
        for j, b_ in enumerate(ups):
            to = r.unposed(b_)-s.v
            for side, n in ((1, 'L'), (-1, 'R')):
                key(skin, f'raise{j}.{n}', s.v+to*(near*np.heaviside(np.round(s.v[:, 1]*side, 6), .5))[:, None])
        # So is the throat below a bent head (Flesh.throat), as far as it goes with the head and not with the keys above.
        key(skin, 'throat', s.v+(r.unposed(ups[len(WAY)-1])-s.v)*((1-near)*rig.step((s.v[:, 0]-33)/3))[:, None])
        for j, p in enumerate(laid):
            key(skin, f'laid{j:02}', s.v+p)
    else:                                               # here the pose itself brings about what the bones leave over
        by_pose = correct.shapes()
        finer = refined(s)
        for j, p in enumerate(by_pose['shapes']):
            key(skin, f'pose{j:02}', s.v+finer(p))
    bind(skin, W)
    say('skin')
    for name, o in st.solid.items():
        n = len(o.data.vertices)
        w = np.zeros((n, len(bones)), 'f')
        if name[:4] == 'claw':
            w[:] = W[x.beds[name]].mean(0)
        elif name in held:
            w[:, limbs+list(held).index(name)] = 1
            if len(held[name][2]):
                o.shape_key_add(name='rest')
                for j, p in enumerate(held[name][2]):
                    key(o, f'{name}_{j:02}', held[name][0]+p)
        else:
            w[:, 7] = 1
            o.shape_key_add(name='rest')
            for angle in MOUTH:
                key(o, mouth_name(angle), back(x.mouth(angle)[name][0]))
            if name == 'tongue':                        # over the nose, with the lips a little apart
                w0, at = back(x.mouth(1.)[name][0]), lambda *a: back(x.tongue(*a)[0])
                for j, much in enumerate(LICKS):
                    key(o, f'lick{j+1}', w0+at(8., 0., much)-at(8.))
                key(o, 'tongue_out', w0+at(26., .5)-at(26.))
        bind(o, w)
    for o, n in zip(st.balls, 'LR'):
        o.name = f'eye.{n}'
        w = np.zeros((len(o.data.vertices), len(bones)), 'f'); w[:, index[f'eye.{n}']] = 1
        bind(o, w)
    if not plain:
        grow(bpy, st, x, skin, bind, W)
        say('fur')
    # Clips.
    st.scene.render.fps = 30
    inv = np.linalg.inv
    local = np.array([rest[i] if u < 0 else inv(rest[u])@rest[i] for i, u in enumerate(up)])
    keyed = [skin, *(st.solid[k] for k in inside), *(st.solid[k] for k in held if len(held[k][2]))]
    if not plain:
        correct.drive(bpy, rigged, skin, by_pose, st.scene.collection)
        faces_driven(rigged, [skin, *(st.solid[k] for k in inside)])
        keyed = keyed[1+len(inside):]
        say('drivers')
    for name, clip in CLIPS.items():
        frames = round(clip.long*clip.rate)+1
        pose, faces, states = [], [], []
        for i in range(frames):
            b, look, shift = state = clip.at(i/clip.rate)
            states.append(state)
            T = bones_of(b, look, r.rest, eyes_)
            T = np.concatenate([T, np.tile([[[0, 0, 0, 1.]]], (len(T), 1, 1))], 1)
            T = np.concatenate([T, *([held[k][1][i]] if eats[k] == name else [np.eye(4)] for k in held)])
            now = axes@T@np.linalg.inv(axes)@rest
            pose.append(np.array([inv(local[j])@(now[j] if u < 0 else inv(now[u])@now[j]) for j, u in enumerate(up)]))
            arms = {f'raise{j}.{n}': w for n, side in zip('LR', raising(b)) for j, w in enumerate(side)}
            more = {f'laid{j:02}': w for j, w in enumerate(shares[name][i] if name in shares else np.zeros(len(laid)))}
            more.update({f'{k}_{j:02}': w for k in held for j, w in enumerate(held[k][3][i] if eats[k] == name else np.zeros(len(held[k][2])))})
            faces.append(dict(**arms, **more, **opening(look.mouth), throat=0. if name in LAID else r.flesh.bowed(b), **{'blink.L': look.shut[0], 'blink.R': look.shut[1], 'breath': look.breath/.3, 'nose': look.nose, 'brow': look.brow, 'puff': look.puff, 'tongue_out': look.tongue/.5}, **licking(look.lick)))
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
        if not plain:
            keys_ = controls.write(bpy, rigged, bag, getattr(clip, 'controls', None) or controls.Values(states))
            print(f'{name}: {frames} frames, {keys_} keys on the controls', flush=True)
        for j, (bone, *_) in enumerate(bones):
            if not plain and bone not in held:          # moved by the controls
                continue
            turns = [Matrix(p.tolist()).to_quaternion() for p in pose[:, j]]
            for g, h in zip(turns, turns[1:]):
                if g.dot(h) < 0:
                    h.negate()
            for i in range(3):
                curve(bag, f'pose.bones["{bone}"].location', i, pose[:, j, i, 3])
            for i in range(4):
                curve(bag, f'pose.bones["{bone}"].rotation_quaternion', i, [g[i] for g in turns])
            if bone in held:
                for i in range(3):
                    curve(bag, f'pose.bones["{bone}"].scale', i, np.full(frames, 1. if eats[bone] == name else .001))
        for o in keyed:
            ks = o.data.shape_keys
            slot = act.slots.new(id_type='KEY', name=o.name)
            ks.animation_data_create().action = act
            ks.animation_data.action_slot = slot
            bag = strip.channelbag(slot, ensure=True)
            for k in faces[0]:
                if k in ks.key_blocks:
                    curve(bag, f'key_blocks["{k}"].value', 0, [f[k] for f in faces])
    st.scene.frame_start, st.scene.frame_end = 1, frames-1
    if plain:
        say('clips')
        export(bpy, out, [skin, *st.solid.values(), *st.balls], rigged, pattern)
        return say('saved')
    # A camera to begin with, and quick settings.
    cam = motion.CLIPS['threat'].camera(0.)
    st.scene.render.filepath = '//'
    st.scene.unit_settings.system, st.scene.unit_settings.scale_length, st.scene.unit_settings.length_unit = 'METRIC', .01, 'CENTIMETERS'          # one unit is a centimetre
    handles.dress(bpy, rigged, {n[0] for n in bones})
    for o in [skin, *st.solid.values(), *st.balls, *(o for o in bpy.data.objects if o.type == 'CURVES')]:
        o.hide_select = o != rigged                      # so that a click takes a control
    for k in held:
        st.solid[k]['food'] = True                       # take.py reads the points of these
    say('clips')
    st.place(cam, 11.)
    bpy.context.view_layer.objects.active = rigged; rigged.select_set(True)
    bpy.ops.object.mode_set(mode='POSE')
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    say('saved')


if __name__ == '__main__':
    from pathlib import Path
    main(Path(sys.argv[1]).resolve(), *map(float, sys.argv[2:3]))
