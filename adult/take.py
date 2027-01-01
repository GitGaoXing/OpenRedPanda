"""Reads a motion that was made in the Blender file back into a clip like those of motion.py.

    take.py FILE.blend ACTION [NAME]        writes clips/NAME.npz; web.py, film.py and blend.py then know the clip NAME

What is read are the bones that move the skin, not the controls: so whatever moved them, a control, a constraint added by somebody or a recorded movement, comes along.
"""
import sys
from pathlib import Path
import numpy as np
import controls as C
import digits
import motion
import posed
import poses as P
from rig import Face

HERE = Path(__file__).resolve().parent
KEPT = HERE/'clips'
W = C.TURNED


class Reader:
    """Reads the pose of the skeleton `o` as it stands in the scene."""
    def __init__(self, o):
        import bpy
        self.bpy, self.o = bpy, o
        self.names = [f'ctl_{k}' if k[:5] == 'blade' else f'mch_{k}' if k.split('.')[0] in ('upperarm', 'thigh') else k for k in posed.BONES]         # the skin follows these bones only in part
        self.names += [f'{k}.{s}' for s in 'LR' for k in digits.NAMES]+['eye.L', 'eye.R']
        self.index = {k: i for i, k in enumerate(self.names)}
        self.rest = np.linalg.inv(np.array([np.array(o.data.bones[k].matrix_local) for k in self.names]))

    def matrices(self):
        """All bones of `names` as movements from the standing pose, in the axes of the drawings."""
        e = self.o.evaluated_get(self.bpy.context.evaluated_depsgraph_get())
        M = np.array(e.matrix_world)@np.array([np.array(e.pose.bones[k].matrix) for k in self.names])@self.rest@W.T
        return M[:, :3], e

    def now_bones(self):
        """The controls as they stand."""
        e = self.o.evaluated_get(self.bpy.context.evaluated_depsgraph_get())
        return [p for p in e.pose.bones if p.name[:4] == 'ctl_']

    def now(self):
        """The pose: matrices for posed.Posed, the numbers of the digits, the face."""
        self.o.update_tag(); self.bpy.context.view_layer.update()
        M, e = self.matrices()
        T = {k: M[i] for i, k in enumerate(posed.BONES)}
        bends = np.zeros((2, 6, 2))
        for j, (k, s) in enumerate(C.SIDES):
            hand = T[f'hand.{s}'][:, :3]
            root = digits.closing(T[f'hand.{s}'], T[f'fingers.{s}'])[0]      # what a closing hand does to the roots of its digits is no bend of their own
            within = lambda name, i: digits.mirrored(np.c_[root[i].T@hand.T@M[self.index[f'{name}.{s}']][:, :3], np.zeros(3)], k)[:, :3]
            for i, go in enumerate(digits.GO):
                v = within(f'digit{i+1}', i)@go
                bends[j, i] = -np.degrees(np.arcsin(np.clip(v[2], -1, 1)))/(1-digits.UPPER), np.degrees(np.arctan2(v[1], v[0])-np.arctan2(go[1], go[0]))
            m = M[self.index[f'false_thumb.{s}']]
            at = C.side(P.A.FALSE_THUMB, k)
            way = hand.T@(m@np.r_[at, 1]-T[f'hand.{s}']@np.r_[at, 1])*[1, k, 1]
            bends[j, 5, 0] = way@digits.PRESS/(digits.PRESS@digits.PRESS)
        bends[np.abs(bends) < .02] = 0
        return T, bends, self.face(e, T, M)

    def face(self, e, T, M):
        p = e.pose.bones['ctl_face']
        f = {k: float(p[k]) for k in C.FACE}
        shut = f.pop('blink_L'), f.pop('blink_R')
        d = [T['head'][:, :3].T@M[self.index[f'eye.{s}']][:, 0] for _, s in C.SIDES]
        gaze = tuple((float(np.degrees(np.arctan2(y, x))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))) for x, y, z in d)
        ears = []
        for k, s in C.SIDES:
            tip, up, out = np.degrees(np.array(e.pose.bones[f'ctl_ear.{s}'].matrix_basis.to_euler('XYZ')))
            ears.append((k*float(out), float(np.clip(-k*up/C.TILT, -1, 1)), float(tip)))
        return Face(shut=shut, ears=tuple(ears), gaze=gaze, **f)


def choose(bpy, name):
    """Puts the clip `name` on everything that it moves."""
    clip = bpy.data.actions[name]
    for o in bpy.data.objects:
        for owner in (o, getattr(o.data, 'shape_keys', None)):
            slots = [s for s in clip.slots if owner and s.identifier == ('OB' if owner == o else 'KE')+o.name]
            if slots:
                owner.animation_data_create().action = clip
                owner.animation_data.action_slot = slots[0]
    return clip


def food(bpy, names):
    """The points of what the animal eats, in the scene."""
    out, g = {}, bpy.context.evaluated_depsgraph_get()
    for k in names:
        e = bpy.data.objects[k].evaluated_get(g)
        me = e.to_mesh()
        v = np.empty(3*len(me.vertices), 'f'); me.vertices.foreach_get('co', v)
        m = np.array(e.matrix_world)
        out[k] = v.reshape(-1, 3)@m[:3, :3].T+m[:3, 3]
        e.to_mesh_clear()
    return out


def main(path, action, name=None):
    import bpy
    name = name or action.lower().replace(' ', '_')
    if name in motion.OWN or name == 'walk' or not name.isidentifier() or not name.isascii():
        raise SystemExit(f'"{name}" cannot be the name of the new clip: choose another one in plain letters, as third word. Taken are {", ".join(motion.OWN)}')
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    scene = bpy.context.scene
    clip = choose(bpy, action)
    a, b = map(round, clip.frame_range)
    o = bpy.data.objects['skeleton']
    for q in bpy.data.objects:                          # only the bones and the food are read: the skin and the fur need not follow
        if q.type in ('CURVES', 'MESH') and not q.get('food'):
            q.hide_viewport = True
    read, T, bends, faces, held, says = Reader(o), [], [], [], [], {}
    for i in range(a, b+1):
        scene.frame_set(i)
        t, d, f = read.now()
        for p in read.now_bones():
            for k, v in (('location', p.matrix_basis.to_translation()), ('rotation', p.matrix_basis.to_3x3()), *((k, p[k]) for k in p.keys())):
                says.setdefault(f'ctl|{p.name}|{k}', []).append(np.array(v, 'f'))
        T.append(np.array([t[k] for k in posed.BONES])); bends.append(d); faces.append(f)
        held.append(food(bpy, [q.name for q in bpy.data.objects if q.get('food') and q.matrix_world is not None and shown(o, q)]))
    KEPT.mkdir(exist_ok=True)
    flat = {k: np.array([np.asarray(getattr(f, k), float) for f in faces]) for k in Face.__dataclass_fields__}
    says = {k: C.euler(np.array(v), C.order(k.split('|')[1])) if k.endswith('|rotation') else np.array(v) for k, v in says.items()}
    np.savez_compressed(KEPT/f'{name}.npz', title=action, **says, bones=np.array(T, 'f'), digits=np.array(bends, 'f'), rate=scene.render.fps, loops=bool(clip.get('loops', False)),
                        **{f'face_{k}': v for k, v in flat.items()}, **{f'food_{k}': np.array([h[k] for h in held], 'f') for k in (held[0] if held else ())})
    print(f'{name}: {len(T)} frames. Next: web.py FOLDER {name} for the page, blend.py for .blend and .glb')


def shown(o, q):
    """Food that is not eaten in this clip is drawn small as a grain of dust."""
    b = o.pose.bones.get(q.name)
    return b is None or max(b.matrix.to_scale()) > .5


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), *sys.argv[2:4])
