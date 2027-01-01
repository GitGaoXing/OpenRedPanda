"""Controls for animators in the Blender file: rings and boxes to drag, and the bones follow.

Every control stands for a number that the poses of motion.py are made of: where a foot stands and how it is turned, how far the chest is turned, where a stretch of the tail points. So the clips of
motion.py can be written onto the controls without change (`Values`), and what somebody makes in Blender can be read back as a pose (`take.py`).

The file holds three kinds of bones. `ctl_` are the controls. `mch_` are helpers that carry out what the controls say, by constraints and drivers only: nothing in the file has to run a script. The
bones that move the skin hang on the helpers. All controls but those of the free arm lie along the axes of the animal in the standing pose, so their numbers are plain centimetres and degrees.

The animal of the drawings looks along +x with its left at +y. Blender mirrors poses across x, so the skeleton stands turned: its x is the left side of the animal, its y points to the tail.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import shape                                           # noqa: F401  (finds the drawings)
import digits
import motion
import poses as P
import rig
import face as F
from shape import back, SIZE

TURN = np.array([[0., 1, 0], [-1, 0, 0], [0, 0, 1]])    # from the axes of the drawings to those of the skeleton
SIDES = (1, 'L'), (-1, 'R')
BACK = 'pelvis', 'loin1', 'loin2', 'chest1', 'chest', 'neck1', 'neck2'
SHARE = dict(loin1=.2, loin2=.45, chest1=.75, neck1=.3, neck2=.6)       # how far a bone between hips and chest, or chest and head, turns with the one in front
RINGS = 0., 6., 13., 24., 38.                           # way of the controls along the tail
HIPS = P.HIND[0]*[1, 0, 1]
PIN = P.FORE[0]+(P.FORE[1]-P.FORE[0])*P.PIVOT
GROUND = dict(hind=np.array([P.TIP['hind'][0], 4.3, 0]), fore=np.array([P.TIP['fore'][0], 4.4, 0]))        # what a foot turns about: the front of its sole
BALL = {k: P.BALL[k]+[0, GROUND[k][1], 0] for k in GROUND}        # and what its toes bend about as it rolls off the ground
POLE = 18.                                              # how far the points that knee and elbow face stand from hip and shoulder
FAR = 30.                                               # how far in front of the eyes stands what they look at
EYE = np.radians(22)                                    # how far an eye turns before its edge would show
FULL = .999                                             # share of its length to which a leg stretches, as in poses.reach
TILT = 20.                                              # degrees of the control of an ear for `up` = 1
ORDER = dict(head='YXZ')                                # order of the turns of a control; for all others XYZ
_, TAIL, TAILAXES = rig.tail_frames(P.standing())
WAYS = rig.tail_frames(P.standing())[0]
BEND = {'hind': P.bend(P.HIND[:3]), 'fore': P.bend(P.FORE[1:4])}
BLADE = lambda dx: np.clip(1.6*(dx+2), -16, 31)         # degrees the shoulder blade follows a hand that stands `dx` cm further forward than in the standing pose
GLIDE = .05                                             # cm it slides for each of them
FIST = 75.                                              # degrees every digit bends in a full fist
FACE = dict(mouth=('张嘴', 0, 26), tongue=('伸舌', 0, .5), lick=('舔鼻子', 0, 1), blink_L=('左眼闭', 0, 1), blink_R=('右眼闭', 0, 1), brow=('眉', -1, 1.2), nose=('鼻头', 0, 1), puff=('胡须垫', 0, 1), fan=('胡须前摆', -10, 20), breath=('吸气', 0, .3))
unit = lambda a: np.asarray(a, float)/np.linalg.norm(a)
side = lambda p, k: np.asarray(p, float)*[1, k, 1]


def euler(R, order='XYZ'):
    """Angles (n, 3) in Blender's sense of turns (n, 3, 3) given in the axes of the skeleton, without jumps of a full turn."""
    r = np.asarray(R, float)
    a = Rotation.from_matrix(r).as_euler(order.lower())          # small letters: about fixed axes, one after the other
    a = np.unwrap(a, axis=0)
    a -= 2*np.pi*np.round(a[:1]/(2*np.pi))
    out = np.zeros_like(a)
    for i, c in enumerate(order):
        out[:, 'XYZ'.index(c)] = a[:, i]
    return out


def order(control):
    return ORDER.get(control[4:], 'XYZ')


def between(A, B, u):
    """Turns a share `u` of the way from A to B."""
    r = Rotation.from_matrix(A)
    return (r*Rotation.from_rotvec((r.inv()*Rotation.from_matrix(B)).as_rotvec()*u)).as_matrix()


def interpolated(R, at):
    """Turns of the rings (n, 5, 3, 3) at the ways `at`: (n, len(at), 3, 3)."""
    at = np.clip(at, RINGS[0], RINGS[-1])
    i = np.clip(np.searchsorted(RINGS, at, side='right')-1, 0, len(RINGS)-2)
    u = (at-np.take(RINGS, i))/(np.take(RINGS, i+1)-np.take(RINGS, i))
    return np.stack([between(R[:, a], R[:, a+1], w) for a, w in zip(i, u)], 1)


# ---------------------------------------------------------------- the skeleton in Blender
class Skeleton:
    """Collects bones, constraints and drivers and builds them. Places are given in the axes of the drawings."""
    def __init__(self):
        self.bones, self.cons, self.drivers, self.props, self.shapes, self.orders = {}, [], [], [], {}, {}

    def bone(self, name, at, parent=None, to=None, long=2., axes=None):
        """A bone at a place. With `to` it points there, otherwise its axes are those of the animal; `axes` sets them freely (columns, in the axes of the skeleton)."""
        at = TURN@np.asarray(at, float)
        if to is not None:
            y = TURN@np.asarray(to, float)-at
            long = np.linalg.norm(y); y = y/long
            x = np.array([1., 0, 0])-y[0]*y if abs(y[0]) < .95 else np.array([0, 0, 1.])-y[2]*y
            x = unit(x); axes = np.stack([x, y, np.cross(x, y)], 1)
        self.bones[name] = at, np.eye(3) if axes is None else np.asarray(axes, float), long, parent
        return name

    def con(self, bone, kind, target=None, driven=None, **more):
        self.cons.append((bone, kind, target, driven, more))

    def drive(self, bone, path, i, expression, **variables):
        """`variables`: name = (bone, property) or (bone, 'LOC_X') and the like for its movement against its parent, or (bone, 'FROM other bone') for the angle between the two."""
        self.drivers.append((bone, path, i, expression, variables))

    def prop(self, bone, name, value, low, high, about):
        self.props.append((bone, name, value, low, high, about))

    def matrix(self, name):
        m = np.eye(4); at, axes, *_ = self.bones[name]
        m[:3, :3], m[:3, 3] = axes, at
        return m


def layout():
    """The whole skeleton of controls and helpers, and which helper carries which bone of the skin."""
    s, carry = Skeleton(), {}
    s.bone('ctl_root', (18, 0, 0), long=6)
    s.bone('ctl_body', HIPS, 'ctl_root', long=5)
    s.bone('ctl_hips', HIPS, 'ctl_body', long=4)
    s.bone('ctl_chest', P.SPINE[5], 'ctl_body', long=4)
    carry['pelvis'] = 'ctl_hips'
    # The back: every bone starts where the one behind it ends.
    last = 'ctl_hips'
    for i, k in enumerate(BACK[1:], 2):
        at = P.SPINE[i]
        s.bone(f'mch_end_{k}', at, last)
        if k == 'chest':
            s.bone('mch_chest', at, 'ctl_root')
            s.con('mch_chest', 'COPY_LOCATION', 'mch_end_chest')
            s.con('mch_chest', 'COPY_ROTATION', 'ctl_chest')
            last = carry[k] = 'mch_chest'
            s.bone('mch_follow_head', P.SKULL, 'ctl_root')
            s.bone('mch_over_chest', P.SKULL, 'mch_chest')
            s.con('mch_follow_head', 'COPY_LOCATION', 'mch_over_chest')
            s.con('mch_follow_head', 'COPY_ROTATION', 'mch_chest', driven=('a', dict(a=('ctl_head', 'follow'))))
            s.bone('ctl_head', P.SKULL, 'mch_follow_head', long=4)
            continue
        neck = k[:4] == 'neck'
        s.bone(f'mch_turn_{k}', at, 'mch_chest' if neck else 'ctl_hips')
        s.con(f'mch_turn_{k}', 'COPY_ROTATION', 'ctl_head' if neck else 'ctl_chest', driven=(f'a*{SHARE[k]}', dict(a=('ctl_head', 'neck'))) if neck else None, influence=SHARE[k])
        s.bone(f'ctl_{k}', at, f'mch_turn_{k}', long=2.5)
        s.con(f'ctl_{k}', 'COPY_LOCATION', f'mch_end_{k}')
        last = carry[k] = f'ctl_{k}'
    # The head sits on the end of the neck; its control may push it off.
    s.bone('mch_neck_end', P.SKULL, last)
    s.bone('mch_head_seat', P.SKULL, 'ctl_root')
    s.con('mch_head_seat', 'COPY_LOCATION', 'mch_neck_end')
    s.con('mch_head_seat', 'COPY_ROTATION', 'mch_follow_head')
    s.bone('mch_head', P.SKULL, 'mch_head_seat')
    for i, c in enumerate('XYZ'):
        s.drive('mch_head', 'location', i, 'a', a=('ctl_head', f'raw{c}'))
    s.con('mch_head', 'COPY_ROTATION', 'ctl_head')
    carry['head'] = 'mch_head'
    s.prop('ctl_head', 'follow', 0., 0, 1, '0：身体转，头的朝向不变；1：头跟着胸转')
    s.prop('ctl_head', 'neck', 1., 0, 1, '脖子跟着头转多少')
    eyes(s, carry)
    ears(s, carry)
    for k, n in SIDES:
        hind(s, carry, k, n)
        fore(s, carry, k, n)
    tail(s, carry)
    s.bone('ctl_face', P.SKULL+[0, 0, 11], 'mch_head', long=2)
    for name, (about, low, high) in FACE.items():
        s.prop('ctl_face', name, .45 if name == 'brow' else 0., low, high, about)
    return s, carry


def eyes(s, carry):
    import animal
    from shape import Skin
    c = back(Skin().eye.c)
    mid = np.asarray(c, float)*[1, 0, 1]
    s.bone('mch_look_head', mid+[FAR, 0, 0], 'mch_head')
    s.bone('mch_look', mid+[FAR, 0, 0], 'ctl_root')
    s.con('mch_look', 'COPY_TRANSFORMS', 'mch_look_head', driven=('a', dict(a=('ctl_look', 'follow'))))
    s.bone('ctl_look', mid+[FAR, 0, 0], 'mch_look', long=3)
    s.prop('ctl_look', 'follow', 1., 0, 1, '1：目标跟着头走；0：目标留在原地，眼睛盯住它')
    for k, n in SIDES:
        at = side(c, k)
        s.bone(f'ctl_look.{n}', at+[FAR, 0, 0], 'ctl_look', long=1.5)     # each eye has its own point, so that both look the same way
        s.bone(f'mch_eye.{n}', at, 'mch_head', to=at+[2, 0, 0])
        s.con(f'mch_eye.{n}', 'DAMPED_TRACK', f'ctl_look.{n}')
        s.con(f'mch_eye.{n}', 'LIMIT_ROTATION', use_limit_x=True, use_limit_z=True, min_x=-EYE, max_x=EYE, min_z=-EYE, max_z=EYE, owner_space='LOCAL')
        carry[f'eye.{n}'] = f'mch_eye.{n}'


def ears(s, carry):
    """earmove.py in bones: an ear is let down or raised with the scalp round it, then turns by itself."""
    from earmove import CORNER, ROOT, SETTLE
    axis = unit(SETTLE[0]); much = float(np.linalg.norm(SETTLE[0]))
    for k, n in SIDES:
        root, corner = back([side(ROOT, k)])[0], back([side(CORNER, k)])[0]
        y = TURN@(axis*[k, 1, k])                       # the axis of a mirrored turn
        x = unit(np.cross(y, [0, 0, 1.])); axes = np.stack([x, y, np.cross(x, y)], 1)
        go = axes.T@TURN@side(SETTLE[1]*SIZE, k)
        up = 'clamp(a/{:.5f},-1,1)'.format(-k*np.radians(TILT))
        low = f'min(1-{up},1)'
        ear = dict(a=(f'ctl_ear.{n}', 'rawRY'))
        s.bone(f'mch_scalp.{n}', root, 'mch_head', axes=axes)
        s.drive(f'mch_scalp.{n}', 'rotation_euler', 1, f'{much:.5f}*{low}', **ear)
        for i in range(3):
            s.drive(f'mch_scalp.{n}', 'location', i, f'{go[i]:.5f}*{low}', **ear)
        s.bone(f'mch_ear_place.{n}', corner, f'mch_scalp.{n}')
        s.bone(f'mch_ear_root.{n}', corner, 'mch_head')
        s.con(f'mch_ear_root.{n}', 'COPY_LOCATION', f'mch_ear_place.{n}')
        s.bone(f'mch_ear_turn.{n}', corner, f'mch_ear_root.{n}')
        s.orders[f'mch_ear_turn.{n}'] = 'ZXY'
        more = f'max(-{up},0)'
        s.drive(f'mch_ear_turn.{n}', 'rotation_euler', 2, 'clamp(a,-1,1)', a=(f'ctl_ear.{n}', 'rawRZ'))
        s.drive(f'mch_ear_turn.{n}', 'rotation_euler', 0, 'clamp(a,-.5,.5)', a=(f'ctl_ear.{n}', 'rawRX'))
        s.drive(f'mch_ear_turn.{n}', 'rotation_euler', 1, f'{-k}*(.4*max({k}*b,0)-{np.radians(28):.5f}*{more})', b=(f'ctl_ear.{n}', 'rawRZ'), **ear)
        s.drive(f'mch_ear_turn.{n}', 'location', 0, f'{k*.15*SIZE:.5f}*{more}', **ear)
        s.drive(f'mch_ear_turn.{n}', 'location', 2, f'{-.45*SIZE:.5f}*{more}', **ear)
        s.bone(f'mch_ear.{n}', corner, f'mch_ear_turn.{n}', axes=axes)
        s.drive(f'mch_ear.{n}', 'rotation_euler', 1, f'{much:.5f}*{low}', **ear)
        s.bone(f'ctl_ear.{n}', corner, 'mch_head', long=2.5)
        carry[f'scalp.{n}'], carry[f'ear.{n}'] = f'mch_scalp.{n}', f'mch_ear.{n}'


def limb(s, name, n, base, joints, foot, hold, turns):
    """Two bones that reach from a joint to a foot: they are solved once, then laid onto the solution by the smallest turns, as poses.reach and poses.hinged do. `turns` is the control that says whether the upper bone turns about itself. Returns the two bones and the one that carries the skin of the upper one."""
    a, b, c = joints
    up, low = (f'mch_{k}.{n}' for k in name)
    s.bone(f'mch_goal_{name[0]}.{n}', c, foot)
    s.bone(f'mch_reach_{name[0]}.{n}', c, 'ctl_root')
    s.con(f'mch_reach_{name[0]}.{n}', 'COPY_LOCATION', f'mch_goal_{name[0]}.{n}')
    s.bone(f'mch_joint_{name[0]}.{n}', a, base)
    s.con(f'mch_reach_{name[0]}.{n}', 'LIMIT_DISTANCE', f'mch_joint_{name[0]}.{n}', distance=float(FULL*(np.linalg.norm(b-a)+np.linalg.norm(c-b))), limit_mode='LIMITDIST_INSIDE')
    s.bone(f'mch_ik_{name[0]}.{n}', a, base, to=b)
    s.bone(f'mch_ik_{name[1]}.{n}', b, f'mch_ik_{name[0]}.{n}', to=c)
    s.con(f'mch_ik_{name[1]}.{n}', 'IK', f'mch_reach_{name[0]}.{n}', pole=hold, chain_count=2, use_stretch=False, iterations=500)
    # Seen from the bone, x is the hinge at its far end and z the way in which the lower bone bends. So the upper one, once it points at elbow or knee, only has to turn about itself until z faces the far end.
    u, v = TURN@unit(b-a), TURN@unit(c-b)
    x = unit(np.cross(u, v)); x = x*np.sign(x[0]); z = np.cross(x, u)
    s.bone(up, a, base, axes=np.stack([x, u, z], 1), long=float(np.linalg.norm(b-a)))
    s.con(up, 'DAMPED_TRACK', f'mch_ik_{name[1]}.{n}')
    s.con(up, 'LOCKED_TRACK', f'mch_reach_{name[0]}.{n}', driven=('a', dict(a=(turns, 'roll'))), lock_axis='LOCK_Y', track_axis='TRACK_Z' if z@v > 0 else 'TRACK_NEGATIVE_Z')
    # The skin over the upper bone takes a share of that turn only, see poses.slack.
    share, late = P.SLACK['fore' if name[0] == 'upperarm' else 'hind']
    skin = s.bone(f'mch_{name[0]}_skin.{n}', a, base, axes=np.stack([x, u, z], 1), long=float(np.linalg.norm(b-a)))
    s.con(skin, 'DAMPED_TRACK', f'mch_ik_{name[1]}.{n}')
    if share:
        plain = s.bone(f'mch_{name[0]}_plain.{n}', a, base, axes=np.stack([x, u, z], 1), long=float(np.linalg.norm(b-a)))      # the bone as it would be without that turn
        s.con(plain, 'DAMPED_TRACK', f'mch_ik_{name[1]}.{n}')
        s.con(skin, 'LOCKED_TRACK', f'mch_reach_{name[0]}.{n}', driven=(f'{share}*a*b*b/(b*b+{np.radians(late)**2:.6f})', dict(a=(turns, 'roll'), b=(up, f'FROM {plain}'))), lock_axis='LOCK_Y', track_axis='TRACK_Z' if z@v > 0 else 'TRACK_NEGATIVE_Z')
    s.bone(low, b, up, to=c)
    s.con(low, 'DAMPED_TRACK', f'mch_ik_{name[1]}.{n}', head_tail=1.)
    return up, low, skin


def aim(s, kind, k, n, base):
    """What knee or elbow faces: a point that goes with hip or shoulder."""
    a = side(P.HIND[0] if kind == 'hind' else P.FORE[1], k)
    s.bone(f'mch_at_{kind}.{n}', a, base)
    s.bone(f'mch_aim_{kind}.{n}', a, 'ctl_body')
    s.con(f'mch_aim_{kind}.{n}', 'COPY_LOCATION', f'mch_at_{kind}.{n}')
    return s.bone(f"ctl_{'knee' if kind == 'hind' else 'elbow'}.{n}", a+POLE*unit(side(BEND[kind], k)), f'mch_aim_{kind}.{n}', long=1.5)


def foot_(s, kind, k, n, base, free=None):
    """Heel and front of a foot on its control `base`: the heel lifts about the knuckles of the toes, which stay on the ground."""
    at = side(GROUND[kind], k)
    ctl = f"ctl_{'foot' if kind == 'hind' else 'hand'}.{n}"
    s.prop(ctl, 'heel', 0., -30, 90, '脚跟抬起，脚尖留在地上（度）')
    s.prop(ctl, 'toes', 0., -40, 130, '脚掌前端往下弯（度）')
    s.prop(ctl, 'roll', 1., 0, 1, '大臂或大腿绕自己的长轴转，让肘或膝只往一个方向弯；0：不转（只有吃竹叶这段用）')
    s.bone(f'mch_roll_{kind}.{n}', side(BALL[kind], k), base)
    s.drive(f'mch_roll_{kind}.{n}', 'rotation_euler', 0, 'radians(a)'+('*(1-b)' if free else ''), a=(ctl, 'heel'), **(dict(b=free) if free else {}))
    s.bone(f'mch_front_{kind}.{n}', at, base)
    s.drive(f'mch_front_{kind}.{n}', 'rotation_euler', 0, 'radians(a)', a=(ctl, 'toes'))
    return f'mch_roll_{kind}.{n}', f'mch_front_{kind}.{n}'


def hind(s, carry, k, n):
    joints = [side(p, k) for p in P.HIND[:3]]
    s.bone(f'ctl_foot.{n}', side(GROUND['hind'], k), 'ctl_root', long=3)
    roll, front = foot_(s, 'hind', k, n, f'ctl_foot.{n}')
    up, low, skin = limb(s, ('thigh', 'shin'), n, 'ctl_hips', joints, roll, aim(s, 'hind', k, n, 'ctl_hips'), f'ctl_foot.{n}')
    s.bone(f'mch_foot.{n}', joints[2], low)
    s.con(f'mch_foot.{n}', 'COPY_ROTATION', roll)
    s.bone(f'mch_toes.{n}', side(BALL['hind'], k), f'mch_foot.{n}')
    s.con(f'mch_toes.{n}', 'COPY_ROTATION', front)
    carry.update({f'hip.{n}': 'ctl_hips', f'thigh.{n}': skin, f'shin.{n}': low, f'foot.{n}': f'mch_foot.{n}', f'toes.{n}': f'mch_toes.{n}'})


def fore(s, carry, k, n):
    top, sho, elb, wri, toe = [side(p, k) for p in P.FORE]
    at, ctl = side(GROUND['fore'], k), f'ctl_hand.{n}'
    # The hand goes with the ground, the chest or the head.
    s.bone(f'mch_space_hand.{n}', at, 'ctl_root')
    s.con(f'mch_space_hand.{n}', 'ARMATURE', [('ctl_root', 'a<.5'), ('mch_chest', 'a>.5 and a<1.5'), ('mch_head', 'a>1.5')], driven=dict(a=(ctl, 'space')))
    s.bone(ctl, at, f'mch_space_hand.{n}', long=3)
    s.prop(ctl, 'space', 0, 0, 2, '手跟着谁走：0 地面，1 胸，2 头')
    s.prop(ctl, 'raise', 0., 0, 1, '举手：大臂往外打开，前臂竖起，往外斜 30 度')
    s.prop(ctl, 'free', 0., 0, 1, '0：拖手，臂自己弯；1：转大臂和前臂')
    s.prop(ctl, 'twist', .5, 0, 1, '手转的时候前臂跟着转多少')
    s.prop(ctl, 'fist', 0., -.3, 1, '握')
    s.prop(ctl, 'thumb', 0., 0, 1, '伪拇指往里顶')
    s.prop(ctl, 'blade', 1., 0, 1, '肩胛自动跟着手前后走多少')
    raised, free = (ctl, 'raise'), (ctl, 'free')
    # The shoulder blade follows a hand that goes forwards, or takes its place under a raised one.
    s.bone(f'mch_reached.{n}', wri, ctl)
    s.bone(f'mch_seen.{n}', wri, 'mch_chest')
    s.con(f'mch_seen.{n}', 'COPY_LOCATION', f'mch_reached.{n}')
    pin = side(PIN, k)
    s.bone(f'mch_blade.{n}', pin, 'mch_chest')
    auto = 'c*clamp(1.6*(2-y),-16,31)'
    var = dict(y=(f'mch_seen.{n}', 'LOC_Y'), c=(ctl, 'blade'), r=raised)
    s.drive(f'mch_blade.{n}', 'rotation_euler', 0, f'-radians({auto}*(1-smoothstep(0,.3,r))+{motion.BLADE}*smoothstep(0,1,r))', **var)
    s.drive(f'mch_blade.{n}', 'location', 1, f'-{GLIDE}*{auto}*(1-smoothstep(0,.3,r))', **var)
    blade = s.bone(f'ctl_blade.{n}', pin, f'mch_blade.{n}', long=3)
    s.bone(f'mch_shoulder_at.{n}', sho, blade)
    s.bone(f'mch_shoulder_seen.{n}', sho, 'mch_chest')
    s.con(f'mch_shoulder_seen.{n}', 'COPY_LOCATION', f'mch_shoulder_at.{n}')
    s.bone(f'mch_shoulder.{n}', sho, 'mch_chest')      # the skin over the shoulder blade takes part of its movement, as in rig.matrices
    for i, c in enumerate('XYZ'):
        s.drive(f'mch_shoulder.{n}', 'location', i, 'a' if c != 'Z' else 'a*.3 if a>0 else a', a=(f'mch_shoulder_seen.{n}', f'LOC_{c}'))
    s.con(f'mch_shoulder.{n}', 'COPY_ROTATION', blade, influence=.5)
    elbow = aim(s, 'fore', k, n, blade)
    # The way of a raised hand, kept as an action that the slider runs through; the controls on it move the raised hand and the point its elbow faces a little.
    s.bone(f'mch_way.{n}', at, f'mch_aim_fore.{n}')
    s.con(f'mch_way.{n}', 'ACTION', driven=('a', dict(a=raised)))
    s.bone(f'ctl_raised.{n}', at, f'mch_way.{n}', long=3)
    s.bone(f'mch_way_elbow.{n}', sho+POLE*unit(side(BEND['fore'], k)), f'mch_aim_fore.{n}')
    s.con(f'mch_way_elbow.{n}', 'ACTION', driven=('a', dict(a=raised)))
    s.bone(f'ctl_raised_elbow.{n}', sho+POLE*unit(side(BEND['fore'], k)), f'mch_way_elbow.{n}', long=3)
    # The free arm: upper arm, forearm and hand turned one by one.
    s.bone(f'ctl_free_upperarm.{n}', sho, blade, to=elb)
    s.bone(f'ctl_free_forearm.{n}', elb, f'ctl_free_upperarm.{n}', to=wri)
    s.bone(f'ctl_free_hand.{n}', wri, f'ctl_free_forearm.{n}', long=3)
    s.bone(f'mch_free_front.{n}', at, f'ctl_free_hand.{n}')
    s.bone(f'mch_hold.{n}', at, 'ctl_root')
    s.bone(f'mch_hold_elbow.{n}', sho+POLE*unit(side(BEND['fore'], k)), 'ctl_root')
    into = f'smoothstep(0,.3,a)', dict(a=raised)
    for b, kind, (one, two, three) in ((f'mch_hold.{n}', 'COPY_TRANSFORMS', (ctl, f'ctl_raised.{n}', f'mch_free_front.{n}')), (f'mch_hold_elbow.{n}', 'COPY_LOCATION', (elbow, f'ctl_raised_elbow.{n}', f'ctl_free_forearm.{n}'))):
        s.con(b, kind, one); s.con(b, kind, two, driven=into); s.con(b, kind, three, driven=('a', dict(a=free)))
    roll, front = foot_(s, 'fore', k, n, f'mch_hold.{n}', free)
    up, low, skin = limb(s, ('upperarm', 'forearm'), n, blade, [sho, elb, wri], roll, f'mch_hold_elbow.{n}', ctl)
    # The two bones of the forearm let the hand turn about its length: the skin of the forearm takes a share of that.
    s.bone(f'mch_untwisted.{n}', elb, up, to=wri)
    s.con(f'mch_untwisted.{n}', 'DAMPED_TRACK', f'mch_ik_forearm.{n}', head_tail=1.)
    along = s.matrix(low)[:3, :3]
    s.bone(f'mch_hand_along.{n}', wri, roll, axes=along)
    s.bone(f'mch_twist.{n}', wri, f'mch_untwisted.{n}', axes=along)
    s.con(f'mch_twist.{n}', 'COPY_ROTATION', f'mch_hand_along.{n}')
    s.drive(low, 'rotation_euler', 1, 'a*b', a=(f'mch_twist.{n}', 'TWIST_Y'), b=(ctl, 'twist'))
    s.bone(f'mch_hand.{n}', wri, low)
    s.con(f'mch_hand.{n}', 'COPY_ROTATION', roll)
    s.bone(f'mch_fingers.{n}', side(BALL['fore'], k), f'mch_hand.{n}')
    s.con(f'mch_fingers.{n}', 'COPY_ROTATION', front)
    carry.update({f'shoulder.{n}': f'mch_shoulder.{n}', f'upperarm.{n}': skin, f'forearm.{n}': low, f'hand.{n}': f'mch_hand.{n}', f'fingers.{n}': f'mch_fingers.{n}'})
    # Helper bones that make half of the turn of a joint.
    for name, a, b, p in (('elbow_half', skin, low, elb), ('wrist_half', low, f'mch_hand.{n}', wri)):
        s.bone(f'mch_{name}_full.{n}', p, b)
        s.bone(f'mch_{name}.{n}', p, a)
        s.con(f'mch_{name}.{n}', 'COPY_ROTATION', f'mch_{name}_full.{n}', influence=.5)
        carry[f'{name}.{n}'] = f'mch_{name}.{n}'
    # Digits: digits.py in bones. A front of the foot that bends far turns the roots of the digits too: `first` is their share of the turn. Bent upwards (s < 0), as the hand rolls off the ground, they turn at the roots alone.
    bent = dict(a=(f'mch_fingers.{n}', f'FROM mch_hand.{n}'), s=(f'mch_fingers.{n}', 'TWIST_X'))
    first = f'{digits.FIRST}*max(a-{np.radians(digits.CLOSED):.4f},0)/(a+.00001)'
    for i in range(5):
        go = side(digits.GO[i], k)
        root, mid = side(digits.ROOT[i], k), side(digits.MIDDLE[i], k)
        c, lo, fr, hi = f'ctl_digit{i+1}.{n}', f'mch_digit{i+1}.{n}', f'mch_digit{i+1}_front.{n}', f'mch_digit{i+1}_tip.{n}'
        s.bone(c, root, f'mch_hand.{n}', to=root+go*2.4)
        s.bone(f'mch_digit{i+1}_root.{n}', root, f'mch_hand.{n}')
        s.con(f'mch_digit{i+1}_root.{n}', 'COPY_ROTATION', f'mch_fingers.{n}', driven=(f'{digits.LAID[i]:.4f} if s<0 else {first}', bent), local=True)
        s.bone(lo, root, f'mch_digit{i+1}_root.{n}', to=root+go)
        turn = f'{{}}*clamp(a+{np.radians(FIST):.4f}*f,-1,1.6)'                      # a digit bends towards the palm
        var = dict(a=(c, 'rawRX'), f=(ctl, 'fist'))
        s.drive(lo, 'rotation_euler', 0, turn.format(f'{1-digits.UPPER:.2f}'), **var)
        s.drive(lo, 'rotation_euler', 2, 'clamp(a,-.4,.4)', a=(c, 'rawRZ'))
        s.bone(fr, mid if i in digits.SHORT else at, lo)
        s.con(fr, 'COPY_ROTATION', f'mch_fingers.{n}', driven=(f'0 if s<0 else 1-{first}', bent), local=True)
        s.bone(hi, mid, fr, to=mid+go)
        s.drive(hi, 'rotation_euler', 0, turn.format(f'{digits.UPPER:.2f}'), **var)
        carry[f'digit{i+1}.{n}'], carry[f'digit{i+1}_tip.{n}'] = lo, hi
    s.bone(f'mch_false_thumb.{n}', side(P.A.FALSE_THUMB, k), f'mch_hand.{n}')
    press = TURN@side(digits.PRESS, k)
    for i in range(3):
        s.drive(f'mch_false_thumb.{n}', 'location', i, f'{press[i]:.4f}*clamp(a+f,0,1)', a=(ctl, 'thumb'), f=(ctl, 'fist'))
    carry[f'false_thumb.{n}'] = f'mch_false_thumb.{n}'


def tail(s, carry):
    """Five rings turn the tail; between two of them its bones share the turn, and each starts where the one before it ends."""
    s.bone('mch_tail_root', P.A.ROOT, 'ctl_hips')
    s.bone('mch_tail_base', P.A.ROOT, 'ctl_root')
    s.con('mch_tail_base', 'COPY_LOCATION', 'mch_tail_root')
    s.con('mch_tail_base', 'COPY_ROTATION', 'ctl_hips', driven=('a', dict(a=('ctl_tail1', 'follow'))))
    line = P.standing()
    last = 'mch_tail_base'
    for j, w in enumerate(RINGS):
        at = np.array([np.interp(w, line.way, line.tail_line[:, i]) for i in range(3)])
        last = s.bone(f'ctl_tail{j+1}', at, last, long=2.5)
    s.prop('ctl_tail1', 'follow', 1., 0, 1, '1：尾巴跟着盆骨转；0：尾巴朝向不变')
    for i, w in enumerate(WAYS):
        a = int(np.clip(np.searchsorted(RINGS, w, side='right')-1, 0, len(RINGS)-2))
        u = float(np.clip((w-RINGS[a])/(RINGS[a+1]-RINGS[a]), 0, 1))
        s.bone(f'mch_tailturn{i+1:02}', TAIL[i], 'mch_tail_base')
        s.con(f'mch_tailturn{i+1:02}', 'COPY_ROTATION', f'ctl_tail{a+1}')
        s.con(f'mch_tailturn{i+1:02}', 'COPY_ROTATION', f'ctl_tail{a+2}', influence=u)
        s.bone(f'ctl_tailbone{i+1:02}', TAIL[i], f'mch_tailturn{i+1:02}', long=1.5)
    for i in range(len(WAYS)):
        name = f'{i+1:02}'
        s.bone(f'mch_tail{name}', TAIL[i], 'mch_tail_base')
        if i:
            s.con(f'mch_tail{name}', 'COPY_LOCATION', f'mch_tailend{i:02}')
        s.con(f'mch_tail{name}', 'COPY_ROTATION', f'ctl_tailbone{name}')
        if i+1 < len(WAYS):                             # the piece between two bones has the mean of their turns
            s.bone(f'mch_tailpiece{name}', TAIL[i], f'mch_tail{name}')
            s.con(f'mch_tailpiece{name}', 'COPY_ROTATION', f'ctl_tailbone{i+2:02}', influence=.5)
            s.bone(f'mch_tailend{name}', TAIL[i+1], f'mch_tailpiece{name}')
            for j, c in enumerate('XYZ'):
                s.drive(f'mch_tailend{name}', 'location', j, 'a', a=(f'ctl_tailbone{i+2:02}', f'raw{c}'))
        carry[f'tail{name}'] = f'mch_tail{name}'


# ---------------------------------------------------------------- the poses of motion.py on the controls
class Values:
    """What every control has to say for a clip to come out as motion.py has it: {(control, channel): one number per frame}. Channels are 'location', 'rotation' (n, 3) or the name of a property."""
    def __init__(self, states):
        """`states`: (body, face, shift) for every frame."""
        self.out, n = {}, len(states)
        B, looks = [b for b, *_ in states], [f for _, f, _ in states]
        turned = lambda f: np.array([TURN@f(b).R@TURN.T for b in B])
        place = lambda f: np.array([TURN@f(b) for b in B])
        self.put('ctl_root', location=np.array([TURN@np.asarray(s, float) for *_, s in states]))
        hips, chest, head = turned(lambda b: b.pelvis), turned(lambda b: b.chest), turned(lambda b: b.head)
        self.put('ctl_body', location=place(lambda b: b.pelvis.new-HIPS), rotation=np.zeros((n, 3)))
        self.put('ctl_hips', location=np.zeros((n, 3)), rotation=euler(hips))
        self.put('ctl_chest', rotation=euler(chest))
        for i, k in enumerate(BACK[1:], 2):
            if k != 'chest':
                a, c = (chest, head) if k[:4] == 'neck' else (hips, chest)
                self.put(f'ctl_{k}', rotation=euler(between(a, c, SHARE[k]).transpose(0, 2, 1)@turned(lambda b: b.back[i])))
        self.put('ctl_head', rotation=euler(head, 'YXZ'), location=place(lambda b: b.head.new-b.back[-1](P.SKULL)), follow=np.zeros(n), neck=np.ones(n))
        a, e = np.radians(np.array([f.gazes()[0] for f in looks], float)).T
        d = np.c_[np.cos(e)*np.cos(a), np.cos(e)*np.sin(a), np.sin(e)]
        self.put('ctl_look', location=FAR*(d/d[:, :1]-[1, 0, 0])@TURN.T, follow=np.ones(n))
        for j, (k, s) in enumerate(SIDES):
            self.put(f'ctl_look.{s}', location=np.zeros((n, 3)))
            out, up, tip = np.array([f.ears[j] for f in looks], float).T
            self.put(f'ctl_ear.{s}', rotation=np.radians(np.c_[tip, -k*TILT*up, k*out]))
            self.leg([b.legs['hind'+s] for b in B], 'hind', k, s, n)
            self.arm(B, k, s, n, chest)
        self.tail(B, hips, n)
        for k in FACE:
            v = [dict(blink_L=f.shut[0], blink_R=f.shut[1]).get(k, getattr(f, k, None)) for f in looks]
            self.put('ctl_face', **{k: np.array(v, float)})

    def put(self, bone, **channels):
        for k, v in channels.items():
            self.out[bone, k] = np.asarray(v, float)

    def aim(self, legs, kind, k, s, first):
        """Where knee or elbow face. If they do what the standing pose does the control stays where it is."""
        rest = side(BEND[kind], k)
        a, m, c = (np.array([g.joints[first+i] for g in legs]) for i in range(3))
        L = P.length(P.HIND)[:2] if kind == 'hind' else P.length(P.FORE)[1:3]
        plain = max(np.linalg.norm(P.reach(x, z, *L, rest)[0]-y) for x, y, z in zip(a, m, c)) < .02
        u = c-a; u /= np.linalg.norm(u, axis=1)[:, None]
        way = m-a; way = way-(way*u).sum(1)[:, None]*u
        way = np.tile(unit(rest), (len(a), 1)) if plain else way/np.linalg.norm(way, axis=1)[:, None]
        self.put(f"ctl_{'knee' if kind == 'hind' else 'elbow'}.{s}", location=POLE*(way-unit(rest))@TURN.T)

    def sole(self, legs, kind, k, s, closed):
        """The control of a foot: with a flat front the heel lifts from it, a closed hand bends its front."""
        ctl, p = f"ctl_{'foot' if kind == 'hind' else 'hand'}.{s}", side(GROUND[kind], k)
        foot, front = (np.array([TURN@R@TURN.T for R in q]) for q in ([g.frames[3].R for g in legs], [g.toes.R for g in legs]))
        rel = foot.transpose(0, 2, 1)@front
        a = np.degrees(np.unwrap(np.arctan2(rel[:, 2, 1], rel[:, 2, 2])))
        self.put(ctl, location=np.array([TURN@((g.frames[3] if closed else g.toes)(p)-p) for g in legs]), rotation=euler(foot if closed else front), heel=np.zeros(len(a)) if closed else -a, toes=a if closed else np.zeros(len(a)),
                 roll=np.full(len(a), float(getattr(legs[0], 'rolls', True))))

    def leg(self, legs, kind, k, s, n):
        self.sole(legs, kind, k, s, False)
        self.aim(legs, kind, k, s, 0)

    def arm(self, B, k, s, n, chest):
        legs = [b.legs['fore'+s] for b in B]
        holds = [getattr(b, 'holds', None) is b.legs['fore'+s] for b in B]
        self.sole(legs, 'fore', k, s, any(holds))
        self.aim(legs, 'fore', k, s, 1)
        c = f'ctl_hand.{s}'
        self.put(c, space=np.zeros(n), free=np.zeros(n), twist=np.array([g.share for g in legs]), fist=np.zeros(n), thumb=np.zeros(n), blade=np.ones(n), **{'raise': np.zeros(n)})
        self.put(f'ctl_raised.{s}', location=np.zeros((n, 3)), rotation=np.zeros((n, 3)))
        self.put(f'ctl_raised_elbow.{s}', location=np.zeros((n, 3)))
        for q in ('upperarm', 'forearm', 'hand'):
            self.put(f'ctl_free_{q}.{s}', rotation=np.zeros((n, 3)))
        for i in range(5):
            self.put(f'ctl_digit{i+1}.{s}', rotation=np.zeros((n, 3)))
        # The shoulder blade: what is left over when it follows the hand.
        E = [Rotation.from_euler('xyz', r).as_matrix() for r in self.out[c, 'rotation']]
        p, wri, pin = side(GROUND['fore'], k), side(P.FORE[3], k), side(PIN, k)
        loc, turn = [], []
        for i, (b, g) in enumerate(zip(B, legs)):
            w = TURN.T@(E[i]@(TURN@(wri-p))+self.out[c, 'location'][i])+p
            dx = ((w-b.chest(wri))@b.chest.R)[0]
            a = float(BLADE(dx)); U = P.turn(a)
            loc.append(TURN@(U.T@((g.frames[0].new-b.chest(pin))@b.chest.R-[GLIDE*a, 0, 0])))
            turn.append(TURN@U.T@b.chest.R.T@g.frames[0].R@TURN.T)
        self.put(f'ctl_blade.{s}', location=loc, rotation=euler(turn))

    def tail(self, B, hips, n):
        U = TAILAXES
        lines = [rig.tail_frames(b)[1] for b in B]
        D = np.array([[TURN@v@u.T@TURN.T for v, u in zip(rig.tail_frames(b)[2], U)] for b in B])            # turns of the bones of the tail against the standing pose
        at = [Slerp(WAYS, Rotation.from_matrix(d))(np.clip(RINGS, WAYS[0], WAYS[-1])).as_matrix() for d in D]
        R = np.array(at)
        ground = any(getattr(b, 'seat', None) is not None for b in B)
        base = np.tile(np.eye(3), (n, 1, 1)) if ground else hips
        self.put('ctl_tail1', follow=np.full(n, 0. if ground else 1.))
        for j in range(len(RINGS)):
            self.put(f'ctl_tail{j+1}', rotation=euler(base.transpose(0, 2, 1)@R[:, j])); base = R[:, j]
        rest = interpolated(R, WAYS)
        for i in range(len(WAYS)):
            off = rest[:, i].transpose(0, 2, 1)@D[:, i]
            self.put(f'ctl_tailbone{i+1:02}', rotation=euler(off))
            if i:                                       # what the bones miss of the line of the tail
                piece, p = between(D[:, i-1], D[:, i], .5), np.array([q[i]-q[i-1] for q in lines])@TURN.T
                self.put(f'ctl_tailbone{i+1:02}', location=np.einsum('nji,nj->ni', piece, p)-TURN@(TAIL[i]-TAIL[i-1]))


def put_on(rigged, values, i=0):
    """Sets all controls to frame `i` of the values; those that these do not speak of go to rest."""
    B = rigged.pose.bones
    for b in B:
        if b.name[:4] == 'ctl_':
            b.location, b.rotation_euler = (0, 0, 0), (0, 0, 0)
    for (b, k), v in values.out.items():
        if k in ('location', 'rotation'):
            setattr(B[b], 'location' if k == 'location' else 'rotation_euler', v[i])
        else:
            B[b][k] = type(B[b][k])(v[i])


def raised_way(n=21):
    """The way of a raised hand against the shoulder: for both sides the movement of the front of the hand and of the point the elbow faces, in the axes of the skeleton."""
    out = {}
    for k, s in SIDES:
        hand, turn, elbow = [], [], []
        for a in np.linspace(0, 1, n):
            g = motion.rearing(1., a).legs['fore'+s]
            p, S, rest = side(GROUND['fore'], k), g.joints[1], side(P.FORE[1], k)
            hand.append(TURN@((g.frames[3](p)-S)-(p-rest))); turn.append(TURN@g.frames[3].R@TURN.T)
            u = unit(g.joints[3]-S); way = g.joints[2]-S; way = unit(way-(way@u)*u)
            elbow.append(TURN@(POLE*(way-unit(side(BEND['fore'], k)))))
        out[s] = np.array(hand), euler(turn), np.array(elbow)
    return out


def sparse(values, near):
    """Which frames to keep of `values` (frames, channels) so that a smooth curve through them stays within `near` of all: frames and slopes there."""
    v = np.asarray(values, float); n = len(v)
    slope = np.gradient(v, axis=0) if n > 1 else np.zeros_like(v)
    if n < 2 or np.abs(v-v[0]).max() <= near*.5:
        return np.array([0]), 0*slope[:1]
    keep, open_ = {0, n-1}, [(0, n-1)]
    while open_:
        a, b = open_.pop()
        if b-a < 2:
            continue
        h, t = b-a, (np.arange(a, b+1)-a)[:, None]/(b-a)
        c = (2*t**3-3*t**2+1)*v[a]+(t**3-2*t**2+t)*h*slope[a]+(3*t**2-2*t**3)*v[b]+(t**3-t**2)*h*slope[b]
        e = np.abs(c-v[a:b+1]).max(1)
        if e.max() > near:
            m = a+int(np.clip(e.argmax(), max(1, h//5), h-max(1, h//5)))
            keep.add(m); open_ += [(a, m), (m, b)]
    k = np.array(sorted(keep))
    return k, slope[k]


# ---------------------------------------------------------------- into Blender
SPACE = dict(LOC='LOCAL_SPACE', TWIST='LOCAL_SPACE')
TURNED = np.block([[TURN.T, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])       # the skeleton as an object in the scene of the drawings


def build(bpy, collection, bones, name='skeleton'):
    """The skeleton with its controls. `bones` are those that move the skin: name, parent, place and end in the axes of the drawings; each hangs on the helper that carries it. Returns the object."""
    from mathutils import Matrix
    s, carry = layout()
    arm = bpy.data.armatures.new(name)
    rigged = bpy.data.objects.new(name, arm); collection.objects.link(rigged)
    rigged.matrix_world = Matrix(TURNED.tolist())
    rigged.show_in_front = True
    bpy.context.view_layer.objects.active = rigged
    bpy.ops.object.mode_set(mode='EDIT')
    for k, (at, axes, long, parent) in s.bones.items():
        e = arm.edit_bones.new(k); e.head, e.tail = (0, 0, 0), (0, long, 0)
        e.matrix = Matrix(s.matrix(k).tolist()); e.length = long; e.use_deform = False
    for k, (_, _, _, parent) in s.bones.items():
        if parent:
            arm.edit_bones[k].parent = arm.edit_bones[parent]
    for k, _, a, b in bones:
        e = arm.edit_bones.new(k); e.head, e.tail = TURN@a, TURN@b
        if k in carry:
            e.parent = arm.edit_bones[carry[k]]
    bpy.ops.object.mode_set(mode='POSE')
    for p in rigged.pose.bones:
        p.rotation_mode = s.orders.get(p.name, ORDER['head'] if p.name == 'ctl_head' else 'XYZ')
    for b, k, value, low, high, about in s.props:
        p = rigged.pose.bones[b]
        p[k] = value
        p.id_properties_ui(k).update(min=low, max=high, soft_min=low, soft_max=high, description=about, default=value)
        p.property_overridable_library_set(f'["{k}"]', True)
    way = raised_action(bpy, rigged)
    for b, kind, target, driven, more in s.cons:
        constrain(bpy, rigged, b, kind, target, driven, dict(more), way)
    for b, path, i, expression, variables in s.drivers:
        p = rigged.pose.bones[b]
        drive(p.driver_add(path, i).driver, rigged, expression, variables)
    bpy.ops.object.mode_set(mode='OBJECT')
    return rigged


def drive(d, rigged, expression, variables):
    d.type, d.expression = 'SCRIPTED', expression
    for k, (bone, what) in variables.items():
        v = d.variables.new(); v.name = k
        if what[:4] == 'LOC_' or what[:6] == 'TWIST_':
            v.type = 'TRANSFORMS'
            t = v.targets[0]
            t.id, t.bone_target, t.transform_space = rigged, bone, 'LOCAL_SPACE'
            t.transform_type = what if what[:3] == 'LOC' else 'ROT_'+what[-1]
            if what[:3] != 'LOC':
                t.rotation_mode = 'SWING_TWIST_'+what[-1]
            continue
        if what[:5] == 'FROM ':
            v.type = 'ROTATION_DIFF'
            for t, b in zip(v.targets, (bone, what[5:])):
                t.id, t.bone_target = rigged, b
            continue
        v.type = 'SINGLE_PROP'
        v.targets[0].id = rigged
        if what[:3] == 'raw':
            v.targets[0].data_path = f'pose.bones["{bone}"].'+('rotation_euler' if what[3] == 'R' else 'location')+f'[{"XYZ".index(what[-1])}]'
        else:
            v.targets[0].data_path = f'pose.bones["{bone}"]["{what}"]'


def constrain(bpy, rigged, bone, kind, target, driven, more, way):
    p = rigged.pose.bones[bone]
    c = p.constraints.new(kind)
    if kind == 'ARMATURE':
        for k, when in target:
            t = c.targets.new(); t.target, t.subtarget = rigged, k
            drive(t.driver_add('weight').driver, rigged, when, driven)
        return
    if kind == 'ACTION':
        c.action, c.use_eval_time, c.mix_mode = way, True, 'BEFORE_FULL'
        c.action_slot = way.slots[0]
        c.frame_start, c.frame_end = 0, 100
        drive(c.driver_add('eval_time').driver, rigged, *driven)
        return
    if target:
        c.target, c.subtarget = rigged, target
    if more.pop('local', False):
        c.target_space = c.owner_space = 'LOCAL'
    if kind == 'DAMPED_TRACK':
        c.track_axis = 'TRACK_Y'
    if kind == 'IK':
        pole = more.pop('pole')
        c.pole_target, c.pole_subtarget = rigged, pole
        # The turn of the pole that leaves both bones where they rest.
        up, low, at = (rigged.data.bones[k] for k in (p.parent.name, bone, pole))
        a, m, e = (np.array(q) for q in (up.head_local, up.tail_local, low.tail_local))
        x, y = np.array(up.matrix_local)[:3, 0], unit(m-a)
        z = np.cross(np.cross(e-a, np.array(at.head_local)-a), y)
        c.pole_angle = -float(np.arctan2(np.cross(x, z)@y, x@z))
    for k, v in more.items():
        setattr(c, k, v)
    if driven:
        drive(c.driver_add('influence').driver, rigged, *driven)


def raised_action(bpy, rigged, n=41):
    """The way of the raised hands as an action, frames 0 to 100."""
    act = bpy.data.actions.new('_way of a raised hand'); act.use_fake_user = True
    slot = act.slots.new(id_type='OBJECT', name=rigged.name)
    bag = act.layers.new('all').strips.new(type='KEYFRAME').channelbag(slot, ensure=True)
    at = np.linspace(0, 100, n)
    for side_, (hand, turn, elbow) in raised_way(n).items():
        for path, v in ((f'mch_way.{side_}', hand), (f'mch_way_elbow.{side_}', elbow)):
            for i in range(3):
                curve(bag, f'pose.bones["{path}"].location', i, at, v[:, i], np.gradient(v[:, i], at))
        for i in range(3):
            curve(bag, f'pose.bones["mch_way.{side_}"].rotation_euler', i, at, turn[:, i], np.gradient(turn[:, i], at))
    return act


def curve(bag, path, i, frames, values, slopes=None):
    """A curve through `values`, smooth with the slopes given, otherwise in steps."""
    c = bag.fcurves.new(path, index=i)
    n = len(frames); c.keyframe_points.add(n)
    co = np.c_[frames, values].astype('f')
    c.keyframe_points.foreach_set('co', co.ravel())
    c.keyframe_points.foreach_set('interpolation', [0 if slopes is None else 2]*n)           # constant, Bezier
    if slopes is not None:
        for k in ('handle_left_type', 'handle_right_type'):
            c.keyframe_points.foreach_set(k, [0]*n)      # free
        d = np.diff(frames) if n > 1 else np.ones(1)
        left, right = np.r_[d[:1], d]/3, np.r_[d, d[-1:]]/3
        c.keyframe_points.foreach_set('handle_left', np.c_[frames-left, values-slopes*left].astype('f').ravel())
        c.keyframe_points.foreach_set('handle_right', np.c_[frames+right, values+slopes*right].astype('f').ravel())
    c.update()
    return c


NEAR = dict(location=.02, rotation=np.radians(.1))        # how near the curves of a clip stay to its poses: cm, radians
LONGER = 'ctl_tail', 'ctl_hips', 'ctl_chest', 'ctl_body'  # controls at the end of a long lever: three times as near
STEPS = 'space',                                         # what jumps from one value to the next


def write(bpy, rigged, bag, values, first=1):
    """The values of a clip as curves on the controls, with as few keys as keep them near. Returns how many keys."""
    count = 0
    for (bone, k), v in values.out.items():
        v = v if v.ndim == 2 else v[:, None]
        path = f'pose.bones["{bone}"].' + ('rotation_euler' if k == 'rotation' else 'location') if k in ('location', 'rotation') else f'pose.bones["{bone}"]["{k}"]'
        near = (NEAR.get(k) or .004*max(np.ptp(v), 1e-6))/(3 if bone.startswith(LONGER) else 1)
        at, slope = sparse(v, near)
        for i in range(v.shape[1]):
            curve(bag, path, i, at+first, v[at, i], None if k in STEPS else slope[:, i])
        count += len(at)
    return count
