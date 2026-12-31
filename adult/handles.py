"""What the controls of controls.py look like in Blender: rings and boxes round the parts they move, yellow in the middle, blue on the animal's left, red on its right, as is usual there.

Also which movements of a control do anything (the others are locked), and in which list it stands: the plain controls, the digits, the free arm, the fine ones; helpers and bones of the skin are hidden.
"""
from pathlib import Path
import numpy as np
import controls as C
import digits

YELLOW, BLUE, RED = (.95, .72, .08), (.12, .45, .95), (.92, .16, .16)
MAIN, HAND, FREE, FINE, HELP, SKIN = '控制器', '手指', '转臂', '细调', '（辅助骨，不用动）', '（带动皮肤的骨头，不用动）'
ALL = 'XYZ'


def lines(kind):
    """Points and edges of a shape of size 1. A ring stands across the y axis."""
    t = np.linspace(0, 2*np.pi, 33)[:-1]
    loop = lambda p: (p, [(i, (i+1) % len(p)) for i in range(len(p))])
    o = 0*t
    if kind == 'ring':
        return loop(np.c_[np.cos(t), o, np.sin(t)])
    if kind == 'flat':                                  # lies on the ground, with a point to the front
        p = np.c_[np.cos(t), np.sin(t), o]; p[24] = [0, -1.25, 0]
        return loop(p)
    if kind == 'side':
        return loop(np.c_[o, np.cos(t), np.sin(t)])
    if kind == 'ball':
        p, e = [], []
        for q in (np.c_[np.cos(t), np.sin(t), o], np.c_[np.cos(t), o, np.sin(t)], np.c_[o, np.cos(t), np.sin(t)]):
            e += [(len(p)+a, len(p)+b) for a, b in loop(q)[1]]; p += list(q)
        return np.array(p), e
    p = np.array([(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float)                                # a box
    return p, [(i, (i+1) % 4) for i in range(4)]+[(4+i, 4+(i+1) % 4) for i in range(4)]+[(i, i+4) for i in range(4)]


def table():
    """control: (shape, size in cm, place against the bone, turn in degrees, bone it is drawn at or None, list, movements, turns)."""
    out = {
        'ctl_root': ('flat', (15, 32, 1), (0, 0, .1), (0, 0, 0), None, MAIN, ALL, ALL),
        'ctl_body': ('ring', (15.5, 1, 15), (0, -10, -2), (0, 0, 0), None, MAIN, ALL, ALL),
        'ctl_hips': ('ring', (11.5, 1, 12), (0, 1, -1), (0, 0, 0), None, MAIN, ALL, ALL),
        'ctl_chest': ('ring', (11, 1, 12), (0, 0, -3), (0, 0, 0), 'mch_chest', MAIN, '', ALL),
        'ctl_head': ('ring', (13.5, 1, 13), (0, -6, 2), (0, 0, 0), 'mch_head', MAIN, ALL, ALL),
        'ctl_look': ('ring', (5, 1, 2.4), (0, 0, 0), (0, 0, 0), None, MAIN, ALL, ''),
        'ctl_face': ('box', (3, .3, 1.2), (0, 0, 5), (0, 0, 0), None, MAIN, '', ''),
        'ctl_tail1': ('ring', (7, 1, 7), (0, 0, 0), (0, 0, 0), None, MAIN, '', ALL),
    }
    for k in C.BACK[1:]:
        if k != 'chest':
            out[f'ctl_{k}'] = ('ring', (9.5, 1, 9.5), (0, 0, 0), (0, 0, 0), None, FINE, '', ALL)
    way = np.array(C.WAYS)
    for j, w in enumerate(C.RINGS):
        i = int(np.abs(way-w).argmin())
        d = C.TURN@(C.TAIL[min(i+1, len(way)-1)]-C.TAIL[max(i-1, 0)])
        out[f'ctl_tail{j+1}'] = ('ring', (6.8, 1, 6.8), (0, 0, 0), (float(np.degrees(np.arctan2(d[2], d[1]))), 0, 0), f'mch_tail{i+1:02}', MAIN, '', ALL)
    for i in range(len(way)):
        out[f'ctl_tailbone{i+1:02}'] = ('ring', (5.6, 1, 5.6), (0, 0, 0), (0, 0, 0), f'mch_tail{i+1:02}', FINE, ALL, ALL)
    for k, s in C.SIDES:
        out.update({
            f'ctl_look.{s}': ('ring', (1.1, 1, 1.1), (0, 0, 0), (0, 0, 0), None, MAIN, ALL, ''),
            f'ctl_ear.{s}': ('ring', (3.4, 1, 3.6), (k*.6, 0, 1.8), (0, 0, 0), f'mch_ear_turn.{s}', MAIN, '', ALL),
            f'ctl_foot.{s}': ('box', (3.1, 4.6, .9), (0, 2.2, .9), (0, 0, 0), None, MAIN, ALL, ALL),
            f'ctl_hand.{s}': ('box', (3.1, 3.6, .9), (0, 1.4, .9), (0, 0, 0), None, MAIN, ALL, ALL),
            f'ctl_knee.{s}': ('ball', (.9,)*3, (0, 0, 0), (0, 0, 0), None, MAIN, ALL, ''),
            f'ctl_elbow.{s}': ('ball', (.9,)*3, (0, 0, 0), (0, 0, 0), None, MAIN, ALL, ''),
            f'ctl_blade.{s}': ('side', (1, 3.4, 3.4), (k*5.5, 0, 0), (0, 0, 0), None, MAIN, ALL, ALL),
            f'ctl_raised.{s}': ('box', (2.4, 2.6, .5), (0, 1.4, .9), (0, 0, 0), None, FINE, ALL, ALL),
            f'ctl_raised_elbow.{s}': ('ball', (.6,)*3, (0, 0, 0), (0, 0, 0), None, FINE, ALL, ''),
            f'ctl_free_upperarm.{s}': ('ring', (4, 1, 4), (0, 5, 0), (0, 0, 0), None, FREE, '', ALL),
            f'ctl_free_forearm.{s}': ('ring', (3.4, 1, 3.4), (0, 5, 0), (0, 0, 0), None, FREE, '', ALL),
            f'ctl_free_hand.{s}': ('box', (2.6, 2.6, .8), (0, -2, 0), (0, 0, 0), None, FREE, '', ALL)})
        for i in range(digits.COUNT//2):
            out[f'ctl_digit{i+1}.{s}'] = ('ring', (.55, 1, .55), (0, 2.6, 0), (0, 0, 0), None, HAND, '', 'XZ')
    return out


def dress(bpy, rigged, skin_bones):
    """Gives every control its shape, colour, locks and list, and puts the panel into the file."""
    store = bpy.data.collections.new('shapes of the controls')
    made = {}
    for k in ('ring', 'flat', 'side', 'ball', 'box'):
        p, e = lines(k)
        me = bpy.data.meshes.new(f'control {k}'); me.from_pydata([tuple(map(float, q)) for q in p], e, [])
        made[k] = bpy.data.objects.new(f'control {k}', me); store.objects.link(made[k])
    store.use_fake_user = True                          # stands in no scene
    arm = rigged.data
    for c in list(arm.collections):
        arm.collections.remove(c)
    lists = {k: arm.collections.new(k) for k in (MAIN, HAND, FREE, FINE, HELP, SKIN)}
    rows = table()
    for p in rigged.pose.bones:
        p.lock_scale = (True,)*3
        if p.name not in rows:
            lists[SKIN if p.name in skin_bones else HELP].assign(p)
            continue
        kind, size, at, turn, where, list_, moves, turns = rows[p.name]
        p.custom_shape, p.use_custom_shape_bone_size = made[kind], False
        p.custom_shape_scale_xyz, p.custom_shape_translation, p.custom_shape_rotation_euler = size, at, np.radians(turn)
        p.custom_shape_wire_width = 2.
        if where:
            p.custom_shape_transform = rigged.pose.bones[where]
        p.color.palette = 'CUSTOM'
        c = BLUE if p.name[-2:] == '.L' else RED if p.name[-2:] == '.R' else YELLOW
        p.color.custom.normal, p.color.custom.select, p.color.custom.active = c, tuple(.5+.5*x for x in c), (1, 1, 1)
        p.lock_location, p.lock_rotation = [a not in moves for a in ALL], [a not in turns for a in ALL]
        lists[list_].assign(p)
    missing = [k for k in rows if k not in rigged.pose.bones]+[p.name for p in rigged.pose.bones if p.name[:4] == 'ctl_' and p.name not in rows]
    assert not missing, missing
    for k in (HAND, FREE, FINE, HELP, SKIN):
        lists[k].is_visible = False
    t = bpy.data.texts.new('panda_panel.py'); t.write((Path(__file__).parent/'panel.py').read_text(encoding='utf-8')); t.use_module = True
