# The side panel of the red panda: press N in the 3D view and choose the tab 小熊猫.
# Blender runs this by itself if the file is trusted; otherwise press the play button of this text editor once. The controls work without it.
import bpy
from mathutils import Matrix, Vector

SIDES = (('L', '左'), ('R', '右'))
FACE = (('mouth', '张嘴'), ('tongue', '伸舌'), ('lick', '舔鼻子'), ('blink_L', '左眼闭'), ('blink_R', '右眼闭'), ('brow', '眉'), ('nose', '鼻头'), ('puff', '胡须垫'), ('fan', '胡须前摆'), ('breath', '吸气'))
HAND = (('raise', '举手'), ('fist', '握'), ('thumb', '伪拇指'), ('heel', '抬脚跟'), ('toes', '弯脚尖'), ('twist', '前臂跟转'), ('blade', '肩胛自动'), ('space', '跟着 0 地 1 胸 2 头'))
LISTS = '控制器', '手指', '转臂', '细调'


def skeleton():
    return bpy.data.objects.get('skeleton')


def controls(o):
    return [b for b in o.pose.bones if b.name[:4] == 'ctl_']


def update():
    bpy.context.view_layer.update()


def key(o, names, frame=None):
    """Keys on everything a control can do."""
    frame = bpy.context.scene.frame_current if frame is None else frame
    for n in names:
        b = o.pose.bones[n]
        for path, lock in (('location', b.lock_location), ('rotation_euler', b.lock_rotation)):
            if not all(lock):
                b.keyframe_insert(path, frame=frame)
        for k in b.keys():
            b.keyframe_insert(f'["{k}"]', frame=frame)


def arm_controls(s):
    return [f'ctl_{k}.{s}' for k in ('hand', 'elbow', 'blade', 'free_upperarm', 'free_forearm', 'free_hand')]


def to_free(o, s):
    """The free arm takes the pose the arm has."""
    B = o.pose.bones
    update()
    want = {k: B[f'mch_{k}.{s}'].matrix.copy() for k in ('upperarm', 'forearm', 'hand')}
    hand = B[f'ctl_hand.{s}']
    for k in ('upperarm', 'forearm', 'hand'):
        B[f'ctl_free_{k}.{s}'].matrix = want[k]; update()
    if hand['free'] < .5:
        hand['toes'] = hand['toes']-hand['heel']; hand['heel'] = 0.
    hand['free'] = 1.
    o.update_tag(); update()


def to_hand(o, s):
    """The hand and the point the elbow faces take the pose the arm has, whether it was turned freely or raised by its slider."""
    B = o.pose.bones
    update()
    hand, elbow, blade = (B[f'ctl_{k}.{s}'] for k in ('hand', 'elbow', 'blade'))
    hold, turned = B[f'mch_hold.{s}'].matrix.copy(), blade.matrix.copy()
    a, m, c = B[f'mch_upperarm.{s}'].head.copy(), B[f'mch_forearm.{s}'].head.copy(), B[f'mch_hand.{s}'].head.copy()
    way = (m-a)-(m-a).project(c-a)
    if hand['free'] > .5:
        hand['heel'] = 0.
    hand['free'] = 0.; hand['raise'] = 0.
    o.update_tag(); update()
    for _ in range(3):                                  # the shoulder blade follows the hand, and hands in the space of the chest follow that
        hand.matrix = hold; update()
        blade.matrix = turned; update()
    if way.length > .05:
        p = elbow.matrix.copy(); p.translation = a+way.normalized()*18
        elbow.matrix = p
    o.update_tag(); update()


class Switch(bpy.types.Operator):
    """把手臂换成另一种用法，手和肘留在原处，并打上关键帧"""
    bl_idname, bl_label, bl_options = 'panda.switch', '切换手臂用法', {'UNDO'}
    side: bpy.props.StringProperty()
    free: bpy.props.BoolProperty()

    def execute(self, context):
        o = skeleton()
        (to_free if self.free else to_hand)(o, self.side)
        if o.animation_data and o.animation_data.action:
            key(o, arm_controls(self.side))
        o.data.collections['转臂'].is_visible = any(o.pose.bones[f'ctl_hand.{s}']['free'] > .5 for s, _ in SIDES)
        return {'FINISHED'}


class Choose(bpy.types.Operator):
    """换一段动作"""
    bl_idname, bl_label, bl_options = 'panda.choose', '换动作', {'UNDO'}
    name: bpy.props.StringProperty()

    def execute(self, context):
        choose(self.name)
        return {'FINISHED'}


def choose(name):
    clip = bpy.data.actions[name]
    for b in controls(skeleton()):                      # what the clip does not speak of goes to rest
        b.location, b.rotation_euler = (0, 0, 0), (0, 0, 0)
    for o in bpy.data.objects:
        for owner, slot in ((o, 'OB'+o.name), (getattr(o.data, 'shape_keys', None), 'KE'+o.name)):
            slots = [s for s in clip.slots if owner and s.identifier == slot]
            if slots:
                owner.animation_data_create().action = clip
                owner.animation_data.action_slot = slots[0]
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, max(int(clip.frame_range[1]), 2)
    scene.frame_set(1)


class New(bpy.types.Operator):
    """新开一段动作：从现在这个姿势开始，全部控制器在第 1 帧打上关键帧"""
    bl_idname, bl_label, bl_options = 'panda.new', '从当前姿势新开一段', {'UNDO'}
    name: bpy.props.StringProperty(name='名字（英文）', default='wave')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        new(self.name)
        return {'FINISHED'}


def new(name):
    o = skeleton()
    act = bpy.data.actions.new(name); act.use_fake_user = True
    slot = act.slots.new(id_type='OBJECT', name='skeleton')
    data = o.animation_data_create()
    data.action = None
    data.action = act; data.action_slot = slot
    key(o, [b.name for b in controls(o)], 1)
    return act


class KeyAll(bpy.types.Operator):
    """在当前帧给全部控制器打关键帧"""
    bl_idname, bl_label, bl_options = 'panda.key', '全部打关键帧', {'UNDO'}

    def execute(self, context):
        o = skeleton()
        key(o, [b.name for b in controls(o)])
        return {'FINISHED'}


class Rest(bpy.types.Operator):
    """全部控制器回到站立"""
    bl_idname, bl_label, bl_options = 'panda.rest', '回到站立', {'UNDO'}

    def execute(self, context):
        o = skeleton()
        for b in controls(o):
            b.location, b.rotation_euler = (0, 0, 0), (0, 0, 0)
            for k in b.keys():
                b[k] = b.id_properties_ui(k).as_dict()['default']
        o.update_tag()
        return {'FINISHED'}


class Panel(bpy.types.Panel):
    bl_idname, bl_label, bl_space_type, bl_region_type, bl_category = 'PANDA_PT_panel', '小熊猫', 'VIEW_3D', 'UI', '小熊猫'

    def draw(self, context):
        o, box = skeleton(), self.layout
        if not o:
            return
        B = o.pose.bones
        grid = box.grid_flow(columns=3, align=True)
        for a in bpy.data.actions:
            if a.name[0] != '_' and any(s.identifier == 'OBskeleton' for s in a.slots):
                grid.operator('panda.choose', text=a.name, depress=bool(o.animation_data) and o.animation_data.action == a).name = a.name
        row = box.row(align=True); row.operator('panda.new'); row.operator('panda.key'); row.operator('panda.rest')
        box.label(text='显示')
        row = box.row(align=True)
        for k in LISTS:
            row.prop(o.data.collections[k], 'is_visible', text=k, toggle=True)
        box.label(text='脸')
        col = box.column(align=True)
        for k, text in FACE:
            col.prop(B['ctl_face'], f'["{k}"]', text=text, slider=True)
        row = box.row(align=True)
        row.prop(B['ctl_look'], '["follow"]', text='视线目标跟着头', slider=True); row.prop(B['ctl_head'], '["follow"]', text='头跟着胸', slider=True)
        for s, text in SIDES:
            hand = B[f'ctl_hand.{s}']
            box.label(text=f'{text}手')
            row = box.row(align=True)
            free = hand['free'] > .5
            for want, name in ((False, '拖手'), (True, '转臂')):
                p = row.operator('panda.switch', text=name, depress=free == want); p.side, p.free = s, want
            col = box.column(align=True)
            for k, name in HAND:
                col.prop(hand, f'["{k}"]', text=name, slider=True)
            col = box.column(align=True)
            for k, name in (('heel', f'{text}后脚 抬脚跟'), ('toes', f'{text}后脚 弯脚尖')):
                col.prop(B[f'ctl_foot.{s}'], f'["{k}"]', text=name, slider=True)


CLASSES = Switch, Choose, New, KeyAll, Rest, Panel


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)


def unregister():
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


if __name__ == '__main__':
    register()
