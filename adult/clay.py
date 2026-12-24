"""Quick clay pictures of a mesh. render(v, q, out, views, tint=None) puts the views side by side."""
import os
import numpy as np
from PIL import Image

LOOK = dict(side=(0, 0), front=(90, 0), back=(-90, 0), top=(0, 89.9), bottom=(0, -89.9), three=(50, 14), rear=(-45, 20), low=(55, -22), high=(62, 35))      # turn from the left side towards the face, height


def camera(name):
    az, el = np.radians(LOOK[name] if isinstance(name, str) else name)
    to = np.array([np.sin(az)*np.cos(el), np.cos(az)*np.cos(el), np.sin(el)])
    right = np.array([-np.cos(az), np.sin(az), 0])
    return right, np.cross(to, right), to


def scene():
    os.environ['CYCLES_METAL_DISABLE_BINARY_ARCHIVES'] = '1'
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'METAL'; p.get_devices()
    for d in p.devices:
        d.use = d.type == 'METAL'
    s.cycles.device = 'GPU'
    s.view_settings.view_transform = 'Standard'
    return bpy, s


def add(bpy, s, name, v, q, colour=(.62, .52, .45), rough=.6, tint=None, smooth=True):
    m = bpy.data.meshes.new(name)
    q = np.asarray(q)
    m.vertices.add(len(v)); m.vertices.foreach_set('co', np.asarray(v, 'f').ravel())
    k = q.shape[1]
    m.loops.add(q.size); m.loops.foreach_set('vertex_index', q.astype('i4').ravel())
    m.polygons.add(len(q)); m.polygons.foreach_set('loop_start', np.arange(len(q), dtype='i4')*k)
    m.polygons.foreach_set('use_smooth', np.full(len(q), smooth))
    m.update()
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    b = mat.node_tree.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough
    if tint is not None:
        m.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.column_stack([tint, np.ones(len(tint))]).astype('f').ravel())
        a = mat.node_tree.nodes.new('ShaderNodeAttribute'); a.attribute_name = 'tint'
        mat.node_tree.links.new(a.outputs['Color'], b.inputs['Base Color'])
    m.materials.append(mat)
    o = bpy.data.objects.new(name, m); s.collection.objects.link(o)
    return o


def lights(bpy, s):
    w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True
    w.node_tree.nodes['Background'].inputs[0].default_value = (.85, .9, 1, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .45
    out = []
    for energy, spread in ((2.6, 14), (.5, 60)):
        l = bpy.data.lights.new('sun', 'SUN'); l.energy, l.angle = energy, np.radians(spread)
        o = bpy.data.objects.new('sun', l); s.collection.objects.link(o); out.append(o)
    c = bpy.data.cameras.new('c'); c.type, c.clip_end = 'ORTHO', 2000
    co = bpy.data.objects.new('c', c); s.collection.objects.link(co); s.camera = co
    return out, co


def render(parts, out, views, centre=None, wide=None, px=14, samples=24, cols=2, high=None):
    """`parts` is a list of (vertices, faces, options). With `centre` and `wide` (cm) every view is a close-up of that place."""
    bpy, s = scene()
    from mathutils import Matrix, Vector
    for i, (v, q, *k) in enumerate(parts):
        add(bpy, s, f'part{i}', v, q, **(k[0] if k else {}))
    suns, co = lights(bpy, s)
    s.cycles.samples, s.cycles.use_denoising = samples, True
    every = np.vstack([p[0] for p in parts])
    ims = []
    for n, name in enumerate(views):
        right, up, to = camera(name)
        if centre is None:
            a, b = every@right, every@up
            c = (a.min()+a.max())/2*right+(b.min()+b.max())/2*up
            w, h = np.ptp(a)+3, np.ptp(b)+3
        else:
            c, w, h = np.asarray(centre, float), wide, high or wide
            c = c@right*right+c@up*up
        co.rotation_euler = Matrix(np.column_stack([right, up, to]).tolist()).to_euler()
        co.location = Vector((c+(every@to).max()*to+200*to).tolist())
        co.data.ortho_scale = max(w, h)
        s.render.resolution_x, s.render.resolution_y = int(w*px), int(h*px)
        for l, (side, lift) in zip(suns, ((-.8, 1.1), (1., .1))):
            l.rotation_euler = (-Vector((to+side*right+lift*up).tolist())).to_track_quat('-Z', 'Y').to_euler()
        s.render.filepath = f'{out}.{n}.png'
        bpy.ops.render.render(write_still=True)
        ims.append(Image.open(f'{out}.{n}.png').convert('RGB'))
        ims[-1].load(); os.remove(f'{out}.{n}.png')
    rows = [ims[i:i+cols] for i in range(0, len(ims), cols)]
    page = Image.new('RGB', (max(sum(i.width for i in r) for r in rows), sum(max(i.height for i in r) for r in rows)), 'white')
    y = 0
    for r in rows:
        x = 0
        for i in r:
            page.paste(i, (x, y)); x += i.width
        y += max(i.height for i in r)
    page.save(out)
