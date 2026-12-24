"""Studio: camera, sky, materials and the picture. Hair, skin and eyes are shaded for Cycles on the graphics chip."""
import os
import numpy as np
import fur
from coat import SHADES_SKIN
from shape import unit as norm

# Shine of the hair, and strength of the light.
SHINE = {'Roughness': .5, 'Radial Roughness': .6, 'IOR': 1.42, 'Offset': np.radians(2.5), 'Random Roughness': .25}
LIGHT = 1.38


def frame(forward, up):
    """Rows are the local axes: forward, left, up."""
    x = norm(np.asarray(forward, float))
    y = norm(np.cross(up, x))
    return np.array([x, y, np.cross(x, y)])


def eyeball(centre, look, size, rings=96, around=128):
    """Eyeball with a raised cornea: a pupil that melts into the dark brown iris, which fills the gap of the lids. The upper lid shades it, and the light gathers low in it."""
    a = np.linspace(0, np.pi, rings)[:, None]
    t = np.linspace(0, 2*np.pi, around, endpoint=False)[None]
    out = size*(.988+.0875*np.clip(1-(a/.72)**2, 0, 1)**1.5)
    p = np.stack([out*np.cos(a)*np.ones_like(t), out*np.sin(a)*np.cos(t), out*np.sin(a)*np.sin(t)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rings-1), np.arange(around), indexing='ij')
    k = lambda i, j: i*around+j % around
    quads = np.stack([k(i, j), k(i+1, j), k(i+1, j+1), k(i, j+1)], -1).reshape(-1, 4)
    a, t = (np.broadcast_to(x, (rings, around)).reshape(-1, 1) for x in (a, t))
    mix = lambda lo, hi: np.clip((a-lo)/(hi-lo), 0, 1)
    rays = 1+.14*np.sin(23*t+2*np.sin(5*t))*np.sin(41*t+1)+.07*np.sin(97*t)
    high = np.clip(a/.75, 0, 1)*np.sin(t)                              # -1 at the lower edge of the iris, 1 at its upper edge
    iris = np.array([.036, .0165, .0098])*rays*np.clip(1.-.62*high, .25, 1.7)
    return centre+p@frame(look, [0, 0, 1]), quads, .0012+(iris-.0012)*(.16+.84*mix(.24, .50))*(1-.72*mix(.72, .92))


def glints(right, up, to, axis):
    """Directions a light must come from to mirror in an eye that looks along `axis`: a small bright one, and a wide dim patch of sky above it.

    The mirror place is kept on the part of the cornea that the lids leave free, so that the eye is alive from every side."""
    side = norm(np.cross([0, 0, 1.], axis))
    top = np.cross(axis, side)
    out = []
    for n, wide, low, high in ((-.10*right+.42*up+.90*to, .42, -.1, .38), (.04*right+.42*up+.90*to, .34, 0., .40)):
        n = norm(n)
        a, b = np.arctan2(n@side, max(n@axis, .05)), np.arctan2(n@top, max(n@axis, .05))
        a, b = wide*np.tanh(a/wide), np.clip(b, low, high)
        n = norm(axis+np.tan(a)*side+np.tan(b)*top)
        out.append(norm(2*(n@to)*n-to))
    return out


class Studio:
    """A scene that is built once; `move` puts the animal into another pose, `shoot` takes a picture.

    `solids` are meshes with their own colours: name -> (vertices, quads, colour per vertex, roughness); `balls` are centre, line of sight and radius of the eyeballs.
    """
    def __init__(self, skin_, coat, hairs, solids, balls, samples, ground=None, clear=False, light=None, open_=None, cheek=None):
        """`open_` marks the faces of the skin that stay when the mouth opens, `cheek` the vertices that are then pink."""
        build(self, skin_, coat, hairs, solids, balls, samples, ground, clear, light, open_, cheek)

    def lids(self, shut):
        """The moist line of the lower lid disappears between the shut lids."""
        shut = tuple(round(float(k), 2) for k in shut)
        if shut != self.shut:
            self.shut = shut
            k = np.where(self.left, 1-np.clip(1.3*shut[0], 0, 1), 1-np.clip(1.3*shut[1], 0, 1))*self.wet
            for m, tone in self.tones:
                c = tone+(np.array([.15, .14, .165])-tone)*k[:, None]
                m.color_attributes['tint'].data.foreach_set('color', np.column_stack([c, np.ones(len(c))]).ravel())

    def blush(self, share):
        """The inner side of the cheeks turns from the colour of the shut skin to pink as the lips part beside it."""
        m, _ = self.tones[1]
        self.tones[1] = m, self.tones[0][1]*(1-(self.cheek*share)[:, None])+np.array([.27, .075, .072])*(self.cheek*share)[:, None]
        self.shut = None

    def gape(self, yes):
        self.skins[0].hide_render, self.skins[1].hide_render = yes, not yes

    def move(self, vertices, hairs, solids, balls):
        def put(m, v):
            m.vertices.foreach_set('co', np.asarray(v, 'f').ravel()); m.update()
        for o in self.skins:
            if not o.hide_render:
                put(o.data, vertices)
        for name, points in hairs.items():
            c = self.hair[name]
            c.position_data.foreach_set('vector', np.asarray(points, 'f').ravel())
            c.update_tag()
        for name, v in solids.items():
            o = self.solid[name]
            o.hide_render = v is None
            if v is not None:
                put(o.data, v)
        for o, (c, d, size) in zip(self.balls, balls):
            put(o.data, eyeball(c, d, size)[0])
        self.axes = [d for _, d, _ in balls]

    def shoot(self, camera, out, px):
        self.place(camera, px)
        self.scene.render.filepath = str(out)
        self.bpy.ops.render.render(write_still=True)

    def place(self, camera, px):
        """`camera`: right, up, towards the camera, centre, width, height in centimetres, and the place of the camera if it is near."""
        from mathutils import Matrix, Vector
        right, up, to, centre, wide, high, *near = camera
        self.shine[0].inputs[1].default_value = norm(up+.35*to).tolist()
        for spots, d in zip(self.glint, self.axes):
            for spot, s in zip(spots, glints(right, up, to, d)):
                spot.inputs[1].default_value = s.tolist()
        # The sun stands behind the camera, but never below the horizon.
        d = -.3*right+.6*up+.9*to
        d = d+max(0, .6-d[2])*np.array([0, 0, 1])
        self.lamp.rotation_euler = (-Vector(d)).to_track_quat('-Z', 'Y').to_euler()
        co, cam = self.camera, self.camera.data
        if self.sweep:
            self.sweep.rotation_euler = 0, 0, np.arctan2(-to[1], -to[0])
            self.sweep.location = centre[0], centre[1], 0
        cam.type, cam.ortho_scale, cam.shift_x, cam.shift_y = 'ORTHO', max(wide, high), 0, 0
        co.rotation_euler = Matrix(np.column_stack([right, up, to]).tolist()).to_euler()
        co.location = Vector(centre+200*to)
        if near:
            far = (near[0]-centre)@to
            cam.type, cam.lens = 'PERSP', cam.sensor_width*far/max(wide, high)
            cam.shift_x, cam.shift_y = (centre-near[0])@right/max(wide, high), (centre-near[0])@up/max(wide, high)
            co.location = Vector(near[0])
        r = self.scene.render
        r.resolution_x, r.resolution_y = 2*round(wide*px/2), 2*round(high*px/2)


def build(self, skin_, coat, hairs, solids, balls, samples, ground, clear, light, open_=None, cheek=None):
    # The shader archive of Cycles 4.5 now and then gets an empty path and ends the process.
    os.environ['CYCLES_METAL_DISABLE_BINARY_ARCHIVES'] = '1'
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    self.bpy, self.scene, self.shine, self.sweep, self.glint = bpy, s, [], None, []
    up = np.array([0, 0, 1.])

    def material(name, attribute, roughness, value=None):
        mat = bpy.data.materials.new(name); mat.use_nodes = True
        b = mat.node_tree.nodes['Principled BSDF']
        b.inputs['Roughness'].default_value = roughness
        if value is not None:
            b.inputs['Base Color'].default_value = (*value, 1)
            return mat, b
        a = mat.node_tree.nodes.new('ShaderNodeAttribute'); a.attribute_name = attribute
        mat.node_tree.links.new(a.outputs['Color'], b.inputs['Base Color'])
        return mat, b

    def mirror(mat, b, towards, steps, texture, scale, much):
        """Let a surface shine by the angle between its mirror direction and `towards`, broken up by a texture."""
        n, l = mat.node_tree.nodes, mat.node_tree.links
        seen, spot, grain = n.new('ShaderNodeTexCoord'), n.new('ShaderNodeVectorMath'), n.new(texture)
        spot.operation = 'DOT_PRODUCT'; spot.inputs[1].default_value = towards.tolist()
        grain.inputs['Scale'].default_value = scale
        self.shine.append(spot)
        add, half, ramp = n.new('ShaderNodeMath'), n.new('ShaderNodeMath'), n.new('ShaderNodeValToRGB')
        add.operation, half.operation = 'MULTIPLY_ADD', 'MULTIPLY_ADD'
        add.inputs[1].default_value = much
        half.inputs[1].default_value, half.inputs[2].default_value = 1/1.2, -much/2/1.2
        eye_ = texture == 'ShaderNodeTexNoise'
        l.new(seen.outputs['Reflection'], spot.inputs[0]); l.new(seen.outputs['Reflection' if eye_ else 'Object'], grain.inputs['Vector'])
        l.new(grain.outputs['Fac' if eye_ else 'Distance'], add.inputs[0]); l.new(spot.outputs['Value'], add.inputs[2])
        l.new(add.outputs[0], half.inputs[0]); l.new(half.outputs[0], ramp.inputs[0])
        for i, (at, c) in enumerate(steps):
            k = ramp.color_ramp.elements[i] if i < 2 else ramp.color_ramp.elements.new(at/1.2)
            k.position, k.color = at/1.2, (*c, 1)
        l.new(ramp.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1.
        return ramp

    def solid(name, vertices, quads, colour, mat):
        m = bpy.data.meshes.new(name)
        quads = np.asarray(quads)
        k = quads.shape[1]
        m.vertices.add(len(vertices)); m.vertices.foreach_set('co', np.asarray(vertices, 'f').ravel())
        m.loops.add(quads.size); m.loops.foreach_set('vertex_index', quads.astype('i4').ravel())
        m.polygons.add(len(quads)); m.polygons.foreach_set('loop_start', np.arange(len(quads), dtype='i4')*k)
        m.update()
        m.polygons.foreach_set('use_smooth', np.ones(len(quads), bool))
        if colour is not None:
            m.color_attributes.new('tint', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', np.column_stack([colour, np.ones(len(colour))]).ravel())
        m.materials.append(mat)
        o = bpy.data.objects.new(name, m)
        s.collection.objects.link(o)
        return o
    # Skin under the hair, bare nose and lids.
    base = coat.colour@fur.linear(np.array(SHADES_SKIN))
    base = base+(np.array([.006, .005, .005])-base)*coat.dark[:, None]
    self.shut, self.tones, self.wet, self.left = None, [], coat.wet, skin_.v[:, 1] > 0
    mat, b = material('skin', 'tint', .5)
    b.inputs['Specular IOR Level'].default_value = .06
    # Leather of the nose: grained, with a sheen of sky on the upper side and dark below.
    ramp = mirror(mat, b, up, [(-.2, (0, 0, 0)), (.35, (.003, .003, .004)), (.80, (.035, .037, .052)), (1.0, (.085, .09, .12)), (1.12, (.16, .165, .20))],
                  'ShaderNodeTexVoronoi', 24., .45)
    only, mix = mat.node_tree.nodes.new('ShaderNodeAttribute'), mat.node_tree.nodes.new('ShaderNodeMix')
    only.attribute_name, mix.data_type = 'nose', 'RGBA'
    mix.inputs[6].default_value = (0, 0, 0, 1)
    mat.node_tree.links.new(only.outputs['Fac'], mix.inputs[0]); mat.node_tree.links.new(ramp.outputs[0], mix.inputs[7])
    mat.node_tree.links.new(mix.outputs[2], b.inputs['Emission Color'])
    wet = mat.node_tree.nodes.new('ShaderNodeAttribute'); wet.attribute_name = 'rough'
    mat.node_tree.links.new(wet.outputs['Fac'], b.inputs['Roughness'])
    grain = mat.node_tree.nodes.new('ShaderNodeTexVoronoi'); grain.inputs['Scale'].default_value = 16
    bump = mat.node_tree.nodes.new('ShaderNodeBump'); bump.inputs['Strength'].default_value = .5; bump.inputs['Distance'].default_value = .03
    mat.node_tree.links.new(grain.outputs['Distance'], bump.inputs['Height']); mat.node_tree.links.new(bump.outputs[0], b.inputs['Normal'])
    self.skins, self.cheek = [], cheek
    for q in (skin_.q, None if open_ is None else skin_.q[open_]):
        if q is None:
            continue
        tone = base if cheek is None or not self.skins else base*(1-cheek[:, None])+np.array([.27, .075, .072])*cheek[:, None]
        self.skins.append(solid('skin', skin_.v, q, tone, mat))
        m = self.skins[-1].data
        self.tones.append((m, tone))
        m.attributes.new('nose', 'FLOAT', 'POINT').data.foreach_set('value', coat.nose.astype('f'))
        m.attributes.new('rough', 'FLOAT', 'POINT').data.foreach_set('value', (.6-.18*coat.dark-.22*coat.wet).astype('f'))
    for o in self.skins[1:]:
        o.hide_render = True
    self.lids((0, 0))

    def wet_eye():
        """The eye mirrors a wide patch of sky between branches with one bright spot, as in the photographs, not the bare studio of this scene."""
        mat, b = material('eye', 'tint', .05)
        b.inputs['Specular IOR Level'].default_value = 0
        n, l = mat.node_tree.nodes, mat.node_tree.links
        seen, grain = n.new('ShaderNodeTexCoord'), n.new('ShaderNodeTexNoise')
        grain.inputs['Scale'].default_value = 5.
        l.new(seen.outputs['Reflection'], grain.inputs['Vector'])
        spots, sums = [], []
        for much, steps in ((.03, ((.955, (0, 0, 0)), (.975, (.55, .57, .62)), (.986, (1.1, 1.1, 1.1)))),
                            (.34, ((.45, (0, 0, 0)), (.74, (.018, .020, .026)), (.90, (.085, .093, .118)), (1.06, (.23, .245, .29))))):
            spot, add, ramp = n.new('ShaderNodeVectorMath'), n.new('ShaderNodeMath'), n.new('ShaderNodeValToRGB')
            spot.operation, add.operation = 'DOT_PRODUCT', 'MULTIPLY_ADD'
            add.inputs[1].default_value = much
            l.new(seen.outputs['Reflection'], spot.inputs[0])
            l.new(grain.outputs['Fac'], add.inputs[0])
            half = n.new('ShaderNodeMath'); half.operation = 'MULTIPLY_ADD'
            half.inputs[1].default_value, half.inputs[2].default_value = 1/1.2, -much/2/1.2
            l.new(spot.outputs['Value'], add.inputs[2]); l.new(add.outputs[0], half.inputs[0]); l.new(half.outputs[0], ramp.inputs[0])
            for i, (at, c) in enumerate(steps):
                k = ramp.color_ramp.elements[i] if i < 2 else ramp.color_ramp.elements.new(at/1.2)
                k.position, k.color = at/1.2, (*c, 1)
            spots.append(spot); sums.append(ramp)
        both = n.new('ShaderNodeVectorMath'); both.operation = 'ADD'
        l.new(sums[0].outputs[0], both.inputs[0]); l.new(sums[1].outputs[0], both.inputs[1])
        l.new(both.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1.
        self.glint.append(spots)
        return mat
    self.solid, self.hair = {}, {}
    for name, (p, q, tint, rough) in solids.items():
        stuff, b = material(name, 'tint', rough)
        if name == 'gums':                              # the dark lips hardly mirror the sky
            b.inputs['Specular IOR Level'].default_value = .12
        self.solid[name] = solid(name, p, q, tint, stuff)
    self.balls = []
    for c, d, size in balls:
        p, q, tint = eyeball(c, d, size)
        self.balls.append(solid('eye', p, q, tint, wet_eye()))
    self.axes = [d for _, d, _ in balls]
    if ground is not None:
        # Floor and wall are one sweep that only the camera sees; it stands behind the animal, and a plain floor below it throws the light back.
        a = np.linspace(0, np.pi/2, 24)
        line = np.vstack([[(-900, 0)], np.c_[160+140*np.sin(a), 140-140*np.cos(a)], [(300, 1500)]])
        v = np.concatenate([np.c_[line[:, 0], np.full(len(line), y), line[:, 1]+ground] for y in (-3000., 3000.)])
        n = len(line)
        self.sweep = solid('sweep', v, np.array([[i, i+1, i+1+n, i+n] for i in range(n-1)]), None, material('sweep', None, .9, (.28, .275, .26))[0])
        for k in ('diffuse', 'glossy', 'transmission', 'shadow', 'volume_scatter'):
            setattr(self.sweep, f'visible_{k}', False)
        ground -= .02
        floor = solid('ground', np.array([0, 0, ground])+np.array([(-900, -900, 0), (900, -900, 0), (900, 900, 0), (-900, 900, 0)]), np.array([[0, 1, 2, 3]]), None,
              material('ground', None, .9, (.28, .275, .26))[0])
        floor.visible_camera = False
    mat = bpy.data.materials.new('hair'); mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    h, a, o = (nodes.new(k) for k in ('ShaderNodeBsdfHairPrincipled', 'ShaderNodeAttribute', 'ShaderNodeOutputMaterial'))
    a.attribute_name = 'tint'
    h.parametrization = 'COLOR'
    for k, value in SHINE.items():
        h.inputs[k].default_value = value
    links.new(a.outputs['Color'], h.inputs['Color']); links.new(h.outputs[0], o.inputs[0])
    # The darker a hair, the less it mirrors the sky, or its shine would wash the red out: back and crown in up1, cq7, cq8.
    dull = nodes.new('ShaderNodeMapRange')
    for k, value in zip(range(1, 5), (.002, .30, 1.18, SHINE['IOR'])):
        dull.inputs[k].default_value = value
    links.new(a.outputs['Fac'], dull.inputs[0]); links.new(dull.outputs[0], h.inputs['IOR'])
    stiff = material('whisker', None, .35, (.86, .84, .80))[0]
    for name, (points, radius, tint, *_) in hairs.items():
        if not len(points):
            continue
        c = bpy.data.hair_curves.new(name)
        c.add_curves([points.shape[1]]*len(points))
        c.position_data.foreach_set('vector', points.ravel())
        c.attributes.new('radius', 'FLOAT', 'POINT').data.foreach_set('value', radius.ravel())
        rgba = np.concatenate([tint, np.ones_like(tint[..., :1])], -1)
        c.attributes.new('tint', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', rgba.ravel())
        c.materials.append(stiff if name == 'whiskers' else mat)
        self.hair[name] = c
        s.collection.objects.link(bpy.data.objects.new(name, c))
    # Overcast sky: bright above, dimmer at the horizon, little light from the ground.
    w = bpy.data.worlds.new('sky'); s.world = w; w.use_nodes = True
    n, l = w.node_tree.nodes, w.node_tree.links
    where, split, ramp = n.new('ShaderNodeTexCoord'), n.new('ShaderNodeSeparateXYZ'), n.new('ShaderNodeValToRGB')
    half = n.new('ShaderNodeMapRange')
    half.inputs[1].default_value = -1
    l.new(where.outputs['Generated'], split.inputs[0]); l.new(split.outputs['Z'], half.inputs[0]); l.new(half.outputs[0], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = .45, (.36, .34, .315, 1)
    e[1].position, e[1].color = 1., (.90, .88, .86, 1)
    k = e.new(.55); k.color = (.78, .775, .76, 1)
    l.new(ramp.outputs[0], n['Background'].inputs[0]); n['Background'].inputs[1].default_value = (light or LIGHT)
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy, sun.angle = .72*(light or LIGHT), np.radians(40)
    lamp = bpy.data.objects.new('sun', sun); s.collection.objects.link(lamp)
    cam = bpy.data.cameras.new('c'); cam.clip_end = 1000
    co = bpy.data.objects.new('c', cam); s.collection.objects.link(co); s.camera = co
    self.camera, self.lamp = co, lamp
    r, y = s.render, s.cycles
    r.engine = 'CYCLES'
    r.filter_size = 1.5
    y.samples, y.use_denoising, y.use_adaptive_sampling = samples, True, False
    y.max_bounces, y.transmission_bounces, y.glossy_bounces, y.diffuse_bounces = 32, 32, 32, 4
    s.cycles_curves.shape = 'RIBBONS'
    s.view_settings.view_transform = 'Standard'
    p = bpy.context.preferences.addons['cycles'].preferences
    p.compute_device_type = 'METAL'; p.get_devices()
    for d in p.devices:
        d.use = d.type == 'METAL'
    y.device = 'GPU'
    r.film_transparent = clear


def picture(skin_, coat, hairs, solids, balls, camera, out, px, samples, ground=None, clear=False, light=None):
    Studio(skin_, coat, hairs, solids, balls, samples, ground, clear, light).shoot(camera, out, px)
