"""The graphics chip that Cycles renders on: Metal on a Mac; elsewhere OptiX or CUDA (NVIDIA), HIP (AMD) or oneAPI (Intel), whichever is found first."""
import sys

KINDS = ('METAL',) if sys.platform == 'darwin' else ('OPTIX', 'CUDA', 'HIP', 'ONEAPI')


def choose(bpy, scene):
    """Lets `scene` render on every chip of the first kind that is there, and gives that kind and the names. Never falls back to the processor: a picture would take hours without a word."""
    p = bpy.context.preferences.addons['cycles'].preferences
    for kind in KINDS:
        try:
            p.compute_device_type = kind
        except TypeError:                               # this build of Blender does not know the kind
            continue
        p.get_devices()
        names = [d.name for d in p.devices if d.type == kind]
        if names:
            for d in p.devices:
                d.use = d.type == kind
            scene.cycles.device = 'GPU'
            return kind, names
    raise RuntimeError(f'no graphics chip that Cycles can render on (looked for {", ".join(KINDS)}): install or update the driver of the graphics card')
