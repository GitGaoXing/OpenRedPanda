"""The graphics chip that Cycles renders on: Metal on a Mac; elsewhere OptiX or CUDA (NVIDIA), HIP (AMD) or oneAPI (Intel), whichever is found first.
And the full speed of the processor on Windows."""
import sys

KINDS = ('METAL',) if sys.platform == 'darwin' else ('OPTIX', 'CUDA', 'HIP', 'ONEAPI')


def full_speed():
    """Windows runs a program without a window in front at a lower speed to save power, here two to three times slower. This asks it not to, for this process only;
    nothing in the settings of the computer changes. `motion.py` calls it, which every program that takes long imports, the helper processes too."""
    if sys.platform != 'win32':
        return
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [('version', wintypes.ULONG), ('control', wintypes.ULONG), ('state', wintypes.ULONG)]
    s = Throttling(1, 1, 0)                             # we decide about the execution speed (1), and it is not to be throttled (0)
    try:
        ctypes.WinDLL('kernel32').SetProcessInformation(wintypes.HANDLE(-1), 4, ctypes.byref(s), ctypes.sizeof(s))          # this process, ProcessPowerThrottling
    except (AttributeError, OSError):                   # an older Windows does not know it: then it is only slower
        pass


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
