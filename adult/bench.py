"""How long pictures take and what that costs, measured on this computer. It writes only into the folder OUT.

    bench.py clip OUT [FRAMES] [SAMPLES] [CLIP FROM] [--code DIR]
                                                         neighbouring frames of a clip, made by film.py: seconds for each frame, for posing and for rendering, and the memory.
                                                         DIR is the folder `adult` of another copy of this repository, to measure other code
    bench.py same A B                                    do two such folders hold the same pictures? and how restless is the fur from frame to frame in each: everywhere, in the black fur,
                                                         and in the square of 32 pixels where B is more restless than A by most
    bench.py settings OUT [SAMPLES]                      one frame with other samples, denoisers and settings, against a picture with SAMPLES samples and no denoiser
    bench.py blend FILE [SAMPLES]                        renders the file OUT/frame.blend that `settings` leaves; needs only bpy, so another version of Blender can do it
"""
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from statistics import median
import numpy as np

CLIP, FIRST, WIDTH = 'leaves', 200, 1228                # the animal chews, and lids and head move
CROP = .38, .25, .62, .50                               # cheek, black chest and red flank: left, top, right, bottom as shares of the picture


def memory():
    """The most memory this process has held so far, in GB."""
    if sys.platform == 'win32':
        import ctypes
        from ctypes import wintypes
        names = 'peak now pool_peak pool nonpaged_peak nonpaged pagefile pagefile_peak'.split()
        info = type('Counters', (ctypes.Structure,), {'_fields_': [('size', wintypes.DWORD), ('faults', wintypes.DWORD), *((k, ctypes.c_size_t) for k in names)]})()
        info.size = ctypes.sizeof(info)
        k = ctypes.WinDLL('kernel32')
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD
        if not k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(info), info.size):
            return float('nan')
        return max(info.peak, info.pagefile_peak)/1e9
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1e9 if sys.platform == 'darwin' else 1e6)


class Card:
    """The most memory in use on an NVIDIA card, by all programs, looked at twice a second."""
    def __init__(self):
        self.most, self.on = None, True
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while self.on:
            try:
                out = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10).stdout
                self.most = max(self.most or 0, int(out.split()[0])/1000)
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                return
            time.sleep(.5)

    def stop(self):
        self.on = False
        self.thread.join(12)
        return self.most


def timed(owner, name, log):
    """Writes down when each call of a method begins and ends."""
    old = getattr(owner, name)

    def new(*a, **k):
        t = time.perf_counter()
        out = old(*a, **k)
        log.append((t, time.perf_counter()))
        return out
    setattr(owner, name, new)


def report(out, name, facts):
    print(json.dumps(facts, indent=1), flush=True)
    (out/f'{name}.json').write_text(json.dumps(facts, indent=1))


def clip(out, frames=10, samples=64, name=CLIP, first=FIRST):
    import film
    import studio
    if any(out.glob('*.png')):
        raise SystemExit(f'{out} has pictures already: film.py would skip those frames')
    logs = {k: [] for k in ('pose', 'move', 'shoot')}
    timed(film.Actor, 'pose', logs['pose']); timed(studio.Studio, 'move', logs['move']); timed(studio.Studio, 'shoot', logs['shoot'])
    card = Card()
    film.main(['', 'clip', str(out), name, str(WIDTH), str(samples), str(first), str(first+frames)])
    ends = [b for _, b in logs['shoot']]
    long = {k: [round(b-a, 2) for a, b in v] for k, v in logs.items()}
    report(out, 'times', dict(code=str(Path(film.__file__).parent.parent.name), clip=name, first=first, frames=frames, samples=samples, seconds_per_frame=round((ends[-1]-ends[0])/max(len(ends)-1, 1), 2),
                              **{k: round(median(v), 2) for k, v in long.items()}, memory_GB=round(memory(), 2), card_GB=card.stop(), every=long))


def picture(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert('RGB')).astype('f')/255


def same(a, b):
    names = sorted({p.name for p in a.glob('*.png')} & {p.name for p in b.glob('*.png')})
    if not names:
        raise SystemExit('no picture is in both folders')
    for n in names:
        d = np.abs(picture(a/n)-picture(b/n))*255
        light = (picture(b/n)-picture(a/n)).mean()*255
        print(f'{n}  most {d.max():.0f} of 255, mean {d.mean():.4f}, B lighter by {light:.4f}, pixels that differ {100*(d.max(2) > 0).mean():.3f} %, by more than 2 {100*(d.max(2) > 2.5).mean():.3f} %')
    if len(names) < 3:
        return
    squares = []
    for f in (a, b):                                    # steady motion drops out of the second difference; what flickers stays
        p = [picture(f/n) for n in names]
        off = np.array([np.abs(x-2*y+z).mean(2) for x, y, z in zip(p, p[1:], p[2:])])*255
        black = np.array([y.max(2) < .22 for y in p[1:-1]])
        print(f'{f.name}: restless {off.mean():.3f}, in the black fur {off[black].mean():.3f}')
        h, w = (k//32*32 for k in off.shape[1:])
        squares.append(off[:, :h, :w].reshape(len(off), h//32, 32, w//32, 32).mean((2, 4)))
    more = squares[1]-squares[0]
    i, y, x = np.unravel_index(more.argmax(), more.shape)
    print(f'worst square: B {squares[1][i, y, x]:.3f}, A {squares[0][i, y, x]:.3f}, around {names[i+1]} at {x*32}, {y*32}')


def settings(out, most=1024):
    from PIL import Image
    import film
    import motion
    c = motion.CLIPS[CLIP]
    cam = c.camera(FIRST/c.rate)
    px = WIDTH/cam[4]
    x = film.Actor(px, near=c.near)

    def posed(i):
        t = i/c.rate
        now = c.at(t)
        return x.pose(*now, [c.at(t-film.LAG), c.at(t-2*film.LAG)]), now[1].shut
    states = posed(FIRST), posed(FIRST+1)
    x.stage(*states[0], 64, ground=0.)
    st = x.studio
    cy, r = st.scene.cycles, st.scene.render
    usual = dict(samples=64, use_denoising=True, denoiser=cy.denoiser, denoising_use_gpu=cy.denoising_use_gpu)

    def shoot(name, **k):
        for key, v in {**usual, **k}.items():
            setattr(cy, key, v)
        t = time.perf_counter()
        st.shoot(cam, out/f'{name}.png', px)
        return round(time.perf_counter()-t, 2)
    shoot('warm', samples=1)
    (out/'warm.png').unlink()
    kinds = {f'samples_{n}': dict(samples=n) for n in (1, 16, 32, 48, 64)}
    kinds['raw_64'] = dict(use_denoising=False)
    for name, k in dict(optix_64=dict(denoiser='OPTIX'), oidn_card_64=dict(denoiser='OPENIMAGEDENOISE', denoising_use_gpu=True), oidn_processor_64=dict(denoiser='OPENIMAGEDENOISE', denoising_use_gpu=False)).items():
        try:
            cy.denoiser = k['denoiser']                 # not every computer has every one
            kinds[name] = k
        except TypeError:
            print('no', name)
    took = {name: [shoot(name, **k) for _ in range(3)] for name, k in kinds.items()}
    for on in (False, True):                            # with a new pose every time, as in a clip
        r.use_persistent_data = on
        took[f'kept_data_{on}'] = []
        for i in (1, 0, 1, 0):
            x.stage(*states[i], 64)
            took[f'kept_data_{on}'].append(shoot(f'kept_data_{on}'))
    r.use_persistent_data = False
    took['reference'] = [shoot('reference', samples=most, use_denoising=False)]
    ref = picture(out/'reference.png')
    dark = ref.max(2) < .22                             # the black fur, and the shadows
    facts = dict(usual=usual, seconds={k: median(v[1:] or v) for k, v in took.items()}, every=took, memory_GB=round(memory(), 2), error={}, error_in_black={})
    tiles = []
    for name in (*kinds, 'reference'):
        p = picture(out/f'{name}.png')
        d = (p-ref)**2
        facts['error'][name], facts['error_in_black'][name] = round(float(np.sqrt(d.mean()))*255, 3), round(float(np.sqrt(d[dark].mean()))*255, 3)
        h, w = p.shape[:2]
        tiles.append(p[int(CROP[1]*h):int(CROP[3]*h), int(CROP[0]*w):int(CROP[2]*w)])
    facts['tiles'] = [*kinds, 'reference']              # in crops.png, five in a row
    tiles += [tiles[0]*0]*(-len(tiles) % 5)
    Image.fromarray((np.vstack([np.hstack(tiles[i:i+5]) for i in range(0, len(tiles), 5)])*255).round().astype('u1')).save(out/'crops.png')
    for key, v in usual.items():
        setattr(cy, key, v)
    st.bpy.ops.wm.save_as_mainfile(filepath=str(out/'frame.blend'))
    report(out, 'settings', facts)


def blend(file, samples=64):
    import bpy
    import device
    device.full_speed()
    bpy.ops.wm.open_mainfile(filepath=str(file))
    s = bpy.context.scene
    print(*device.choose(bpy, s))
    tag = '.'.join(map(str, bpy.app.version))
    took = {}
    for n in (1, samples):
        s.cycles.samples = n
        s.render.filepath = str(file.parent/f'blender_{tag}_{n}.png')
        took[n] = []
        for _ in range(4):
            t = time.perf_counter()
            bpy.ops.render.render(write_still=True)
            took[n].append(round(time.perf_counter()-t, 2))
    report(file.parent, f'blender_{tag}', dict(version=tag, seconds={n: median(v[1:]) for n, v in took.items()}, every=took))


def main(a):
    if '--code' in a:
        i = a.index('--code')
        sys.path.insert(0, str(Path(a[i+1]).resolve()))
        a = a[:i]+a[i+2:]
    if len(a) < 3 or a[1] not in ('clip', 'same', 'settings', 'blend'):
        raise SystemExit(__doc__)
    where, more = Path(a[2]).resolve(), a[3:]
    if a[1] == 'same':
        return same(where, Path(more[0]).resolve())
    if a[1] in ('clip', 'settings'):
        where.mkdir(parents=True, exist_ok=True)
    dict(clip=clip, settings=settings, blend=blend)[a[1]](where, *(int(k) if k.isdigit() else k for k in more))


if __name__ == '__main__':
    main(sys.argv)
