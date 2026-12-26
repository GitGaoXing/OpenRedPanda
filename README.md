# OpenRedPanda

A furred, animated 3D model of an adult Chinese red panda (*Ailurus styani*), built entirely from code.
One size table defines the animal; the drawings, the body, the coat, the rig and nine motions are all computed from it.

![Five views of the adult red panda](docs/turnaround/1-body.png)

## Layout

| Folder | What it holds |
|---|---|
| `docs/turnaround/` | The drawings and the code that makes them. `panda.py` is the size table, `lines.json` the lines of the face. The model imports this code. |
| `adult/` | The 3D model: body, coat, rig, motion, rendering, Blender export and the live web page. `pattern/` holds the unwrapped map and the painted layer. |

The working documents [adult/README.md](adult/README.md) (what each file does, known approximations) and
[docs/turnaround/README.md](docs/turnaround/README.md) (where every measurement comes from) are in Chinese.
[AGENTS.md](AGENTS.md) lists the design decisions to keep.

## Set up

Needs [uv](https://docs.astral.sh/uv/). Developed on an Apple silicon Mac with 64 GB of memory.

```sh
cd adult
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r ../requirements.txt
```

## Run

All commands run in `adult/`. Results go to `adult/out/`, which is not part of the repository.

```sh
.venv/bin/python -W ignore mesh.py 2                                        # body only: a quick check of the installation
.venv/bin/python -W ignore film.py still out/three.png stand three 22 64    # one still: pose, view, pixels per centimetre, samples
.venv/bin/python -W ignore blend.py out/red-panda.blend                     # a Blender 4.5 file with rig, fur and all nine motions
.venv/bin/python -W ignore blend.py out/red-panda.glb                       # glTF for other programs: no fur, but a texture, skeleton, shape keys and the same motions
.venv/bin/python -W ignore web.py out/web                                   # data of the live page, about 12 minutes
```

Rendering takes 10-20 GB of memory: run one at a time.

### Live page

The page draws the animal with fur in WebGL 2: turn it, zoom, switch motions, scrub.
It loads the exported data from a folder `model` beside it.

```sh
mkdir -p out/live/model && cp web/* out/live/ && cp out/web/* out/live/model/
.venv/bin/python -m http.server 8792 --bind 127.0.0.1 --directory out/live
```

Then open <http://localhost:8792/>.

### Paint the pattern

The pattern is computed, and a transparent picture can be painted over it: painted hair takes the paint, all other hair stays as it is.

1. `.venv/bin/python -W ignore paint.py` writes `out/pattern/base.png` (the pattern laid flat) and `guide.png` (outlines and names of the pieces, in Chinese).
2. In a painting program, paint on a new transparent layer over `base.png`. What is painted at a place is seen there, within a few millimetres: that hair lies backwards is taken into account.
3. Save only that layer as `pattern/layer.png`: 4096 x 4096, transparent. Then build the stills, the Blender file, the `.glb` or the live page again.

Put `LAYER=path/to/picture.png` in front of any command to try another picture. Whiskers, claws, eyeballs, teeth, tongue, the white lock below the ear and the long hairs across its hollow cannot be painted.

### Drawings

Change the size table, then redraw. Each sheet has its own script, listed in `docs/turnaround/README.md`.

```sh
cd ../docs/turnaround
../../adult/.venv/bin/python sheet.py
```
