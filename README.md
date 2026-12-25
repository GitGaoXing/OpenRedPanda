# OpenRedPanda

A furred, animated 3D model of an adult Chinese red panda (*Ailurus styani*), built entirely from code.
One size table defines the animal; the drawings, the body, the coat, the rig and six motions are all computed from it.

![Five views of the adult red panda](docs/turnaround/1-body.png)

## Layout

| Folder | What it holds |
|---|---|
| `docs/turnaround/` | The drawings and the code that makes them. `panda.py` is the size table, `lines.json` the lines of the face. The model imports this code. |
| `adult/` | The 3D model: body, coat, rig, motion, rendering, Blender export and the live web page. |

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
.venv/bin/python -W ignore blend.py out/red-panda.blend                     # a Blender 4.5 file with rig, fur and the four motions without food
.venv/bin/python -W ignore blend.py out/red-panda.glb                       # glTF for other programs: no fur, but skeleton, shape keys and the same four motions
.venv/bin/python -W ignore web.py out/web                                   # data of the live page, about 10 minutes
```

Rendering takes 10-20 GB of memory: run one at a time.

### Live page

The page draws the animal with fur in WebGL 2: turn it, zoom, switch motions, scrub.
Two motions, sitting and eating an apple slice or bamboo leaves, play only here.
It loads the exported data from a folder `model` beside it.

```sh
mkdir -p out/live/model && cp web/* out/live/ && cp out/web/* out/live/model/
.venv/bin/python -m http.server 8792 --bind 127.0.0.1 --directory out/live
```

Then open <http://localhost:8792/>.

### Drawings

Change the size table, then redraw. Each sheet has its own script, listed in `docs/turnaround/README.md`.

```sh
cd ../docs/turnaround
../../adult/.venv/bin/python sheet.py
```
