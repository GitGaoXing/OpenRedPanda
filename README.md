# OpenRedPanda

**How far is AI from making a film as good as Avatar or Zootopia? This project finds out in public, starting with one animal.**

<img src="docs/red-panda.png" width="560" alt="A furred red panda holding a yellow battery. A window in the battery shows the same red panda holding a smaller battery, and so on.">

*Rendered in Blender from this model, without an image generator. The battery scene was a one-off and is not part of this repository.*

OpenRedPanda is a furred, animated 3D model of an adult Chinese red panda (*Ailurus styani*), built from code.
One size table defines the animal; the drawings, the body, the coat and the rig are computed from it.
A person sets the direction and judges the result, and AI writes the code.

## Where it stands

- **Done:** body, fur, rig, ten motions, a live web page, Blender and glTF exports, and a game version with four levels of detail.
- **Not good enough yet:** as the sleeping animal sits up, its lowered chest covers part of the right forearm, about 1.5 cm deep. The fur hides it; the bare skin does not.
- **Runs on Windows too:** stills, clips, the Blender and glTF exports and the game version, tried on one laptop with an NVIDIA RTX 4060. The live page has not been run there, and AMD and Intel cards are untested.
- **Not tried yet:** a game engine or a phone.

Progress is posted on X: [@RedPandaXing](https://x.com/RedPandaXing). The full list of known faults is in [adult/README.md](adult/README.md) (Chinese).

![Five views of the adult red panda, with its measurements in centimetres](docs/turnaround/1-body.png)

## Layout

| Folder | What it holds |
|---|---|
| `docs/turnaround/` | The drawings and the code that makes them. `panda.py` is the size table, `lines.json` the lines of the face. The model imports this code. |
| `adult/` | The 3D model: body, coat, rig, motion, rendering, Blender export, game version and the live web page. `pattern/` holds the unwrapped map and the painted layer, `clips/` the motions made in Blender. |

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

### Windows

Needs Windows 10 or 11, [uv](https://docs.astral.sh/uv/) and a graphics card with a current driver. The renderer picks the card by itself: OptiX, then CUDA (NVIDIA), HIP (AMD), oneAPI (Intel).
Without a usable card it stops with an error; it never falls back to the processor.
On a laptop with an RTX 4060 (8 GB) and 32 GB of memory the small test picture takes about two minutes the first time and one minute after that; in a clip a frame of 1228 x 1080 pixels with 64 samples takes about 18 seconds, with 14 GB of memory and 4.5 GB of video memory in use.
Windows slows programs without a window in front down to save power, here two to three times. The programs ask it not to, for themselves only; no setting of the computer is changed.
In PowerShell:

```powershell
cd adult
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r ..\requirements.txt
.venv\Scripts\python.exe -W ignore mesh.py 2
.venv\Scripts\python.exe -W ignore film.py still out/three.png stand three 12 16
```

If uv reports `403 Forbidden` for `download.blender.org`, install the same versions from PyPI alone:

```powershell
(Get-Content ..\requirements.txt) -notmatch 'index-url' | Set-Content $env:TEMP\red-panda.txt
uv pip install --python .venv\Scripts\python.exe -r $env:TEMP\red-panda.txt
```

In all commands below write `.venv\Scripts\python.exe` for `.venv/bin/python`. To put a variable such as `LAYER` in front of a command, set it first: `$env:LAYER = 'path\to\picture.png'`.
The folder of the live page is made like this:

```powershell
New-Item -ItemType Directory -Force out\live\model
Copy-Item web\* out\live
Copy-Item out\web\* out\live\model
```

## Run

All commands run in `adult/`. Results go to `adult/out/`, which is not part of the repository.

```sh
.venv/bin/python -W ignore mesh.py 2                                        # body only: a quick check of the installation
.venv/bin/python -W ignore film.py still out/three.png stand three 22 64    # one still: pose, view, pixels per centimetre, samples
.venv/bin/python -W ignore blend.py out/red-panda.blend                     # a Blender 4.5 file with controls, fur and all ten motions
.venv/bin/python -W ignore blend.py out/red-panda.glb                       # glTF for other programs: no fur, but a texture, skeleton, shape keys and the same motions
.venv/bin/python -W ignore web.py out/web                                   # data of the live page, about 12 minutes
```

Rendering takes 10-20 GB of memory: run one at a time.

### Did a change spoil something else?

```sh
.venv/bin/python -W ignore compare.py                                       # the files as they are now against origin/main
.venv/bin/python -W ignore compare.py 519e16f walk=walk_side@0.9:42,8       # against another commit, and with one more view
```

It draws both versions of the furred animal from the same cameras (standing, threat, sitting up after sleep, and the face) and marks every part whose colour, outline or texture changed: see `out/compare/report.png`.
It never fails, and it cannot tell a change that was meant from one that was not. Without a graphics chip add `--cpu`: about 2 minutes for each of up to 12 pictures, and 10 minutes more when the skin has to be built first. The pictures of the old version are kept for the next time.

### Page for checking joints

A white model with a checkerboard on its bare skin, and a slider for every way in which a joint can turn (105 of them). The page runs `rig.py` itself in the browser, so any mix of joints gets the skin of the films, about a second after the slider stops.
Under each slider: where the skin breaks when this joint alone turns (measured beforehand), the limits of the joint, and what the ten motions use. Any second of a motion can be the start.

```sh
.venv/bin/python -W ignore jointpage.py                                     # about 15 minutes; fetches 30 MB once
.venv/bin/python -m http.server 8794 --bind 127.0.0.1 --directory out/joints
```

Open `http://localhost:8794/`.

### Live page

The page draws the animal with fur in WebGL 2: turn it, zoom, switch motions, scrub.
It loads the exported data from a folder `model` beside it.

```sh
mkdir -p out/live/model && cp web/* out/live/ && cp out/web/* out/live/model/
.venv/bin/python -m http.server 8792 --bind 127.0.0.1 --directory out/live
```

Then open <http://localhost:8792/>.

### Game version

`game.py` writes the animal for game engines: four levels of detail and the food as `.glb` files in metres, each with skeleton, skin, fur, face sliders and all ten motions.
The fur is baked from the hairs of the high-quality coat into pictures and shown by thin layers of skin with gaps between the hairs, by cards (small transparent pictures of a tuft) and by single hairs.

| File | For | Triangles |
|---|---|---|
| `red-panda-lod0.glb` | filling the screen (173 MB) | 917,000 |
| `red-panda-lod1.glb` | the usual distance | 50,000 |
| `red-panda-lod2.glb` | far away | 19,000 |
| `red-panda-lod3.glb` | very far, or many at once | 6,500 |

```sh
npm install                                                                 # once: three.js, for the page only
.venv/bin/python -W ignore game.py                                          # all files and the page, about 3 minutes; the first time about 3 more to bake the fur, with 12 GB of memory
.venv/bin/python -m http.server 8793 --bind 127.0.0.1 --directory out/game
```

Then open <http://localhost:8793/game.html>. The page draws with WebGPU, and with WebGL 2 where a browser has none (`?webgl` asks for that).
It adds up the last pictures (`adult/web/steady.js`), so that thin hairs neither break up nor flicker; in an engine, turn on its temporal antialiasing (TSR, TAA).
Under 自动 (auto) it picks the level by the size of the animal on the screen: below 20, 14 and 6 pixels per centimetre the next lighter one takes over (`NEED` in `adult/web/game.js`); touch devices take the heaviest only when asked.

On a laptop with an RTX 4060 (8 GB) under Windows, in Chrome at 1920 x 1080, all four levels hold the 60 pictures a second of the screen. The card needs about 7 ms for a picture of the finest level with the whole animal in view, about 12 ms close up, and 2 to 3 ms for the others; about 5 of the 7 ms are fur. The page takes up to 1.4 GB of video memory. At 2560 x 1440 close up the finest level falls to about 51 pictures a second.
Making all the files took 22 minutes there with nothing kept from earlier runs, against the few minutes given above for the Mac, and left less than 1 GB of its 32 GB of memory free.

The files show the right colours with a standard glTF material, but the red fur comes out darker from the front than in the stills, with about half their light. The full look needs the hair lighting in `adult/web/pelt.js`,
which has to be carried over into the material of the engine; `adult/README.md` describes the data it reads. The files have not been tried in a game engine or on a phone yet.

### Animate in Blender

The Blender file has controls: drag a foot and the leg bends, move the body and the feet stay. Yellow is the middle, blue the animal's left, red its right.
The skin and fur in Blender are simplified; the program lays both in full for the page and the stills.

1. Save a copy of `out/red-panda.blend`, because `blend.py` writes that file anew. In the 3D view press N and choose the tab 小熊猫 (red panda; its labels are in Chinese): pick a motion, start a new one from the current pose, set the face.
   If the tab is missing, run the text `panda_panel.py` in the Scripting workspace. The controls work without it.
2. Read the motion back: `.venv/bin/python -W ignore take.py FILE.blend ACTION NAME`. `NAME` is a new English word.
3. Use it like the others: `web.py out/web NAME`, `film.py still out/a.png NAME@1.6 60,8 22 64`, or `blend.py` for the Blender file and the `.glb`.

`clips/wave.npz`, a sitting wave, was made this way.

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

## Licence

| What | Licence |
|---|---|
| Code, and the data that the model is computed from | [Apache 2.0](LICENSE) |
| Pictures: every `.png` in this repository | [CC BY 4.0](LICENSE-IMAGES) |

Both allow commercial use. For the pictures, credit "OpenRedPanda by RedPanda" and link to this repository.

The programs use Blender (`bpy`, GNU GPL) and the web page three.js (MIT). Neither is part of this repository; each keeps its own licence.
The videos that the measurements were taken from belong to their authors and are not covered.
