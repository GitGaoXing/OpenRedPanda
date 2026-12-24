# Working on the red panda

Goal: a photorealistic and cute adult Chinese red panda with skeletal animation.
Setup and commands: `README.md`. Evidence for every measurement: `docs/turnaround/README.md`.

## Source of truth

- Shape comes from the size table `docs/turnaround/panda.py` and the face lines `docs/turnaround/lines.json`. Change the
  table, never one view or the mesh alone, then redraw the sheets and rebuild the model.
- Head tables and lines are stored unscaled; `grown()` puts a point of the head on the animal, `shrunk()` takes it back.
- Lines marked `trial` are being tried out: lower belly, flatter back, black fur under the raised elbow. They become part
  of the table once the owner confirms them; until then the sheets still show the earlier shape.
- Get the bare mesh right first, then fur and colour.

## References

- One animal rules shape, markings and colours: Beiguo (贝果), adult, winter coat of November and December 2026.
- Label every other reference cub, juvenile or adult, and never mix their proportions.
- Photographs and video frames stay out of this repository. Only traced lines, measurements and links go in.
- Before measuring against a traced line, check on the enlarged photo which surface it follows. Check every mark of the
  face in a front and a side photo, and account for how far the ears are turned.

## Decisions to keep

- Deliberate exaggerations, not errors: head 12 % larger, trunk 3 cm shorter, tail 12 % thicker.
- Eye opening 12.4 x 11.5 mm on the animal. Do not shrink it to match a photo.
- Ear and the white lock below it are one rigid piece. It turns outwards and is never laid back. Seen from the front it is a
  butterfly with a smooth waist; its hairs run across the lock, outwards and slightly down.
- Raised hands stay beside the ears: elbow low at the ribs, forearm upright from the side and about 30 degrees outwards from
  the front. The upper arm stays inside the skin of the trunk.
- Chin white in front; from below a white V with near-black fur between its sides.
- Open mouth: lower lip round from the front, no white behind the corner of the mouth, dark middle of the lower lip.

## Checking a change

- Judge likeness strictly and feature by feature, from the front, side, three-quarter, back and top.
- Look at motion on the live page. Render stills only once the look is settled; do not render long clips.
- One render at a time, and no code edits while a clip is rendering. `film.py clip` skips frames that exist: delete a
  clip's old frames after a change.
