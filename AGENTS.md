# Working on the red panda

This repository builds a 3D model of an adult Chinese red panda (*Ailurus styani*) from code: body, fur, rig and ten motions
(standing, walking, yawning, standing up in threat, sitting and eating an apple slice, sitting and eating bamboo leaves, sleeping curled round its tail,
tilting its head, looking back over its shoulder, sitting and waving). Goal: photorealistic and cute, with natural movement.

Data flows one way: size table and face lines (`docs/turnaround/`) -> drawings, and -> body -> coat -> fur and rig -> motion ->
stills, Blender file, live web page (`adult/`). One way back exists: a motion made in the Blender file is read into `adult/clips/`
by `adult/take.py` and is then a motion like the others.

## Set up a new machine

Needs [uv](https://docs.astral.sh/uv/), Python 3.11 (uv fetches it) and, for rendering, a GPU and 10-20 GB of free memory.
Developed on an Apple silicon Mac. Stills, clips, the Blender and glTF exports and the game version also run on Windows with an NVIDIA card (commands in `README.md`); `adult/device.py` picks the graphics chip. The live page has not been run on Windows, and AMD and Intel cards are untested.

```sh
cd adult
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r ../requirements.txt
.venv/bin/python -W ignore film.py still out/three.png stand three 12 16    # check: about a minute, writes a small picture
```

Look at `adult/out/three.png`: a furred red panda standing, seen from the front left. If it is there, the setup works.
`adult/out/` holds results and caches; it is not in git and is rebuilt on demand.

## Read before changing anything

1. `README.md`: commands for stills, the Blender file, the live page and the drawings.
2. `adult/README.md` (Chinese): what each file does, poses and views, known approximations.
3. `docs/turnaround/README.md` (Chinese): where every measurement comes from, and at the end how certain it is.

## What good looks like

For choices that no rule below settles.

- Real first, then cute. Cuteness comes from the proportions, the big head and the big tail, and from a calm, curious face, never from a pleading one.
- Of several possible motions, make first the one that bends the body most: it shows faults of form and rig that easy motions hide.
- Do it the way modellers and animators usually do it. If a shortcut departs from that, say so before building on it.
- What counts is what the eye sees at the size and speed at which the work is shown. A fault seen there is fixed before the merge; one that
  shows only enlarged is written down in `adult/TODO.md`. If a limit set beforehand is missed but nobody can see the difference, show both to the owner; do not move the limit.

"Now" is the mark for a change to be delivered; how to check it is under "Checking a change". "Film" is where this is going.

| Part | Now | Film |
|---|---|---|
| Likeness | No region is "wrong" against photographs in the six views; a blind judge finds no fault that proves true | Cut together with footage of real red pandas, most people cannot tell which shot was made |
| Fur | No bald spot, split or skin showing through; black fur shows locks; no flicker when played | Hairs push each other aside, flatten under the body and swing by real physics (today only an approximate swing) |
| Motion | Nothing worse in `audit.py`; with fur, no part passes through another, no foot slides, no joint snaps | The bare skin passes too; motions join: sit down, stand up, start, stop, turn |
| Expression | Calm and curious, the eyes look at something | What it wants is clear without words |
| Light | Black arms and belly stand out from the background; it reads as a red panda at the size of a phone thumbnail | It stands in a real place, with matching shadows and surrounding light |
| Tools | Faster only where the picture looks no worse | With a set and fur physics, a shot of 10 seconds still renders overnight |

Whether it looks good is for the owner to say; clear away the plain faults first.

## Where the work stands

Done: the drawings, the body with its hand-laid edge flow (`adult/topo.py`), the coat, the rig, the ten motions, the painted layer, the animator controls, the Blender and glTF exports, the game version and the live page.
Stills, exports and the live page have all ten motions, with the apple and the bamboo. In the `.glb` the skin of the sitting, the lying and the back-looking animal is kept as shape keys (`laid...`, see `settled` in `adult/blend.py`).
In the Blender file the controls (`adult/controls.py`) carry all motions, and the shape keys of the skin follow the pose by themselves (`adult/correct.py`).
The wave (`adult/clips/wave.npz`) was made with these controls only. The side panel (`adult/panel.py`) has been run by script, not yet clicked in a Blender window.
The owner has not yet judged the sleeping motion as final.
In the walk the hind sole is planted flat for the first half of its ground time, as in footage of red pandas; dogs and cats are no model here. Then the foot rolls about the knuckles at the roots of the toes (`BALL` in `docs/turnaround/poses.py`), not about the front of the sole: the toes stay flat on the ground and their bones inside the skin. A closing hand still bends about the line at the front of the sole, or the grip on twig and apple would be lost; the skin of its back is laid over the bones of the fingers instead (`knuckled` in `adult/rig.py`). The bamboo twig lies in the hollow of the closed hand, claws in front.
Elbows and knees bend like hinges, and upper arms and thighs turn about their own length (`hinged` in `docs/turnaround/poses.py`), in all motions. No joint of a leg goes farther than that of a cat can (`RANGE` there, measured on cats: no numbers for red pandas were found): a foreleg that reaches far takes the shoulder blade along instead of becoming a straight line (`yielding`). `audit.py` checks both (`beyond`, `aside`); the right hip of the sleeper is still up to 4 degrees over while it lies down and gets up.
The bare skin has been gone over in all motions against anatomy and hairless cats: muscles (`adult/muscles.py`) swell and shorten under it as the joints bend.
Trunk and legs of the bare skin are as lean as the drawing of the skin says (`docs/turnaround/skin.py`); the bare tail is a cord, 1.8 cm thick a quarter of the way along it, 1.5 in the middle and narrowing to the tip, as on photographs of red pandas that had lost the hair there (`TAIL` in `skin.py`), and the rump narrows into it without a dent or a step. Evening out the skin would shrink so thin a cord to a thread where it bends, so it is laid round the tail bones at its own thickness in the end (`corded` in `adult/rig.py`). The furred tail is as approved. Behind the ears and on the nape the skin lies on skull and muscles of the neck (`NAPE` in `adult/shape.py`), or head and shoulders become one high arch as soon as the head goes down; the face is the same with and without fur. The fur does not lie on this skin but on its own base, as approved, and that base follows the skin as the animal moves: see "Two surfaces" under "Decisions to keep". The skeleton is there too (`adult/bones.py`): 181 bones, measured on the scan of a real one, carried by every pose. Skull, lower jaw and teeth (`adult/skull.py`) follow photographs of real specimens from six sides; they have rows of teeth of their own, narrower than those that show in the mouth of the furred animal (`docs/turnaround/mouth.py`), which stay as approved. The muscles of the whole body lie on these bones (`adult/anatomy.py`, 75 on each side): every one keeps its volume and swells as it shortens, and it depends on the pose alone. Back, neck, belly and tail follow the cat, for want of a dissection. In the tail (`cords` there) the outer muscles send long tendons far back, the inner ones are short bundles from vertebra to vertebra. The bare skin is laid over both in every pose (`adult/laid.py`): where flesh would stand out of the body the skin comes up over it and is drawn tight round about, also at the bent knee and the point of the elbow. Over that lies fat (`adult/fat.py`): it fills the hollows that a pose makes between haunch, flank and belly, as in hairless cats, so that a folded leg is a round haunch with a soft corner for a knee and not a stick, and it evens out the lumps that a bent spine presses out of the ribs. While a bare animal sits its legs follow the bones, and thighs and rump are laid on from outside (`fleshed` in `adult/rig.py`), so that thigh, knee and shank can be told apart; the round cushion under the fur would bury them and is used on the bare skin only as it lies down. A leg keeps the thickness it has in the standing animal however far it bends, and the point of the elbow is round (`limbed`, `shanked`, `elbowed` and `unwaisted` there): real skin slides over the joint and does not shrink to a stalk. The skin of a raised arm lies close round the upper arm instead of spanning the gaps like a cape (`wrapped`), and the flat muscle from the point of the elbow to the side of the chest closes the dent beside the elbow (`webbed`). On a standing or walking leg the skin runs slanting along the triceps to the point of the elbow and lies over the end of the ulna (`pointed`); few points of the net lie there, so they are pushed along the bone and not outwards from the joint. The upper arm itself is a full roll up to the plane where its skin meets that of the forearm (`armed`): the flesh alone lies so close to the ribs that the forearm seems to grow out of the chest. With the hand up beside the head in the threat, shoulder and upper arm are laid in one piece instead (`onearm`): there the skin is pushed to the open side of the arm only, for pushed out all round from the bone it tears open in the bend of the elbow and the shoulder is a ball of its own. Then its skin is drawn in onto deltoid, triceps, elbow and shoulder blade (`snug`): it lay one to two centimetres too thick and buried them. The corner between upper arm and forearm stays open, for there is no flesh in it. A lifted bare hand has a skin of its own (`adult/gloves.py`; `fingered` and `cuffed` in `rig.py`), laid round its bones and pads, every digit onto its own bones only, or a closed hand is a boxing glove; round the bent wrist the skin is evened out, but not on the digits, which would shrink to threads. The base of the fur does not take part in it. Between the knee and the flank of an animal that sits the skin is filled and evened by `spanned`, or the belly ends in a hard step on the knee. Do not even out the whole bend of the elbow to get rid of folds, for that wipes the upper arm out again; only skin that has folded over is laid flat (`unfolded`). When the trunk stands upright its belly sinks towards the pelvis (`sagged`), so that it grows wider from the chest down; an animal that sits is left out, and there the soft flank gives way to the folded thigh (`FLANK`), or it swallows the knee. The thighs of an upright trunk are as broad as its belly (`HAMS`), and its stretched hind legs show hollow, kneecap and calf (`kneed`), or they are posts; a groove from the groin to the flank parts those thighs from the belly, and behind each haunch is round down into the thigh (`parted`), or trunk and legs are one pair of trousers; behind the knee of an animal that sits flank and thigh run into each other in a soft groove (`POCKET`): look at that place from behind too, for from the side two skins that pass through each other look like a crease. Between knee and flank, and between elbow and ribs, loose skin runs across the gap like the web between two fingers (`filmed`), or a deep hole opens there; it may not run on over the point of the elbow, which would grow onto the belly. The waist of the bare skin is 12 cm wide: the owner wants a plump animal without a narrow waist, seen from the front too. The skin is drawn tight in places, and there the muscles give way below it without losing volume (`Muscles.under` in `adult/anatomy.py`; `anatomy.py measure` says how far they stood out). After a change there look at the rise of the arms frame by frame, for points in the armpit can jump from arm to trunk, and `audit.py` does not see it. `adult/audit_bones.py` measures what still reaches out (a few millimetres at kneecap, elbow, thumb and wrist; more only at the soft ends of the last ribs, which are left out). The base of the fur follows since the end of December 2026 (`Flesh.carried` in `adult/rig.py`): in the threat the belly and the thighs are as broad as on the bare animal, which one sees at once; in the walk thigh, knee and elbow come out too, but under the black fur that is hardly visible. Standing at rest nothing moves (in the breathing clip `idle` at most 6 mm, in armpit and groin), the haunches of a sitting animal stay the approved round cushion, and asleep nothing is changed. A pose of the furred skin takes about 6 to 12 seconds longer to work out for that.
The faults that remain are listed in `adult/README.md`; the deepest is the right forearm under the chest as the sleeper sits up.
All motions are measured by `adult/audit.py`, which needs no Blender; `adult/audit.json` holds the numbers that later changes must not exceed.
The game version (`adult/game.py`, `adult/cards.py`, `adult/baked.py`, `adult/web/pelt.js`, `adult/web/steady.js`) has four levels. The nearest one, 917,000 triangles, matters most to the owner, who chose this budget for its fine single hairs: 192,000 on the whole animal and 32,000 of down on the white rim of the ears (`under`), without which bare skin shows there. They take over the way of their neighbours and lean together in small locks (`gather` in `cards.LEVELS`); where the fur of the rim parts at the front corner of the ear, they are laid to one side, or bare skin shows there too (`Cards.combed`); the white fur of ears, cheeks and lock has settings of its own (`white`), and so has the black fur (`black`), in which locks are all there is to see; next comes the one of just under 50,000. Its fur is baked from the hairs of the high-quality coat; the owner chose this from samples. After a change to the lighting in `adult/web/pelt.js`, make the colour correction anew with `adult/match.py`, from all six of its views: fur is much darker where one looks along the tips of its hairs or straight down between them, and a match from the front alone leaves back and tail too bright from behind. Look at the brows and at the outline of crown and nape afterwards, and judge the light on black fur on a sitting animal as well as a standing one: the edge of the hind leg is grey when it stands, and the same fur is deep black when it sits. After a change to the thickness of one level, compare the outlines of all four, or the animal swells or shrinks where they change. The page draws with the WebGPU renderer of three.js and adds up its last pictures: thin hairs hold still, fast motion is slightly soft.
It has not been opened in a game engine or on a phone, and its motions have been checked from sampled pictures of the whole animal and from numbers, with face and hands not looked at closely in motion. Still behind the high-quality stills: at the nearest level the front end of the ear's white rim is a little blunt and flat, the rim is a little grey at its outermost edge from behind, the lock below the ear is thin, the outer edge of the white cheek is hard, from the front the upper edge of the back is too bright an orange and the forehead slightly dark, from the front quarter the rings of the tail are crisper than in the stills, under the root of the tail there is a small olive patch, the hair in the hollow of the ear shows too much, the black thighs are slightly grey when it sits, the outline of the hind leg is tufty from behind, the sides of the chest are too dark, and the knuckles of the closed hand are bald (item 13 of `adult/TODO.md`; thinner hairs over the baked shells of the 50,000 level, and cards that each show a lock of hair, were tried and did not win blind comparisons); at the 50,000 level the black chest and legs are flat inside, with tufts mostly at their edge; the inner band of the ear's rim is smooth from the side; from behind, the fuzz of the rim looks like a layer of its own and ends in a small step above the white lock; when the animal sits, a few black hairs of the 50,000 and 19,000 levels reach through the ground.

The drawings and the model agree, including the white band under the chin with the mouth shut and open, and the thickness of the tail.
The owner chose the resting face out of several: the white brow slants outwards, and a straight patch of mixed white and brown fur
lies over the outer half of the eye. The mouth is approved shut and open.
The tail rings show up to the edge of the fur where the tail is seen from the side; looking level along it,
from straight behind the walking animal or straight at the tip when it sits, they are faint, in the high-quality stills too.
The brown fur meets the white lock under the ear in one bow, without a corner. The colours of the live page are matched to
high-quality stills from the same cameras, above all the width of the white marks: compare again after a change to `adult/web/live.js`.

The owner approved the place, shape and movements of the ears. The ears of all sheets, clips and exports stand at rest unless a pose moves them.

Next steps:

1. What the bare skin still lacks: the blunt elbow of the arm that holds the food, the knob at the elbow of the propping arm, the pointed edge of the lower jaw with the mouth open, and the skin of the other poses drawn onto the muscles as on the raised arm (`snug`). The owner wants large movements right in the offline renders before anything else. How the furred animal looks at rest stays as approved.
2. The nearest level of the game version: the hair in the hollow of the ear, which shows too much and looks stiff (item 13 of `adult/TODO.md`).
3. The 50,000 level close up: hair inside the black chest and legs and a softer edge between the forelegs, then the inner band of the ear's rim (item 12 of `adult/TODO.md`).
4. The game version in a real engine, then motions that join the others (sit down, stand up, start, stop, turn, trot): items 9 and 10 of `adult/TODO.md`.
5. Later: other ages. Of these only the first has been started.

Keep this section true: update it in the same commit as the work it describes.

## How to make a change

1. Find where the cause lives. Shape and proportions: `docs/turnaround/panda.py` or `lines.json`. Hair length, direction and
   colour: `adult/coat.py`. Movement: `adult/motion.py`, `adult/rig.py` and `adult/muscles.py`; what lies under the bare skin: `adult/bones.py`, `adult/anatomy.py` and `adult/laid.py`. Never patch the mesh or a single view.
2. For a change of appearance, first write down what the reference shows, feature by feature and from several views.
3. Get the bare body right first, then fur and colour.
4. Check a small still, then the live page; then judge the result as described under "Checking a change".

Head tables and face lines are stored unscaled: `grown()` puts a point of the head on the animal, `shrunk()` takes it back.

## References

- One animal rules shape, markings and colours: Beiguo (贝果), adult, winter coat of November and December 2026. The videos are
  cited by their Bilibili number (BV...) and time in `docs/turnaround/README.md`.
- Label every other reference cub, juvenile or adult, and never mix their proportions. Use the Chinese red panda, not the
  Himalayan one (*Ailurus fulgens*).
- Photographs and video frames stay out of this repository, because they are private or may not be re-uploaded. Only traced
  lines, measurements and links go in. If one is needed and cannot be found from its link, ask the owner.
- Before measuring against a traced line, check on the enlarged photo which surface it follows. Check every mark of the
  face in a front and a side photo, and account for how far the ears are turned.

## Decisions to keep

- Deliberate exaggerations, not errors: head 12 % larger, trunk 3 cm shorter, tail 25 % thicker, and a round belly that
  makes the trunk about 15 % deeper than in the photographs. The dense fur of the tail fills the drawn outline, loose tips
  stand out beyond it.
- Two surfaces (`lean` in `shape.Skin`, `mesh.build`, `animal.dress`). The base of the fur is the form the owner approved: all fur is laid out on it, and stills, exports, the live page and the game version show it. The bare skin lies up to 3 cm below it on trunk, legs and nape, and under 2 cm on the tail;
  `audit.py` and the page with the sliders show that one. Both are laid by the same `rig.py`, with a few measures of their own (`FURRED`, `LEAN`). To lay the fur directly on the lean skin was tried: at rest it looks the same, but in the threat the hair follows the creases of the lean body and stands off in front of the hips.
  Instead the base follows the bare skin (`carried`): it keeps the distance that it has in the standing animal, and only the broad part of the way is taken over, for fur bridges what is narrower than it is deep. After a change to the bare skin look at the furred animal too.
- One skin, one pattern. The skin is cut once along the line of the lips (`adult/lips.py`); opening the mouth only parts the cut. A pose
  never hides, swaps or recolours faces. The white under the chin is drawn on the shut mouth (`UNDERCHIN` in `docs/turnaround/sheet.py`)
  and is carried along by the skin; `UNDERCHIN_OPEN` is used by the drawings only. After a change compare both states enlarged, at one scale.
- Painted colours (`adult/paint.py`): the transparent picture `adult/pattern/layer.png` lies over the colours that the program works out. Painted places take the paint;
  where nothing is painted, not one hair may change. The owner chose this over a single picture that decides everything. The map (`adult/pattern/map.npz`, made by `adult/unwrap.py`) is made once:
  made anew, it no longer fits pictures already painted. After a change here check three things: a build without paint is byte for byte the same; `base.png` painted back over the
  whole animal looks like the original; paint that crosses the cuts (soles, belly, underside of the tail, neck, rims of the ears) shows no seam.
- Controls (`adult/controls.py`): one control stands for one number of the pose program (`docs/turnaround/poses.py`), and the legs bend by the same rule, so motions can go both ways.
  Drivers use plain Blender expressions only (`pow`, not `**`): Blender does not run Python from files it does not trust. The `.glb` has no controls.
  The nine motions written in code stay the source; one of them changed in Blender is read back under a new name. `blend.py` writes the Blender file anew: work on a copy.
- Eye opening 12.4 x 11.5 mm on the animal. Do not shrink it to match a photo.
- Ear and the white lock below it are one rigid piece. Seen from the front it is a butterfly with a smooth waist; its hairs run across
  the lock, outwards and slightly down. The hairs in the hollow run nearly level, few and thin, over dark grey.
- The foot of the ear, the skin below the hollow that carries the lock, moves with the ear (`_pinna` in `adult/rig.py`). Held back, it stands out through the lock when the ear turns.
- An ear moves three ways (`docs/turnaround/earmove.py`): turned outwards up to 55 degrees, raised or lowered, tip forwards. It is not laid
  back: no clear footage. `lines.json` holds the raised ear and the skin is built from it; the place at rest is the mean of 21 ears of Beiguo.
- Elbow and knee are hinges. A pose says where hand and foot are, `hinged` turns upper arm and thigh about themselves until the hinge fits, and the forearm takes a share of the turn of the hand. In a new pose keep
  `rolls` on, and look at how far the bones turn: beyond about 85 degrees nothing has been tried. The skin is loose (`SLACK`): on the upper arm it hardly follows a small turn and takes up to a little under half of a large one, on the thigh nothing, which keeps the approved outline of the walk. The net of the skin comes out a little different on every machine: count folds on several nets before calling a change no worse.
- Closed hand (`closed` and `combed` in `adult/rig.py`): the digits bend about the line on which they stand on the ground, so in a closed hand the palm would come out through the back and the knuckles would be bald.
  Back and palm are kept apart there, and the fur of the hands keeps its angle to the skin. `audit.py` cannot see this fault (back and palm are one part to it): after a change to a hand look at its back enlarged, with fur.
- Fur of trunk and thighs never runs under the skin (`unsunk` in `adult/rig.py`): where a haunch is pushed together, as in all sitting and lying poses, the skin itself carries the way of the hair, and the hair lies flat (`FLAT`).
  Tried and dropped: turning the hair just until it is free of the skin (a whorl), and leaving it at its full height (the haunch swells). After a change look at the left haunch of the sleeper as it sits up (`sleep` at 21.3 s) and at one sitting pose, with fur.
- Raised hands stay beside the ears, a little outside them: forearm upright from the side and about 30 degrees outwards from the front, elbow below the chin and clear of the ribs. The upper arm stands 36 degrees
  outwards (`RAISED` in `docs/turnaround/poses.py`; the owner chose this over 20 degrees, with which it lay against the ribs and the forearm seemed to grow out of the chest). The slider for a raised hand in the Blender file follows `RAISED`:
  after a change there, a clip made with that slider (the wave) has to get its values in `adult/clips/` corrected, or it plays differently in Blender than in the stills.
- Sitting: the haunches are a round cushion pressed flat on the ground, wider than the waist, each thigh one large egg up to the knee; the tail leaves from under them
  in its full width (`Flesh.seated` in `adult/rig.py`) and lies in a bow on the side of the forefoot that stands. In every new pose lay the tail
  across the default view, not along it, or the rings vanish. It eats from one hand while the other arm props the chest.
  An apple slice goes to the mouth; with bamboo (`adult/bamboo.py`) the hand hardly moves and the head comes to the leaf, which then hangs out of the corner of the mouth.
- Sleeping (`adult/sleeping.py`): the head rests on the tail, not on the paws, and the tail runs on under the whole face, its tip showing beyond the far cheek. The ring is closed
  by curling the trunk (chest about 90 degrees against the hips), never by a longer tail. The hand slides along the tail with the chest, back as it lies down and forward as it wakes: a hand that lies behind while the chest is up pulls the arm through thigh and belly. While it lies there the shoulder blade is swung forward (`REACH`), or the shoulder would bend backwards, and the right knee points inwards in front of the belly, or the hip would fold farther than a hip can. From low in front, back and crown form one unbroken arch.
- Tilting the head and looking back (`adult/glancing.py`): neck and chest go along, and the head moves over to its lower side. In any new movement of the head check three things:
  no foreleg is pulled straight (the elbow then snaps from one frame to the next; lower the chest a little), the white lock of the inner ear stays clear
  of the shoulder (turn the chest more, not the neck), and shoulders and crown join without a notch (the fur of the nape stands off, `full` in `turned`).
- Shape keys in the exports take values from 0 to 1 where they can: some programs that read a `.glb` cut off negative ones.
- Chin white in front; from below the white is a narrow band (about 1.1 cm) along the lower lip from corner to corner, with a near-black point
  behind its middle. The pattern is the same with the mouth shut and open; the white never runs back in separate points.
- Open mouth: lower lip round from the front, no white behind the corner of the mouth, dark middle of the lower lip.

## Checking a change

- After a change of form, rig or motion run `audit.py` in `adult/` (ten to fifteen minutes for all motions, one or two for one, as in `audit.py wave`; no Blender and no graphics card needed). It measures parts that lie in one another,
  folded and stretched skin, contact with the ground, sliding feet and snapping joints, and fails where something is worse than in `adult/audit.json`. Never raise the mark (`audit.py keep`) to get a pass: look at the place first, and name in the
  commit what got worse and why. `audit.py look OUT CLIP@SECONDS` draws the bare skin from the six views below, good enough for judging it blind. Fur, colours and claws it does not see.
- After a change that the furred animal can show (form, rig, motion, fur, colour) run `compare.py` in `adult/` against the last approved commit, by default `origin/main`. It points at every part whose colour, outline or texture changed, but it never fails and cannot know what was meant:
  look at each place in `out/compare/report.png`, and name in the pull request the ones that were not the aim of the change. Add a view for the pose you worked on. No report is no proof: it sees only the poses and sides it draws, and it does not replace looking at the whole animal.
- To try a single joint, or to find which joint of a pose spoils the skin, use the page with the sliders (`jointpage.py`, see `README.md`). It shows the same skin and the same faults as `audit.py`, and its "pose code" hands a pose on as text.
- Judge likeness strictly and feature by feature, from the front, side, three-quarter, back and top.
- A new pose or shape: go through the whole animal, not only the part you worked on. In six views (both sides, front, front left, rear, rear right),
  bare skin first, with the mouth and the ears moving as in the clip, then fur: head and neck, chest and shoulders, each foreleg, back line, belly, rump, root of the tail and tail, each hind leg,
  contact with the ground and weight. For each region write what the real animal looks like in this pose, then what the picture shows, then
  "OK", "wrong" or "cannot tell". A region without a reference is "cannot tell", never "OK", and is named in the report.
- Then have the pictures judged blind: a fresh agent or person gets only the pictures, this list of regions and the deliberate exaggerations above,
  not what was changed or what you suspect, and always the bare skin too: fur hides faults of form. It sees faults that the maker looks past, and it also reports false ones: check each against
  footage before changing anything.
- When fur looks wrong in one pose only, look at the bare skin in that pose first: the cause is often the skin, and hair or colour can only hide it.
- After a change of form look at the colours and the length of the hair too. Many rules in `adult/coat.py` are projected from one drawing and land elsewhere on a new form, and skin that comes near the outline of the fur goes bald. Turned ears and a tilted head show it.
- When a fault has a cause in the code, look for the same cause in all other poses.
- After a change of the head, run `agree_head.py` in `docs/turnaround/`: surface and drawings agree within about 2 mm.
- Look at motion on the live page. Render stills only once the look is settled; do not render long clips.
- One render at a time, and no code edits while a clip is rendering. `film.py clip` skips frames that exist: delete a
  clip's old frames after a change.
