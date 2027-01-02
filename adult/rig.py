"""Moves the animal. The bones and poses are those of the turnaround drawings (poses.py); the skin follows them by weights, the hair follows the skin at its root.

A pose is a `Body` of poses.py plus a `Face`: how far the mouth is open, the lids shut, the ears turned and the chest filled.
"""
from dataclasses import dataclass, field
import copy
import hashlib
from pathlib import Path
import threading
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.interpolate import PchipInterpolator
from scipy import ndimage
from scipy.spatial import cKDTree
import shape as S
import digits
import gloves
import muscles
import mesh
import poses as P
import face as F
from lips import Lips
from shape import A, H, M, SIZE, back, own, step, unit

HERE = Path(__file__).resolve().parent
KINDS = 'foreL', 'foreR', 'hindL', 'hindR'
NAPE = 27., 46., 1.                                     # the skin over the neck of the standing animal, from its shoulders to the back of the head; when it lies curled up this rises by so many cm above the straight line between the two ends
GROUND = .5                                              # how high the skin of a seated animal lies above the ground, on its pressed fur
BENT = 10, 22                                           # degrees between pelvis and root of the tail: from where on, and from where on fully, the root goes with the tail whole
CORD = 2.5, 6.                                          # from there to there along the tail its bare skin goes over from the rump into a cord of its own thickness
TAILFUR = 2.3                                           # length of its fur, as in shape.py
TAILS = 18                                              # frames along the tail
BLUR = dict(fore=((17.6, 9.6, 2.6), (6, 5, 2.6)), hind=((19.5, 10.4, 4.0), (7, 6, 3)))        # as in poses.py: heights at which one bone hands over to the next, and over what length


@dataclass
class Face:
    mouth: float = 0.                                   # degrees
    tongue: float = 0.
    shut: tuple = (0., 0.)                              # lids, left and right, 0 to 1
    ears: tuple = ((0., 0., 0.), (0., 0., 0.))          # each ear: turned outwards, degrees; 1 raised, 0 at rest, -1 hanging outwards; tip forwards, degrees
    breath: float = 0.                                  # centimetres the ribs move out
    gaze: tuple = (0., 0.)                              # eyes to the animal's left and up, degrees; or two such pairs, for the left and the right eye
    nose: float = 0.                                    # tip of the nose lifted, 0 to 1
    brow: float = 0.                                    # brows raised, up to 1, or drawn down, to -1
    puff: float = 0.                                    # whisker pads pushed up and out, 0 to 1
    fan: float = 0.                                     # whiskers swung forwards, degrees
    lick: float = 0.                                    # tip of the tongue from the lips, 0, up over the nose, 1

    def gazes(self):
        return self.gaze if np.ndim(self.gaze) == 2 else (self.gaze, self.gaze)


def tail_frames(b):
    """Frames along the tail of a pose, and where they stand along it."""
    s, line = b.way, b.tail_line
    d = unit(np.gradient(line, axis=0))
    flat = unit(np.c_[-d[:, 1], d[:, 0], 0*s])
    # At its root it points to the animal's left; from there on it keeps its side, so that the tail can be bent right round to the front.
    side = np.where(np.einsum('ij,ij->i', flat[1:], flat[:-1]) < 0, -1, 1)
    flat = flat*(np.r_[1, np.cumprod(side)]*(1 if flat[0]@b.pelvis.R[:, 1] > 0 else -1))[:, None]
    # The tail turns about its own axis with the pelvis, less towards its tip.
    at = np.linspace(0, s[-1]*.97, TAILS)
    i = np.abs(s[:, None]-at).argmin(0)
    return at, line[i], np.stack([d[i], flat[i], np.cross(d[i], flat[i])], 2)          # columns are the axes


def matrices(b, rest):
    """All bones of a pose as (n, 3, 4), as the skin follows them. `rest` is the standing pose of the size table."""
    out = [np.c_[f.R, f.new-f.R@f.old] for f in b.back[1:]]+[np.c_[b.head.R, b.head.new-b.head.R@b.head.old]]
    for k in KINDS:
        g = b.legs[k]
        first = g.frames[0]
        if k[:4] == 'fore':                             # the skin over the shoulder blade takes part of its movement, as in poses.fore
            m = np.array([1, 1 if k[4] == 'L' else -1, 1.])
            sho = P.FORE[1]*m
            q = b.chest.R.T@first.R
            blade = np.degrees(np.arctan2(q[2, 0], q[0, 0]))
            rise = (g.joints[1]-b.chest(sho))@b.chest.R
            first = P.Frame(sho, b.chest(sho)+b.chest.R@(rise*[1, 1, .3 if rise[2] > 0 else 1]), b.chest.R@P.turn(blade/2))
        out += [np.c_[f.R, f.new-f.R@f.old] for f in (first, P.slack(g, k[:4], 1 if k[4] == 'L' else -1), *g.frames[2:], g.toes)]
    if hasattr(b, 'tailbones_'):                         # read from a file: posed.py
        return np.concatenate([out, b.tailbones_])
    _, p0, R0 = tail_frames(rest)
    _, p1, R1 = tail_frames(b)
    for a, b_, U, V in zip(p0, p1, R0, R1):
        R = V@U.T
        out.append(np.c_[R, b_-R@a])
    return np.array(out)


FIST = (55., 85.), .2, (.15, -.15), 2.6                   # a closed hand: degrees from which on and at which back and palm are kept apart at the joint of the digits; the height of that joint, how far beyond it the back
                                                        # lies at least and the palm at most, and how far along the foot that reaches
HIDDEN = .95                                            # share of its length that the hair in the fold of a closed hand loses: it would come out through the back
COMBED = 10., 30.                                       # degrees between hair and skin, from which on it is combed along the skin, and altogether
SUNK = 18., 40.                                         # degrees by which the hair of trunk and thighs runs into the skin, from which on it is laid along the skin, and altogether
FLAT = .4                                               # how high it then stands against the hair about it: at its full height a haunch pushed together would swell
UP = (0., 1., 0.), (0., 1., 0.)                          # both ears raised: so the skin is built, and an ear at rest is one that has settled


def onto(a, b):
    """The smallest turns that bring the unit vectors `a` onto `b`."""
    v, c = np.cross(a, b), np.einsum('ij,ij->i', a, b)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3)+K+K@K/np.maximum(1+c, .05)[:, None, None]


def halfway(A, B, at):
    """A bone that has made half of the turn from A to B, about the joint that stands at `at` in the standing pose."""
    R = A[:, :3].T@B[:, :3]
    c = np.clip((np.trace(R)-1)/2, -1, 1)
    axis = np.array([R[2, 1]-R[1, 2], R[0, 2]-R[2, 0], R[1, 0]-R[0, 1]])
    if c > .99999 or np.linalg.norm(axis) < 1e-6:
        H = A[:, :3]
    else:
        x, y, z = axis/np.linalg.norm(axis)
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        t = np.arccos(c)/2
        H = A[:, :3]@(np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K)
    o = ((A[:, :3]+B[:, :3])@at+A[:, 3]+B[:, 3])/2
    return np.c_[H, o-H@at].astype('f')


LEVEL = float(unit(P.FORE[3]-P.FORE[2])[0])            # share of the forearm's direction that points along the foot when standing
DAMP = .05
OUT = .30                                               # share of the upper arm's direction that points away from the ribs from which on an arm counts as raised
KNEE = 1.9                                               # cm from the joint of a bent knee to the skin, on all sides
SLACK = dict(fore=(28.5, 5., 14.5, 5.), hind=(16.5, 5., 15.5, 6.5))       # behind the elbow and before the knee: middle and reach of the skin that is pushed together there
PLATE, BULGE, QUADS = np.array([3.6, 1.5, 1.6]), .7, 1.1                             # half thickness of a folded hind leg at hip, knee and ankle, and how much more in the middle
SHEET = dict(hind=(60, 8), fore=(30, 10))                               # how wide the hollows are that loose skin runs across, and how often it is drawn tight
MELT = 1.8                                             # cm over which thigh and shank run into each other under the skin of a seated animal
PITS = dict(crook=((36.4, 5.6, 10.8), (34.4, 7.2, 11.8), 4.6), slope=((39.6, 5.2, 20.2), (43.6, 5.4, 18.6), 5.), hock=((5.2, 6.2, 5.), (5., 4.6, 8.8), 3.6))        # at rest: the bend of the elbow with its outer side, the slope from the neck to the shoulder, and the hollow over the heel; middle line and reach
COVER, SOFT = .4, .15                                               # cm of skin and fat over a muscle in motion, where it is not less at rest
WEBBED = .3                                             # share of the smooth surface between ribs and elbow that a raised arm of the bare skin gets once it is laid over the muscles; more would bare the elbow
CROOK = 36.4, 5.6, 10.6                                  # the bend of the elbow at rest: fore side, just below the body
FULL = 1.9                                              # centimetres by which the throat then stands out between jaw and chest
BOW = 25, 60                                            # degrees between chest and head from which on the throat is laid anew, and at which it is wholly so
# All that is said above is for the base of the fur (shape.Skin). The bare skin is leaner, and there it is:
LEAN = dict(slack=(32., 3.5, 13., 7.),                   # behind the elbow
            plate=np.array([3.1, 1.2, 1.1]), taut=.5,    # half thickness of a folded hind leg, and how far the skin over it is drawn tight: knee and shank show a little, as on a cat without fur
            hock=((6., 6.2, 5.), (7., 4.6, 9.2), 3.8), ham=12.2, full=1., throat=.4,      # the throat in its full form would push the lean neck against the open jaw
            seat=(np.array([.4, .7, 0]), .3), thigh=(np.array([0, .3, -.6]), np.array([-.3, .3, -.9])))      # how much smaller cushion and thighs of an animal that sits are than sitting.py and sleeping.py say
HAUNCH = 3.6, 5.6, np.array([.95, .95, 1.06]), 1., 14, 24, .8       # a bare animal that sits: cm that the thigh is thick at knee and hip, how large its cushion is beside that of the fur, how softly they run into each other,
                                                        # in how many turns the skin comes out to them, and rounds of smoothing at the end
CUFF = 3.8, 1.8, 500, .5, .40, 4., (30, 24, 20, 16, 12, 10, 8, 6, 5, 4, 3, 3), .15, 2.      # round the wrist of a lifted hand the skin is evened out: cm about the joint, over how many cm that fades, rounds, and how far a round goes in and out again; then it comes up over the bones: cm about the joint, rounds of smoothing turn by turn, cm of skin over them; last, how far along the foot this reaches: cm beyond the place where the digits begin, which keep their own skin
ALOFT = 1.6                                             # a hand that is lifted by 1/1.6 of its way has the skin of a hand in the air
FINGERED = 37.6, 1.4                                    # from where on along the foot, and over how many cm, the digits of a lifted hand get their own skin
SPAN = 4.5, 8., np.array([-2., -1., 2.]), .5, 24, .8      # the dip between the knee of a seated animal and its flank: radius of the ball that goes into it, how far about its middle this reaches, cm; that middle seen from the knee; how far below the knee it ends; rounds in which it is evened out, and how far about the kneecap it is not
KNUCKLES = (30., 70.), .3, 1., (10, 8, 6, 5, 4, 4, 3, 2, 2, 1), 1.5  # a closed hand: degrees of bend from which on the skin of its back is laid over the bones of the fingers, and altogether; cm of skin over them, how much less a bone lifts skin beside it, and rounds of smoothing turn by turn
HEELBONE = np.array([[-1.6, .2, -1.32], [-1.5, -.35, -2.], [-1.5, .75, -2.], [-1.4, -.5, -2.8], [-1.4, .9, -2.8]]), np.array([.2, .2, -1.9]), .7, 8, 20          # the end of the heel bone beside the ankle and the pad below it, a place within the foot, how far from there the skin lies at least, cm, in how many turns, and rounds of smoothing
TENDON = .12, 7., .15, .2, (8, 2), 6, 1.3, .5, 119.              # the skin runs along the triceps to the point of the elbow (`pointed`): cm of skin over the muscle; how far from the elbow that reaches, cm; how far a piece of the muscle stands out when it lifts the skin in full; from what slant outwards on skin of the trunk goes along;
                                                        # in how many turns it comes up before and after its folds are laid flat; rounds over which a push spreads, and how strongly it is taken; how far the last evening out may move a point, cm; from what angle of the elbow on the arm props the body: there its skin runs smoothly into the trunk as it is
PLEATS = (.45, 1., 5., 30, 1., .2), (.6, 1., 4.5, 14, 1.05, .15, 3.)          # where these folds are laid flat: how far up the upper arm and how many cm above it the middle lies, cm round it, and three numbers as in UNFOLD; the same again at the end, and from how far off the elbow
CAPPED = 1.1, .33, 1.2, 2.3, 9, 6                           # the round point over the end of the ulna: how many cm of the bone belong to it, how far the skin lies above it (a straight elbow has a seventh of it, or it becomes a knob), how sharply it is bent, cm; how far from its axis it reaches, cm; turns; rounds over which a push spreads
HEEL = np.array([-1.5, 0, -.5]), 3.5, 12                 # where the back of the heel lies beside the ankle, how far round about the skin is evened out, cm, and in how many rounds
GIRTH = (.95, 1.05), .1, 5, (1., .92), (2.2, 3.2), (0., .2), .6 # share of its thickness at rest that a leg keeps between two joints (fore, hind), how far beyond the joints that reaches, in how many turns;
                                                        # how much less of that there is where the leg lies folded against itself (fore, hind), up to how far from the bone (fore, hind), cm;
                                                        # how much more there is beside that (fore, hind); how far the bend behind the knee of a sitting animal is bridged
FOLDED = 45, 80                                         # degrees: an elbow folded altogether, and one that is not
SHANK = 1.6, 1.5, .7                                   # cm: least distance of the skin from the shin bone of an animal that sits, at the knee and at the ankle; how much less of that there is on the side of the thigh
ELBOW = 4.2, .4, 1.25, 10, 1.7, .35, .3                 # cm round the point of the elbow where the skin is made round, share of the forearm down which that goes, how thick the round end is; in how many turns the skin is evened out;
                                                        # how thick the round end becomes at the joint, how much thicker it is in a folded elbow, and what share of the evening out is left there
CAP = 8, .25, 70, 130                                    # rounds in which the skin at last comes up over the end of the ulna again, and how much farther than its round end in a bent elbow, cm; degrees: an elbow bent like that, and one that is not
WAIST = -.3, .95, 1.2, 60, .2                              # the forearm of a folded arm: between which parts of its length no waist stays, how strongly it is filled, and in how many rounds small waves are taken out; from where on the inner side of a bent wrist is left alone
WRAP = 5.5, 2.5, 1.2, .35, .5, 25, 100                   # cm from the bones of a raised arm within which its skin is laid anew, and over which that fades; the ball that closes gaps between muscles; skin over the flesh; how far the form is evened out, cm;
                                                        # rounds; rounds over which the way of the skin is evened out: with fewer, points in the armpit jump from arm to trunk between two frames
WEB = .3, 3.5, 1.6, 2.4, 12, 5., 2., 15, .5, 1.2, 3.5, 30, 1., 1.5, .3, .25, .5  # the muscle from the elbow to the chest: how far up the upper arm and how many cm towards the middle it ends, how thick it is at the elbow and at the chest, cm; rounds; cm round the elbow within which it lifts the skin;
                                                        # by how many cm its skin rather goes down than up; rounds over which its lift is evened out; how deep its end lies in the chest where it begins to show, and how much deeper until it is all there, cm; how far beside it the skin is evened out, cm, and in how many rounds; cm round the point of the elbow that stay as they are, and over which that fades; what share of the shrinking is taken back; how much thinner the muscle is in the rounds after that, cm; how far outside the elbow this reaches, cm: the outer side of the arm stays as it is, or the elbow is a knob again
CREASE = 3., 3., 1.5, 30, .3                             # the bend of the elbow of a raised arm: cm in front of the joint, cm round about and cm over which it fades; rounds in which its skin is evened out, what share of the shrinking is taken back. More of it would wipe out the upper arm
ARM = 1.8, 2.4, .3, .2, 10, 3, -.25, .6, 1.2            # the roll of a raised upper arm: how thick it is at the elbow and at the shoulder and how much more in the middle, cm; how far its middle lies on the side to which the elbow bends, cm; rounds; how far a push spreads;
                                                        # how far it stays away from the plane in which its skin meets that of the forearm, cm; how far beyond that plane skin still belongs to the upper arm, and over what length that fades
UNFOLD = 6., 40, 1., .15                                # the bend of a raised arm: cm round it within which folded skin is laid flat, in how many rounds; how far the normals round a point must disagree for that (1: they do not), and over what range
SHOULDER = .35, 2.6, 4., 2.5, 40, .3                    # the front of a raised shoulder: how far down the upper arm and how many cm towards the forearm the middle of the place lies where shoulder and arm run into each other, cm round it, and over which that fades; rounds; what share of the shrinking is taken back
HIGH = 86., 70.                                         # how far the elbow of a raised arm of an upright trunk must be bent for shoulder and upper arm to be laid as one: degrees at which that begins, and at which it is wholly so
ROLLS = (2.1, 3., .3, 2.5, 1.), (1.5, 1.9, .2, 2., 1.2)   # the two rolls of such an arm, from the elbow to the shoulder and from the elbow to the shoulder blade: how thick at the elbow, at the other end and how much more in the middle, cm;
                                                        # how much rather the skin goes to the open side of the roll than away from its axis; how deep below the axis skin still goes along, cm
ROLLED = .55, .8, .6, 14, 6, 12                         # how far up from the shoulder to the end of the blade the second roll goes, and how many cm outwards; how far beyond the plane to the forearm skin belongs to the arm, cm; rounds; how far a push spreads; rounds over which all of it is evened out
NOOK = 2.4, 3.5, 1.5, 60, .3                            # the bend of the elbow after that: cm in front of the joint, cm round about and cm over which it fades; rounds; what share of the shrinking is taken back
RUNS = .3, 1.5, 6.5, 3., 120, .1                        # the same as SHOULDER for such an arm
HELD = -.2, 6., .3, .02, .15                            # the skin in front of its upper arm that `webbed` leaves where it is: from how many cm in front of the axis on; cm round a place that lies this share up the upper arm; from what share of its length on, and over how much that begins
SNUG = .6, .45, 5.8, 3., .45, 14, 6, 12                 # after that the skin is drawn onto the muscles of the arm: what lies between, cm, over the shoulder blade and at the elbow; how far from the bones this reaches, and over what length it fades; down to what share of the forearm;
                                                        # rounds; how far a step spreads; how many points of the muscles next to it a piece of skin looks at
HOLLOW = np.array([-1., 1., -2.5]), 7.5, 120, 60, 3.    # between neck, shoulder and chest the skin spans the hollow: middle of the place, seen from the shoulder joint (towards the head, outwards, towards the back), cm round it; rounds; over how many rings a hollow is measured; what share of it is filled in a round
CROOKED = .3, -1.5, 5., 40                              # the bend of the elbow after that: how far down the upper arm and how many cm towards the back the middle of the place lies where folded skin is laid flat, cm round it; rounds
SAGS = (15., 10.5), (3., 1.8)                          # the belly of a trunk that stands upright: middle and half length of the place where it comes out, along x at rest; how far it comes out there, in front and at the sides, cm
HAMS = 1.6, .45, .9, 14                                 # the thighs of a trunk that stands upright: how far they swell outwards, cm; where between hip and knee most, and over what share of that way it fades; rounds
BELLY = np.array([(3, 0), (8, .4), (12, .9), (22, .9), (30, 0)])          # the same upwards, for the belly between the thighs
FLANK = np.array([(0, 0), (6, 1.5), (11, 2.7), (15, 2.7), (24, 0)])          # along x: cm by which the soft flank gives way to a thigh that is folded up against it, or it would swallow the knee; the corner of the belly beside the groin goes along, or the crease there folds over
CHIN = (44.8, 16.3), 2.5, 30, 1.05, .1, 7.                 # where the chin meets the throat at rest, x and z; cm round it within which folded skin is laid flat, in how many rounds; as in UNFOLD; how far from the middle, or the cheeks grow thin
CORNERS = np.array([(15.5, 4.7, 14.), (32., 4.7, 14.)]), 5., .6, 50, 1.1, .1     # the same where the belly runs into groin and armpit, x, y and z at rest; cm round them; from what share of the trunk on, or elbow and knee would be worn off; rounds and the last two as in UNFOLD
KNEES = dict(back=[(-9, 0), (-5, -.8), (-2, -2.8), (.5, -4.2), (2.5, -2.4), (4.7, -.1), (6, -.1), (8.5, -.9), (10.5, 0)],      # the hind legs of a trunk that stands upright: cm by which the skin comes out behind and in front of the leg and at its sides;
             front=[(-7, 0), (-3.5, -1.2), (-.3, .9), (1.5, .2), (3.5, -.7), (6, -.4), (9, 0)],                     # first the place, cm from the knee down the shank, or, below nothing, up the thigh. Evened out afterwards, less than half of it is left
             side=[(-7, 0), (-3, -.35), (-.3, .45), (2.5, -.5), (5.5, -.2), (9, 0)]), (98, 18), 4                  # from what angle of the knee on, and over how many degrees; rounds
PARTED = 1.8, 1.2, .5, 1., (3.2, 2.4), (2.4, 1.8), .6, .3, (5.2, 1.2), .35, 4       # where the thighs of an upright trunk leave the belly: depth of the groove, how far the thigh swells below it and the belly above it, cm; width of the groove, middle and width of the two swellings;
                                                        # how the groove lies: share of the thigh's forward lean and how much it rises towards the flank; how far in front of the hips and beside the middle it ends in the groin, cm; how much weaker all this is on the outer side, or the outline has a step there; rounds
BUTTOCKS = np.array([1., 4.6, -2.2]), np.array([4.4, 3.9, 6.2]), .65, .6, 20   # the same animal from behind: middle of a buttock seen from between the hips (backwards, outwards, up along it) and its half axes, cm; how much it leans from the trunk towards the thigh; how softly it runs into the skin, cm; rounds
BEHIND = (43., 4.3, 22.), 4., 40, 1.05, .1                 # the same right behind the foot of the ear, where the neck comes up against it as the head turns back
POCKET = .3, 7., 80, 1.08, .1, 12, .3, .3                # behind the knee of an animal that sits, where the flank runs into the thigh: how far from knee to hip its middle lies; four numbers as in CHIN; rounds for the way the skin faces there; from what share of the shank on skin may only be filled, not worn off; how much the whole place is evened out at the end
INWARD = 4.5, 7.5, .5                                    # cm beside the middle where a knee counts as swung in, and where not at all, and how much farther out the skin of the flank then lies than that of the leg
CARRIED = 60, 3., 20, 30, 1.03, (38., 42.)              # the base of the fur follows the bare skin below it: from how many neighbours and how far about its turn is read, cm; rounds in which the way it goes is evened out,
                                                        # for fur bridges what is narrower than it is deep; rounds in which folded skin is laid flat, and up to what agreement of its normals; from where to where along x the throat goes over to its own form (`bowed`)
FURRED = dict(slack=SLACK['fore'], plate=PLATE, taut=1., hock=PITS['hock'], ham=10.2, full=FULL, throat=1., within=2.6, seat=(np.zeros(3), 0.), thigh=(np.zeros(3), np.zeros(3)))
FILM = .45, 8, 6, 2, .12, 32, 3., .6                             # loose skin runs across narrow gaps (`filmed`): width of the cells in which balls are looked for, cm; rounds; how far the skin is drawn tight and a push spreads in each; over what length the nearest balls count together, cm, and how many;
                                                        # a ball that only just fits counts as this much smaller, and it counts in full when it could be larger by the other length, cm: else the film would drop into a gap from one frame to the next when the gap grows wide enough for a ball
FLAP = 1.9, 6., .15, 1., 2., 4.5                        # between knee and flank: radius of the ball, how far about its middle this reaches, cm; how far from knee to hip that lies and how many cm towards the middle; how many cm before the knee and below it nothing is filled
SLIT = .9, 5., np.array([3., 0, 1.]), 1.5, .5           # between an elbow and the ribs: the same two; its middle seen from the elbow; how many cm before the elbow it begins, and how far below it, or the elbow would grow onto the belly
RUMP = np.array([4.5, 3.6, .8]), 4.5, 3., 80             # beside the root of the tail of a trunk that stands upright the skin is evened out: middle of the place, seen from there; how far this reaches and over what length it fades, cm; rounds
HELPED = (1, 2, 2), (2, 3, 3)                           # helper bones of a foreleg: between upper arm and forearm at the elbow, between forearm and hand at the wrist; the last number is the joint in poses.FORE


def helped(w):
    """The shares with those of the helper bones behind them. Where two neighbours a and b share a point as a+b=1, the helper takes 2ab and they keep a*a and b*b."""
    more = np.zeros((len(w), 4), 'f')
    w = w.copy()
    for j in (0, 1):
        for i, (a, b, _) in enumerate(HELPED):
            a, b = 8+5*j+a, 8+5*j+b
            m = w[:, a]+w[:, b]+1e-9
            h = 2*w[:, a]*w[:, b]/m
            more[:, 2*j+i] = h
            w[:, a] -= h/2; w[:, b] -= h/2
    return np.c_[w, more]


def helpers(T):
    out = []
    for j, side in enumerate((1, -1)):
        for a, b, joint in HELPED:
            out.append(halfway(T[8+5*j+a], T[8+5*j+b], P.FORE[joint]*[1, side, 1]))
    return np.array(out)


def blend(w, T, more=None):
    """What every point does: bones and helper bones by their shares, and with `more` those of the digits."""
    T = np.concatenate([T, helpers(T)]+([] if more is None else [more.astype('f')]))
    return (w@T.reshape(len(T), -1).astype('f')).reshape(-1, 3, 4)


def averages(q, n):
    """The matrix that replaces the value of every point by the mean of its neighbours."""
    a, b = q.ravel(), np.roll(q, -1, 1).ravel()
    g = coo_matrix((np.ones(2*len(a), 'f'), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    return diags(1/np.maximum(np.asarray(g.sum(1)).ravel(), 1)).astype('f')@g


def read(v, n, at, up, k=14):
    """The matrix that reads values kept at the points `v` of one net, with normals `n`, at the points `at` of another: the flattest slope through the nearest ones."""
    gap, i = cKDTree(np.hstack([v, .5*n])).query(np.hstack([at, .5*up]), k=k, workers=8)
    w = np.maximum(1-(gap/(gap[:, -1:]*1.001))**2, 0)**2
    a = unit(np.cross(up, np.where(np.abs(up[:, :1]) < .7, [[1., 0, 0]], [[0, 0, 1.]]))); b = np.cross(up, a)
    d = (v[i]-at[:, None])/gap[:, -1:, None]
    X = np.stack([np.ones(d.shape[:2]), np.einsum('ijk,ik->ij', d, a), np.einsum('ijk,ik->ij', d, b)], 2)
    M = np.einsum('ij,ijk,ijl->ikl', w, X, X)+np.diag([0, .02, .02])
    c = w*np.einsum('ik,ijk->ij', np.linalg.inv(M)[:, 0], X)
    return coo_matrix((c.ravel().astype('f'), (np.repeat(np.arange(len(at)), k), i.ravel())), (len(at), len(v))).tocsr()


def plate(x, a, b, c):
    """The nearest point of a triangle, as shares of its corners."""
    u, v, w = b-a, c-a, x-a
    uu, uv, vv, wu, wv = u@u, u@v, v@v, w@u, w@v
    f = uu*vv-uv*uv
    s, t = (vv*wu-uv*wv)/f, (uu*wv-uv*wu)/f
    inner = np.stack([1-s-t, s, t], 1)
    best, low = np.where((inner >= 0).all(1)[:, None], inner, 0), np.where((inner >= 0).all(1), 0, np.inf)
    P3 = np.array([a, b, c])
    for i, j in ((0, 1), (1, 2), (2, 0)):
        d = P3[j]-P3[i]
        k = np.clip((x-P3[i])@d/(d@d), 0, 1)
        far = ((x-P3[i]-k[:, None]*d)**2).sum(1)
        take = far < low
        low = np.where(take, far, low)
        e = np.zeros((len(x), 3)); e[:, i], e[:, j] = 1-k, k
        best = np.where(take[:, None], e, best)
    return best


LOCK = threading.Lock()


class Flesh:
    """Keeps joints round. Weights alone let the inner side of a bent joint collapse; here, on a coarse copy of the skin, small forms are put back on the smoothed pose
    and the skin is held outside the balls that poses.py lays into every leg. What that adds is a smooth field, read back by the fine skin."""
    STEP, TIMES = .45, 26

    def __init__(self, rig):
        self.lean, self.k = rig.skin.lean, SimpleNamespace(**(LEAN if rig.skin.lean else FURRED))
        self.fine, self.laid, self.fat, self.girth, self.films = (rig.v, rig.q), None, None, None, {}
        v, q = mesh.even(self.STEP, self.STEP, self.lean)
        n, _ = mesh.normals(v, q)
        reads = read(rig.v, rig.n, v, n)
        w = np.clip(reads@helped(rig.w), 0, 1)          # read between the points: the value of the nearest one alone shows as waves where a joint is bent far
        self.v, self.q, self.w, self.n = v.astype('f'), q, (w/w.sum(1, keepdims=True)).astype('f'), n
        led = np.clip(reads@rig.led, 0, 1)
        self.led = (led/led.sum(1, keepdims=True)).astype('f')               # with the digits
        self.g = averages(q, len(v))
        self.delta = self.v-self.smooth(self.v, self.TIMES)
        self.much = read(v, n, rig.v, rig.n)
        self.free = 1-self.w[:, 7]                       # the head keeps its form
        self.free *= 1-step((1.6-v[:, 2])/1.)
        self.balls = {k: np.max([rig.skin.leg_fur(P.LEGS[k][0][:, 2], k, np.tile(way, (len(P.LEGS[k][0]), 1))) for way in ([1, 0, 0], [-1, 0, 0], [0, 1, 0])], 0) for k in ('fore', 'hind')}
        self.n_ = n
        self.glove = gloves.fitted(self.v, step(self.w[:, [10, 11, 12, 15, 16, 17]].sum(1)/.6), self.g).astype('f') if self.lean else None
        lift = np.interp(v[:, 0], *BELLY.T)*step(-n[:, 2]/.8)
        self.flank = self.smooth(np.c_[0*lift, -np.interp(v[:, 0], *FLANK.T)*np.clip(v[:, 1]/4, -1, 1)*(1-step((n[:, 2]-.2)/.6)), lift]*self.w[:, :7].sum(1)[:, None], 6)          # the back stays as broad as it is
        self._raised()
        at = v*[1, 0, 1]+np.abs(v)*[0, 1, 0]
        self.slack = []                                  # skin that is pushed together where an upper bone swings towards it
        for k in KINDS:
            side = v[:, 1]*(1 if k[4] == 'L' else -1)
            loose = self.k.slack if k[:4] == 'fore' else SLACK['hind']
            self.slack.append(step((loose[3]-np.linalg.norm(at-loose[:3], axis=1))/3.5)*step((side+.5)/1.5))
        side = np.abs(v[:, 1])
        legs = self.w[:, 18:28].sum(1)
        x, z = v[:, 0], v[:, 2]
        self.sheet = dict(hind=step((z-4.5)/3)*step((side-1.5)/2)*step((x-2)/4)*step((30-x)/8)*np.minimum(self.free*step((.35-self.w[:, 8:18].sum(1))/.3), 1),
                          fore=step((side-2.5)/2)*step((z-6.5)/3)*step((x-20)/6)*step((46-x)/5)*self.free)
        self.pits, point_ = {}, np.linalg.norm(np.c_[v[:, 0], side, v[:, 2]]-(P.FORE[2]+[-2.2, .6, 0]), axis=1)
        for name, (a, c, wide) in {**PITS, 'hock': self.k.hock}.items():
            a, c, x_ = np.array(a), np.array(c), np.c_[v[:, 0], side, v[:, 2]]
            k = np.clip((x_-a)@(c-a)/((c-a)@(c-a)), 0, 1)
            self.pits[name] = step((wide-np.linalg.norm(x_-a-k[:, None]*(c-a), axis=1))/(wide*.6))
        self.pits['crook'] *= step((point_-2.2)/2.4)          # the point of the elbow stays
        self.pits['slope'] *= step(self.free)                 # the head keeps its form
        self.pits = {k: self.evener(x, 180) for k, x in self.pits.items()}
        self.cloth = {}
        for j, s in ((2, 1), (3, -1)):
            leg, out = step(self.w[:, 8+5*j:8+5*j+4].sum(1)/.6), v[:, 1]*s
            place = np.maximum(self.sheet['hind']*step((out-1.)/2), leg*step((v[:, 2]-3.6)/3)*step((out-.3)/1.5))
            self.cloth[j] = leg, out, place, self.evener(place, 44)
        self.over = {}                                   # the muscles of the forelegs under the base of the fur; the bare skin is laid over all of them in laid.py
        for k in () if self.lean else KINDS[:2]:         # the forms of the thighs are kept by what is said above
            y = np.where(k[4] == 'L', 1, -1)*v[:, 1]
            m = muscles.points(rig.rest, k)
            i = np.flatnonzero((y > -.5) & (self.free > .05) & (cKDTree(m).query(v, workers=8)[0] < 3))
            near = cKDTree(m).query(v[i], k=40, distance_upper_bound=3., workers=8)[1]
            self.over[k] = i, near, self.height(v[i], n[i], m, near), step((y[i]+.5)/1.5)*self.free[i]*step((v[i, 2]-1.5)/2.5)*np.maximum(step((y[i]-self.k.within)/1.6), step((10.5-v[i, 2])/1.5))
        body = self.w[:, 28:28+TAILS].sum(1)+self.w[:, :7].sum(1)
        self.root = step((6.5-v[:, 0])/5)*step(body/.5), cKDTree(rig.rest.tail_line).query(v, workers=8)[1]
        self.under, self.cord = None, None
        if not self.lean:
            low = Under(); T = matrices(rig.rest, rig.rest).astype('f'); reads = read(low.flesh.v, low.flesh.n, v, n); skin = reads@low.flesh.shape(rig.rest, T)[0]
            near = cKDTree(v).query(v, k=CARRIED[0], distance_upper_bound=CARRIED[1], workers=8)[1]; near = np.where(near < len(v), near, np.arange(len(v))[:, None])
            self.behind = self.smooth(1-np.clip(self.w[:, 8:18].sum(1)+self.w[:, 46:50].sum(1), 0, 1)[:, None], 10)[:, 0]          # all but the forelegs
            self.loose = 1-step((v[:, 0]-CARRIED[5][0])/(CARRIED[5][1]-CARRIED[5][0]))*step((21-v[:, 2])/3)*(1-np.clip(self.w[:, 8:18].sum(1), 0, 1))
            self.under = low, reads, self.shape(rig.rest, T)[0]-skin, skin[near]-skin[near].mean(1, keepdims=True), near

    def smooth(self, x, times):
        for _ in range(times):
            x = .5*x+.5*(self.g@x)
        return x

    @staticmethod
    def straight(b, k):
        """How far a hand is in line with its forearm: 0 with the sole flat on the ground, 1 raised as in poses.threat."""
        g = b.legs[k]
        d = unit(g.joints[3]-g.joints[2])
        return float(step(np.clip((d@g.frames[3].R[:, 0]-LEVEL)/(1-LEVEL)/.72, 0, 1)))

    @staticmethod
    def lifted(b, k, bent=120, far=(.12, OUT)):
        """How far an arm is raised: 0 as long as the elbow stays beside the ribs or open, more than `bent` degrees."""
        g = b.legs[k]
        out = abs(float(unit(g.joints[2]-g.joints[1])@b.chest.R[:, 1]))
        return float(step(np.clip((out-far[0])/(far[1]-far[0]), 0, 1))*step(np.clip((bent-g.angles['elbow'])/45, 0, 1)))

    def _raised(self):
        """Two places of a raised arm where the skin is laid, in every pose anew, as the smoothest surface that joins its surroundings.
        `web`: from the ribs to the elbow. The upper arm lies within the skin of the chest and the limb leaves the body at the elbow; bones alone pull a cape over the chest,
        open a gap behind the upper arm and turn the bend of the elbow inside out. Trunk, forearm and the point of the elbow stay.
        `heel`: the heel of the hand. On the ground the sole ends behind in an edge at right angles to the forearm; in line with it the weights push that edge into the forearm and the skin folds over.
        The system of equations is the same in every pose, so it is factored once."""
        v = self.v
        y, one = np.abs(v[:, 1]), np.ones(len(v))
        arm = self.w[:, 8:18].sum(1)+self.w[:, 46:50].sum(1)
        point = np.linalg.norm(v*np.c_[one, np.sign(v[:, 1]), one]-(P.FORE[2]+[-2.2, .6, 0]), axis=1)
        L = (diags(one)-self.g).tocsr().astype(float)
        near = ((L != 0).astype(float)+diags(one)).tocsr()

        def surface(free, hold, B):
            k = free > 0
            for _ in range(3):
                k = near@k.astype(float) > 0
            i, rest = np.flatnonzero(k), np.flatnonzero(~k)
            M, out = B[i][:, i], B[i][:, rest]
            keep = diags((1-free[i])**2*20+hold[i])
            solve, share = splu((M.T@M+keep).tocsc()).solve, step(free[i]/.05)[:, None]
            return i, lambda x: (solve(keep@x[i].astype(float)-M.T@(out@x[rest]))-x[i])*share
        self.web = surface(step((v[:, 2]-6.5)/1.5)*step((22-v[:, 2])/3)*step((v[:, 0]-25)/3)*step((44-v[:, 0])/3)*step((y-.6)/1.5)*(self.w[:, 7] < .3), 1e-6+.003*step(1-(point-1.2)/1.8), L)
        self.heel = surface(step((39.2-v[:, 0])/1.6)*step((8-v[:, 2])/1.6)*(arm > .5)*(y > .5), 1e-6*one, (L@L).tocsr())

        crook = np.linalg.norm(np.c_[v[:, 0], y, v[:, 2]]-CROOK, axis=1)
        self.crook = step((4.4-crook)/3.)[:, None]
        self.dewlap = (step((v[:, 0]-39)/6)*step((52-v[:, 0])/6)*step((8-y)/6)*step((20.5-v[:, 2])/3)*step((.35-self.n_[:, 2])/.3)*step((.55-arm)/.4))[:, None]        # loose skin and thick fur under the chin
        self.throat = surface(step((v[:, 0]-33)/4)*step((52.5-v[:, 0])/2.5)*step((20.5-v[:, 2])/3)*step((.55-arm)/.4)*step((.35-self.n_[:, 2])/.3), 1e-6*one, L)

        self.side = (.5*step((v[:, 0]-36)/4)*step((49.5-v[:, 0])/3.5)*step((y-2.5)/2)*step((v[:, 2]-14)/3)*step((.4-arm)/.3))[:, None]        # the side of the neck, behind the jaw
        x, z = v[:, 0], v[:, 2]
        hind = self.w[:, 18:28].sum(1)
        self.rump = surface(step((x+4)/4)*step((11-x)/4)*step((z-18)/3)*step((.4-hind)/.3), 1e-6*one, L)        # the root of the tail of an animal that sits: rump and tail run into each other
        self.ham = surface(step((z-2.2)/2)*step((15.5-z)/3)*step((self.k.ham-x)/2.5)*step((hind-.3)/.4), 1e-6*one, L)        # the hollow of the knee, closed by the folded leg
        self.fold = surface(step((x-7)/3)*step((25-x)/4)*step((z-7)/2.5)*step((21-z)/4)*step((y-.8)/1.5), 1e-6*one, L)        # where the thigh lies against the flank

    @staticmethod
    def bowed(b):
        """How far the head is bent down against the chest: 0 on four feet, 1 upright with the eyes on the enemy."""
        a, c = b.head.R[:, 0], b.chest.R[:, 0]
        return float(step(np.clip((np.degrees(np.arccos(np.clip(a@c, -1, 1)))-BOW[0])/(BOW[1]-BOW[0]), 0, 1)))

    def lay(self, x, left, right, surface):
        if left or right:
            i, form = surface
            x[i] += form(x)*np.where(self.v[i, 1:2] > 0, left, right)
        return x

    def shape(self, b, T, plain=False):
        """The coarse skin in a pose, and the turn of every point."""
        sits, lying = getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0., getattr(b, 'lying', 0.)
        if self.lean and not plain:
            if sits and lying < 1:                       # the round cushion of the fur would bury thigh, knee and shank of a bare animal: its legs follow the bones, and flesh is laid on after that
                legs = copy.copy(b); legs.sits = legs.lying = 0.; legs.squeezed = sits*(1-lying)
                new, turn = self.shape(legs, T, True)
                new = self.fleshed(new, b, sits)
                new = new+(self.shape(b, T, True)[0]-new)*step(lying) if lying else new
            else:
                new, turn = self.shape(b, T, True)
            pressed, new = new, self.limbed(self.armed(new, b), b)
            if sits:
                new = self.shanked(self.bridged(new, 'hock', GIRTH[6]*sits*(1-lying)), b, sits*(1-lying))
            new = self.capped(self.parted(self.kneed(self.sagged(self.unfolded(self.webbed(self.elbowed(new, b), b), b), b), b), b), b); new = self.snug(self.knuckled(self.heeled(self.pointed(self.filmed(new, b), b), b), b), b); new[:, 2] = np.maximum(new[:, 2], .02)
            if sits:
                new = self.spanned(new, b, sits*(1-lying))
            return self.corded(new+(pressed-new)*lying if lying else new, b, turn), turn        # curled up asleep the legs are pressed between trunk and tail, and have no room for their full thickness
        G = blend(self.led, T, digits.bones(b))
        rest = (self.v+self.flank*b.squeezed if getattr(b, 'squeezed', 0.) else self.v)+self.gloved(b, self.v, self.glove)
        p = np.einsum('ijk,ik->ij', G[:, :, :3], rest)+G[:, :, 3]
        U, _, V = np.linalg.svd(G[:, :, :3])
        new = self.smooth(p, self.TIMES)+np.einsum('ijk,ik->ij', U@V, self.delta)
        new = p+(new-p)*self.free[:, None]
        up = [self.lifted(b, k) for k in KINDS[:2]]
        new = self.lay(new, *up, self.web)
        bow = self.k.throat*self.bowed(b)
        if bow:
            new = self.lay(new, bow, bow, self.throat)
            new = new+self.smooth(self.k.full*bow*self.dewlap*unit(-.6*b.head.R[:, 2]-b.chest.R[:, 2]), 10)
        turn = np.degrees(np.arccos(np.clip((np.trace(b.chest.R.T@b.head.R)-1)/2, -1, 1)))
        for _ in range(2 if self.lean and turn > 15 else 0):           # skin and muscle bulge behind the jaw where the head turns to; they do not fold sharply
            new = new+(self.smooth(new, 40)-new)*self.side*float(step(np.clip((turn-15)/40, 0, 1)))
        for j, k in enumerate(KINDS):
            f = b.legs[k].solid[0]
            r = (np.minimum(f.a, f.b)-self.balls[k[:4]])*.97
            on = r > .5
            share = self.w[:, 8+5*j+1:8+5*j+4].sum(1)+(self.w[:, 46+2*j:48+2*j].sum(1) if j < 2 else 0)
            i = np.flatnonzero(share > .05)
            d = new[i][:, None]-f.c[on][None]
            gap = np.linalg.norm(d, axis=2)
            e = gap-r[on][None]
            w = np.exp(-np.clip(e+3, 0, 20)/.35)
            m = e.min(1)
            go = np.einsum('ij,ijk->ik', w, d/gap[..., None])
            go /= np.linalg.norm(go, axis=1)[:, None]+1e-6
            if j < 2 and up[j]:                             # a skin laid through the middle of the arm has no side of its own there: it swells the way it faces
                go = unit(go*(1-up[j])+np.einsum('ijk,ik->ij', (U@V)[i], self.n[i])*up[j])
            push = np.zeros_like(new)
            push[i] = np.maximum(-m, 0)[:, None]*go*step(share[i]/.5)[:, None]
            new = new+self.smooth(push, 3+int(9*up[j]) if j < 2 else 3)            # a raised arm: wider, so that the flesh of the elbow swells and does not fold
        if any(up):                                     # the bend of the elbow fills with flesh instead of folding into a pocket
            much = self.crook*np.where(self.v[:, 1:2] > 0, *up)
            for _ in range(2):
                new = new+(self.smooth(new, 45)-new)*much
        for j, k in enumerate(KINDS):                    # there it slides on over the muscles instead of folding
            g, body = b.legs[k], b.chest if j < 2 else b.pelvis
            to = body.R.T@unit(g.joints[2-(j > 1)]-g.joints[1-(j > 1)])
            rest = P.FORE[2]-P.FORE[1] if j < 2 else P.HIND[1]-P.HIND[0]
            swing = np.degrees(np.arctan2(to[0], -to[2])-np.arctan2(rest[0], -rest[2]))*(-1 if j < 2 else 1)
            much = float(step(np.clip((swing-3)/15, 0, 1)))*(1-(up[j] if j < 2 else 0))
            for _ in range(3 if much else 0):
                new = new+(self.smooth(new, 200 if self.lean else 60)-new)*(much*self.slack[j])[:, None]
        new = self.lay(new, self.straight(b, KINDS[0]), self.straight(b, KINDS[1]), self.heel)
        sits = getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0.       # between the two while an animal sits down
        down = self.seated(new, b, T) if sits else new
        if sits < 1:
            bent = np.degrees(np.arccos(np.clip((np.trace(T[0, :, :3].T@T[28, :, :3])-1)/2, -1, 1)))
            much = float(step(np.clip((bent-BENT[0])/(BENT[1]-BENT[0]), 0, 1)))
            if much:
                new = new+much*(self.drooping(new, b, T)-new)
        new = new+sits*(down-new)
        if not self.lean:
            new = self.muscled(new, b, np.where(self.v[:, 1:2] > 0, *up)*(1-sits))
        folded = sits*(1-getattr(b, 'lying', 0.))
        if folded:
            new = new+(self.taut(new, b)-new)*(self.k.taut*folded)
            new = self.stretched(new, self.sheet['hind']*folded, *SHEET['hind'])
            new = self.bridged(new, 'hock', folded)
            if self.lean:
                new = self.calved(new, b, folded)
        if any(up) and sits < 1:
            arm = np.where(self.v[:, 1] > 0, *up)*(1-sits)
            new = self.stretched(new, self.sheet['fore']*arm, *SHEET['fore'])
            new = self.bridged(new, 'crook', arm[:, None])
            new = self.bridged(new, 'slope', arm[:, None])
        if self.lean:                                    # last of all
            new = self.over_flesh(new, b)
            up = [self.lifted(b, k, 150, (.06, .2))*(1-sits) for k in KINDS[:2]]
            if any(up):                                  # and across the bend of a raised arm once more: the muscles press skin against skin there
                new = self.lay(new, *(WEBBED*u for u in up), self.web)
                new = self.bridged(new, 'crook', np.where(self.v[:, 1:2] > 0, *up))
            if self.fat is None:
                import fat
                self.fat = fat.Fat(self)
            new = self.fat(new, 1-getattr(b, 'lying', 0.))
            new = self.fat.even(self.laid.covered(new))
            new = self.wrapped(new, b)
        elif self.under is not None:
            new = self.carried(new, b, T, sits)
        return new, U@V

    def carried(self, new, b, T, sits):
        """The base of the fur follows the bare skin below it, with its bones, muscles and fat: knees, elbows, thighs and belly show in the fur of an animal that moves. It keeps the distance from the skin that it has in the standing
        animal, which therefore looks as it did. The haunches of one that sits stay the round cushion that they are, and curled up asleep nothing is changed."""
        much = (1-sits*self.behind)*(1-getattr(b, 'lying', 0.))
        if not much.any():
            return new
        rig, reads, off, middle, near = self.under
        with LOCK:                                      # `place` runs in several threads at once, and laid.py keeps the flesh of the last pose
            under = copy.copy(b); under.furred = True; skin = reads@rig.flesh.shape(under, T)[0]
        U, _, V = np.linalg.svd(np.einsum('ijk,ijl->ikl', skin[near]-skin[near].mean(1, keepdims=True), middle)); U[:, :, 2] *= np.sign(np.linalg.det(U@V))[:, None]
        go = self.smooth((much*self.loose)[:, None]*(skin+np.einsum('ijk,ik->ij', U@V, off)-new), CARRIED[2])*self.free[:, None]; new, far = new+go, step(np.linalg.norm(go, axis=1)/.3)
        for _ in range(CARRIED[3]):                     # skin that folds over by that is laid flat again, as in `unfolded`
            agree = np.linalg.norm(self.smooth(mesh.normals(new, self.q)[0], 2), axis=1)
            new = new+(self.smooth(new, 2)-new)*np.minimum(self.smooth((step((CARRIED[4]-agree)/.1)*far)[:, None], 2)*1.5, 1)
        return new

    def wrapped(self, new, b):
        """A raised arm: the skin lies close round the upper arm, which stands clear of the chest, instead of spanning the gaps between arm, forearm and trunk like a cape."""
        flesh = self.laid.last[0]; h = .3
        for j, k in enumerate(KINDS[:2]):
            up = self.lifted(b, k)*(1-getattr(b, 'lying', 0.))          # curled up asleep there is no room for it, as for the thickness of the legs
            if not up:
                continue
            g = b.legs[k].joints; end = g[2]+.55*(g[3]-g[2]); far = np.full(len(new), 99.)
            for a, c in ((g[1], g[2]), (g[2], end)):
                s = np.clip((new-a)@(c-a)/((c-a)@(c-a)), 0, 1); far = np.minimum(far, np.linalg.norm(new-a-s[:, None]*(c-a), axis=1))
            hand = self.w[:, [11+5*j, 12+5*j, 47+2*j]].sum(1); side = self.v[:, 1]*(1-2*j)
            much = up*step((WRAP[0]-far)/WRAP[1])*step((side+.5)/1.5)*(1-step(self.w[:, 7]/.3))*(1-step(hand/.5)); much = self.smooth(much[:, None], 6); i = np.flatnonzero(much[:, 0] > .005)
            corners = np.array([g[1], g[2], end]); low = corners.min(0)-WRAP[0]-3; n = np.ceil((corners.max(0)+WRAP[0]+3-low)/h).astype(int)
            c = np.round((flesh-low)/h).astype(int); c = c[((c >= 0) & (c < n)).all(1)]; on = np.ones(n, bool); on[tuple(c.T)] = False
            ball = WRAP[2]; way = ndimage.distance_transform_edt(on)*h; deep = np.where(way < ball, ball-ndimage.distance_transform_edt(way < ball)*h, way); deep = ndimage.gaussian_filter(deep, WRAP[4]/h)          # 0 on the flesh, its gaps closed as far as a ball does not reach into them
            slope = np.gradient(deep, h); read = lambda f, x: ndimage.map_coordinates(f, ((x-low)/h).T, order=1, mode='nearest'); goal = new.copy()
            for turn in range(WRAP[5]):
                x = goal[i]; d = np.stack([read(f, x) for f in slope], 1); d /= np.maximum(np.linalg.norm(d, axis=1), .3)[:, None]
                goal[i] = x-np.clip(read(deep, x)-WRAP[3], -.3, .3)[:, None]*d
                if turn < WRAP[5]-3:                     # and spreads evenly along it
                    slide = (self.smooth(goal, 2)-goal)[i]; slide -= np.einsum('ij,ij->i', slide, d)[:, None]*d*.8
                    goal[i] += slide
            new = new+self.smooth(much*(goal-new), int(WRAP[6]))
        return new

    def armed(self, new, b):
        """The upper arm of a raised arm is a full roll of its own, all round, up to the plane in which its skin meets that of the forearm. The flesh alone lies so close to the ribs that the skin runs straight on from the back over the arm
        to the chest, and in the bend of the elbow it dives down to the bone: the forearm seems to grow out of the body. The skin only comes out to it, as to the thighs of an animal that sits (`fleshed`)."""
        for j, k in enumerate(KINDS[:2]):
            up = self.lifted(b, k)*(1-getattr(b, 'lying', 0.))
            if not up:
                continue
            g = b.legs[k].joints; d = g[1]-g[2]; u, f = unit(d[None])[0], unit((g[3]-g[2])[None])[0]; bend, side = unit((f-f@u*u)[None])[0], unit((u-f)[None])[0]; was = new
            own = step((self.v[:, 1]*(1-2*j)+.5)/1.5)*(1-step(self.w[:, 7]/.3))*(1-step(self.w[:, [11+5*j, 12+5*j, 47+2*j]].sum(1)/.5))*(1-step(self.w[:, 18:28].sum(1)/.3))
            own *= self.smooth(step(((new-g[2])@side+ARM[7])/ARM[8])[:, None], 2)[:, 0]
            for _ in range(ARM[4]):
                m = np.clip((new-g[2])@d/(d@d), 0, 1); belly = np.sin(np.pi*m); e = new-g[2]-m[:, None]*d-(ARM[3]*belly)[:, None]*bend; r = np.linalg.norm(e, axis=1)+1e-6; go = e/r[:, None]
                room = np.maximum((new-g[2])@side+ARM[6], 0)/np.maximum(-go@side, .05)          # as far as the plane
                new = new+self.smooth((np.minimum(np.maximum(ARM[0]+(ARM[1]-ARM[0])*m+ARM[2]*belly-r, 0), room)*own*.6)[:, None]*go, ARM[5])
            high = self.high(b, k); new = was+(new-was)*up*(1-high)
            if high:
                new = new+self.onearm(was, b, j, k, high, 1)-was
        return new

    def high(self, b, k):
        """How far an arm of an animal that stands upright is raised with the hand up beside the head, so that shoulder and upper arm are laid as one."""
        return float(step(np.clip((HIGH[0]-b.legs[k].angles['elbow'])/(HIGH[0]-HIGH[1]), 0, 1)))*self.lifted(b, k)*self.upright(b)

    def sleeve(self, j):
        """The skin that can lie on an upper arm: that of its own side, without head, forearm and hind legs."""
        return step((self.v[:, 1]*(1-2*j)+.5)/1.5)*(1-step(self.w[:, 7]/.3))*(1-step(self.w[:, [11+5*j, 12+5*j, 47+2*j]].sum(1)/.5))*(1-step(self.w[:, 18:28].sum(1)/.3))

    def onearm(self, new, b, j, k, high, rolls):
        """Upper arm and shoulder of a high raised arm of an upright trunk in one piece. The skin in the bend of the elbow lies on the very axis of the upper arm there: pushed away from the axis, as in `armed`, half of it goes up and half down,
        and a deep gap between them cuts the shoulder off from the arm like a ball. Here skin goes to the open side only, until it lies on the roll: first in front, from the elbow to the shoulder, then behind and outside, from the elbow to the shoulder blade."""
        g = [np.asarray(x, float) for x in b.legs[k].joints]; u, f = unit((g[1]-g[2])[None])[0], unit((g[3]-g[2])[None])[0]; out = (1-2*j)*b.chest.R[:, 1]; side = unit((u-f)[None])[0]; was, mine = new, self.sleeve(j)
        ends = (g[1], f), (g[1]+ROLLED[0]*(g[0]-g[1])+ROLLED[1]*out, out+b.chest.R[:, 2])
        for (end, way), (thin, thick, belly, lean, deep) in zip(ends[:rolls], ROLLS):
            d = end-g[2]; u = unit(d[None])[0]; way = unit((way-way@u*u)[None])[0]; face = step(unit(self.smooth(mesh.normals(new, self.q)[0], 6))@way/.5)
            for _ in range(ROLLED[3]):
                e = new-g[2]; m = e@d/(d@d); on = np.clip(m, 0, 1); e = e-on[:, None]*d; r = thin+(thick-thin)*on+belly*np.sin(np.pi*on); near = (e*e).sum(1)
                go = unit(e+lean*way); far = np.einsum('ij,ij->i', e, go); push = np.where(near < r*r, np.maximum(np.sqrt(np.maximum(far*far-near+r*r, 0))-far, 0), 0)
                own = mine*step(((new-g[2])@side+ROLLED[2])/ARM[8])*np.maximum(step(e@way+deep), face)*np.maximum(step((m-.05)/.25), face*step((m+.05)/.15))
                new = new+self.smooth((np.minimum(push*own, 1.)*.6)[:, None]*go, ROLLED[4])
        return was+high*self.smooth(new-was, ROLLED[5])

    def snug(self, new, b):
        """The skin of a high raised arm lies on its muscles: deltoid, triceps, point of the elbow and the edge of the shoulder blade show. What the steps before leave there is one to two centimetres too thick and buries them,
        so that the arm seems stuck to a round shoulder from outside. The corner between upper arm and forearm stays open: there is no flesh in it."""
        for j, k in enumerate(KINDS[:2]):
            high = self.high(b, k)
            if not high:
                continue
            g = [np.asarray(x, float) for x in b.legs[k].joints]; d, f, C, sign = g[2]-g[1], g[3]-g[2], b.chest.R, 1-2*j; rings = self.laid.m.lay(b); out = unit(rings-rings.mean(2, keepdims=True))
            p, n = (np.concatenate([x.reshape(-1, 3), (x[:, 1:]+x[:, :-1]).reshape(-1, 3)/2]) for x in (rings, out)); i = np.linalg.norm(p-g[1]-d/2, axis=1) < 14; p, n = p[i], n[i]
            bones = cKDTree(np.concatenate([x[0] for m, x in self.laid.s.lay(b).items() if m.endswith('.'+'LR'[j]) and m.startswith(('scapula', 'humerus', 'ulna', 'radius'))])); flesh = cKDTree(p); was = new
            along = lambda a, c: np.linalg.norm(new-a-np.clip((new-a)@(c-a)/((c-a)@(c-a)), 0, 1)[:, None]*(c-a), axis=1); far = np.minimum(np.minimum(along(g[0], g[1])+.5, along(g[1], g[2])), along(g[2], g[2]+SNUG[4]*f)+2)
            mine = (1-step(self.w[:, 7]/.15))*step((self.v[:, 1]*sign+.5)/1.5); neck = step((new-g[1])@C[:, 0]/2)*step((2.5-sign*(new-g[1])@C[:, 1])/2)
            near = self.smooth((step((SNUG[2]-far)/SNUG[3])*mine*step((SNUG[4]+.25-(new-g[2])@f/(f@f))/.25)*(1-neck))[:, None], 4)[:, 0]; i = np.flatnonzero(near > .003); share = np.clip((new[i]-g[1])@d/(d@d), 0, 1); fat = SNUG[0]*(1-share)+SNUG[1]*share
            for _ in range(SNUG[5]):
                x = new[i]; r, m = flesh.query(x, k=SNUG[7]); w = np.exp((r[:, :1]-r)/.25); inside = (np.einsum('ijk,ijk->ij', x[:, None]-p[m], n[m])*w).sum(1)/w.sum(1)
                go = np.zeros(len(new)); go[i] = np.clip(np.minimum(np.where(inside > 0, r[:, 0], inside), bones.query(x)[0])-fat, -.6, .6)*near[i]
                new = new-self.smooth(go[:, None], SNUG[6])*unit(self.smooth(mesh.normals(new, self.q)[0], 3)); new = new+(self.smooth(new, 2)-new)*near[:, None]*.5
            for _ in range(6):
                new = new+(self.smooth(new, 2)-new)*near[:, None]; new = new-(self.smooth(new, 2)-new)*near[:, None]*.5
            place = step((HOLLOW[1]-np.linalg.norm(new-g[1]-C@(HOLLOW[0]*[1, sign, 1]), axis=1))/3)*(1-step(self.w[:, 7]/.3))*step((self.v[:, 1]*sign-.5)/2.5); place = self.smooth(place[:, None], 4)[:, 0]
            for _ in range(HOLLOW[2]):
                n_ = unit(self.smooth(mesh.normals(new, self.q)[0], 4)); go = np.einsum('ij,ij->i', self.smooth(new, HOLLOW[3])-new, n_); new = new+self.smooth((np.clip(go*HOLLOW[4], 0, .5)*place)[:, None], 3)*n_
            new = self.laid_flat(new, step((CROOKED[2]-np.linalg.norm(new-g[1]-CROOKED[0]*d-CROOKED[1]*C[:, 2], axis=1))/2)*(1-step(self.w[:, 7]/.3)), CROOKED[3], 1., .15)
            new = was+high*(new-was)
        return new

    def unfolded(self, new, b):
        """The shoulder of a raised arm runs into the upper arm, and does not sit on it like a ball. Where the skin in the bend of the elbow has folded over, and only there, it is laid flat again;
        evening out the whole bend would take the upper arm away with the fold."""
        for k in KINDS[:2]:
            up = self.lifted(b, k)*(1-getattr(b, 'lying', 0.))
            if not up:
                continue
            g = b.legs[k].joints; d = g[2]-g[1]; bend = g[3]-g[2]; bend = unit((bend-bend@d/(d@d)*d)[None])[0]; high = self.high(b, k)
            for runs, share in ((SHOULDER, up*(1-high)), (RUNS, high)):
                c = g[1]+runs[0]*d+runs[1]*bend; soft = self.smooth(step((runs[2]-np.linalg.norm(new-c, axis=1))/runs[3])[:, None], 4)*(1-step(self.w[:, 7]/.3))[:, None]*share
                for _ in range(runs[4] if share else 0):
                    new = new+(self.smooth(new, 2)-new)*soft; new = new-(self.smooth(new, 2)-new)*soft*runs[5]
            near = step((UNFOLD[0]-np.linalg.norm(new-g[2]-.25*(g[1]-g[2])-.1*(g[3]-g[2]), axis=1))/2.)*(1-step(self.w[:, 7]/.3))*up
            new = self.laid_flat(new, near, UNFOLD[1], *UNFOLD[2:])
        for j, k in enumerate(KINDS[:2]):
            high = self.high(b, k)
            if high:
                new = self.onearm(new, b, j, k, high, 2); g = b.legs[k].joints; c = g[2]+NOOK[0]*unit((unit((g[1]-g[2])[None])+unit((g[3]-g[2])[None])))[0]
                soft = self.smooth(step((NOOK[1]-np.linalg.norm(new-c, axis=1))/NOOK[2])[:, None], 4)*(self.sleeve(j)*high)[:, None]
                for _ in range(NOOK[3]):
                    new = new+(self.smooth(new, 2)-new)*soft; new = new-(self.smooth(new, 2)-new)*soft*NOOK[4]
        sits = (getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0.)*(1-getattr(b, 'lying', 0.))
        if sits and POCKET[2]:
            near = 0.
            for k in KINDS[2:]:
                hip, knee = (np.asarray(x, float) for x in b.legs[k].joints[:2])
                near = np.maximum(near, step((POCKET[1]-np.linalg.norm(new-knee-POCKET[0]*(hip-knee), axis=1))/2.)*sits)
            guard = step((self.w[:, 19]+self.w[:, 24]-POCKET[6])/.3)
            new = self.laid_flat(new, near, *POCKET[2:5], guard)
            new = new+(self.smooth(new, 6)-new)*self.smooth((near*POCKET[7])[:, None], 4); new = self.shanked(new, b, sits)
        chin = step((CHIN[1]-np.hypot(self.v[:, 0]-CHIN[0][0], self.v[:, 2]-CHIN[0][1]-.055*self.v[:, 1]**2))/1.5)*step((CHIN[5]-np.abs(self.v[:, 1]))/2)*step((.4-self.n_[:, 2])/.3)
        pits = step((CORNERS[1]-np.linalg.norm((self.v*[1, 0, 1]+np.abs(self.v)*[0, 1, 0])[:, None]-CORNERS[0], axis=2).min(1))/1.5)*step((self.w[:, :7].sum(1)-CORNERS[2])/.3)*(1-getattr(b, 'lying', 0.))
        nape = step((BEHIND[1]-np.linalg.norm(self.v*[1, 0, 1]+np.abs(self.v)*[0, 1, 0]-BEHIND[0], axis=1))/1.5)
        for near, rounds, most, over in ((chin, *CHIN[2:5]), (pits, *CORNERS[3:]), (nape, *BEHIND[2:])):
            new = self.laid_flat(new, near, rounds, most, over)
        return new

    def laid_flat(self, new, near, rounds, most, over, guard=None):
        """Skin that has folded over is evened out, in `rounds`, where `near` is above nothing: there the normals round a point disagree, from `most` on and altogether by `over` less. Where `guard` is 1 hollows are filled, but nothing is worn off.
        Only this piece of the net is reckoned, with so many rings about it that the result is the same."""
        on = near > 0
        if not on.any():
            return new
        for _ in range(8 if guard is None else 10+POCKET[5]):
            on = on | (self.g@on.astype('f') > 0)
        k = np.flatnonzero(on); at = np.zeros(len(new), int); at[k] = np.arange(len(k)); q, g = at[self.q[on[self.q].all(1)]], self.g[k][:, k]; x, near = new[k], near[k]

        def smooth(x, times):
            for _ in range(times):
                x = .5*x+.5*(g@x)
            return x
        for _ in range(rounds):
            up = smooth(mesh.normals(x, q)[0], 2); agree = np.linalg.norm(up, axis=1); go = smooth(x, 2)-x
            if guard is not None:
                up = smooth(up, POCKET[5]); up = up/(np.linalg.norm(up, axis=1)[:, None]+1e-6); go = go-(np.minimum(np.einsum('ij,ij->i', go, up), 0)*guard[k])[:, None]*up
            x = x+go*np.minimum(smooth((step((most-agree)/over)*near)[:, None], 2)*1.5, 1)
        new = new.astype(x.dtype); new[k] = x
        return new

    @staticmethod
    def upright(b):
        """How far the trunk stands upright on the hind legs, 0 to 1."""
        return float(step(np.clip((b.back[1].R[2, 0]/2+b.back[2].R[2, 0]/2-.35)/.55, 0, 1)))*(1-getattr(b, 'lying', 0.))*(1-(getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0.))

    def sagged(self, new, b):
        """What fills the belly is soft. In a trunk that stands upright it sinks towards the pelvis and comes out in front and at the sides, so that the trunk grows wider from the chest down.
        Without that it is a tube, for on four feet the belly hangs between chest and pelvis and is as deep as the chest. An animal that sits rests its belly on its lap and is left as it is."""
        up = self.upright(b)
        if not up:
            return new
        x, y, z = self.v.T; (at, half), (out, wide) = SAGS; front = step((19-z)/3)
        rise = step(1-np.abs(x-at)/half)*(out*front+wide*(1-front))
        n = self.smooth(mesh.normals(new, self.q)[0], 12); n /= np.linalg.norm(n, axis=1, keepdims=True)
        new = new+self.smooth((rise*(1-step((1-self.w[:, :7].sum(1))/.6))*step((24.5-z)/5)*up)[:, None], 20)*n
        for j, s in ((2, 1), (3, -1)):                   # the thighs carry the whole animal and are as broad as the belly above them
            hip, knee = (np.asarray(p, float) for p in b.legs[KINDS[j]].joints[:2]); d = knee-hip; side = b.pelvis.R[:, 1]*s
            m = (new-hip)@d/(d@d); face = unit(new-hip-m[:, None]*d)@side
            new = new+self.smooth((HAMS[0]*up*step(1-np.abs(m-HAMS[1])/HAMS[2])*step(np.clip(face, 0, 1)/.8)*step((y*s-1.5)/1.5))[:, None], HAMS[3])*side
        tail = self.w[:, 28:28+TAILS].sum(1); root = new[(tail > .3) & (tail < .7)].mean(0)
        for s in (1, -1):
            near = step((RUMP[1]-np.linalg.norm(new-root-RUMP[0]*[1, s, 1], axis=1))/RUMP[2])*up; new = new+(self.smooth(new, RUMP[3])-new)*self.smooth(near[:, None], 6)
        return new

    def kneed(self, new, b):
        """Hind legs that carry the whole animal are stretched: the loose skin behind the knee is drawn in to the muscles, the kneecap stands out in front, and the shank tapers down to the heel.
        Without that the skin runs straight down from the rump to the heel, three centimetres behind the muscles, and the leg is a post."""
        up, go, n = self.upright(b), np.zeros_like(new), None
        for j, s in ((2, 1), (3, -1)):
            g = b.legs[KINDS[j]]; on = up*float(step((g.angles['knee']-KNEES[1][0])/KNEES[1][1]))
            if not on:
                continue
            if n is None:
                n = self.smooth(mesh.normals(new, self.q)[0], 6); n /= np.linalg.norm(n, axis=1, keepdims=True)
            hip, knee, ankle = (np.asarray(p, float) for p in g.joints[:3]); thigh, shank = unit((knee-hip)[None])[0], unit((ankle-knee)[None])[0]
            fore_ = unit((thigh-shank)[None])[0]; out = np.cross(shank, fore_); out = unit(out[None])[0]*np.sign(out[1])*s; e = new-knee
            at = np.where(e@(thigh+shank) < 0, e@thigh, e@shank); way = {k: PchipInterpolator(*np.array(c, float).T)(np.clip(at, c[0][0], c[-1][0])) for k, c in KNEES[0].items()}
            f, o = n@fore_, n@out; mine = step((self.w[:, 8+5*j:13+5*j].sum(1)-.15)/.5)*on
            go += ((way['front']*np.clip(f, 0, 1)**1.5-way['back']*np.clip(-f, 0, 1)**.8)*mine)[:, None]*fore_+(way['side']*o*np.abs(o)*mine)[:, None]*out
        return new if n is None else new+self.smooth(go, KNEES[2])

    def parted(self, new, b):
        """In a trunk that stands upright the thighs stand apart from the belly: a groove runs from the groin up to the flank, the thigh swells below it and the belly hangs over it. Behind, each haunch is round
        from the rump down into the thigh. Without that trunk and legs are one sack with two flat sides, for the skin lies two to three centimetres over the muscles there and bridges every gap between them."""
        up = self.upright(b)
        if not up:
            return new
        depth, thigh, belly, width, low, high, lean, rise, groin, flank, rounds = PARTED; at, axes, tilt, soft, wide = BUTTOCKS
        n = self.smooth(mesh.normals(new, self.q)[0], 12); n /= np.linalg.norm(n, axis=1, keepdims=True); go, ball, D = np.zeros(len(new)), np.zeros_like(new), b.pelvis.R
        hips = [np.asarray(b.legs[k].joints[0], float) for k in KINDS[2:]]; e = new-(hips[0]+hips[1])/2
        free = 1-step((self.w[:, 28:28+TAILS].sum(1)-.1)/.3); body = free*step((.5-self.w[:, 8:18].sum(1))/.5)*step((new[:, 2]-5)/4)          # neither the tail nor the forelegs
        for j, s in ((2, 1), (3, -1)):
            side = D[:, 1]*s; d = unit((np.asarray(b.legs[KINDS[j]].joints[1], float)-hips[j-2])[None])[0]; far = e@side
            h = (e+groin[0]*D[:, 2]-groin[1]*side)@unit((d*[lean, 1, 1]+rise*side)[None])[0]          # how far below the groove, which lies in one plane
            go += (thigh*np.exp(-((h-low[0])/low[1])**2)+belly*np.exp(-((h+high[0])/high[1])**2)-depth*np.exp(-(h/width)**2))*step((.45-n@D[:, 2])/.7)*step((n[:, 2]+.75)/.4)*step((far-.3)/1.2)*(1-flank*step((n@side-.4)/.5))*body
            long = unit(((1-tilt)*D[:, 0]-tilt*d)[None])[0]; back = D[:, 2]-D[:, 0]; back = unit((back-back@long*long)[None])[0]; out = np.cross(long, back); out *= np.sign(out@side)
            M = np.stack([back, out, long]); p = e@M.T-at; k = np.linalg.norm(p/axes, axis=1)+1e-6; push = soft*np.logaddexp(0, np.linalg.norm(p, axis=1)*(1/k-1)/soft)*step(3-k)
            ball += (push*step((np.maximum(n@back, .8*(n@out))+.1)/.5)*step((far-1.5)/1.5)*free)[:, None]*unit(p@M)
        return new+up*(self.smooth(go[:, None]*n, rounds)+self.smooth(ball, wide))

    def webbed(self, new, b):
        """The flat muscle from the point of the elbow to the side of the chest (tensor fasciae antebrachii) and the loose skin on it: without it the elbow of a raised arm hangs below the arm like a knob."""
        bones = self.laid.s.lay(b); trunk = np.flatnonzero(self.w[:, :7].sum(1) > .95); n = mesh.normals(new, self.q)[0]
        start, held = new, 0.
        for j, k in enumerate(KINDS[:2]):
            up = self.lifted(b, k)
            if not up:
                continue
            g = b.legs[k].joints; tip = bones[f'ulna.{"LR"[j]}'][0][self.tips[j]].mean(0); c = tip+unit((g[2]-tip)[None])[0]*(WEB[2]-.05)
            crook = unit((unit((g[1]-g[2])[None])+unit((g[3]-g[2])[None])))[0]; before = new; soft = self.smooth(step((CREASE[1]-np.linalg.norm(new-g[2]-CREASE[0]*crook, axis=1))/CREASE[2])[:, None], 4)*(1-step(self.w[:, 7]/.3))[:, None]
            for _ in range(CREASE[3]):                    # the skin that is gathered in the bend of the elbow lies in a soft crease and not in many small ones
                new = new+(self.smooth(new, 2)-new)*soft; new = new-(self.smooth(new, 2)-new)*soft*CREASE[4]
            new = before+(new-before)*up
            end = g[2]+WEB[0]*(g[1]-g[2])-(1-2*j)*WEB[1]*b.chest.R[:, 1]; a = end-c
            i = trunk[np.argpartition(np.linalg.norm(new[trunk]-end, axis=1), 40)[:40]]; up *= float(step((np.einsum('ij,ij->i', new[i]-end, n[i]).mean()-WEB[8])/WEB[9]))          # an arm held out in front of the chest has nothing there to fasten it to
            if up:
                near = step((WEB[5]-np.linalg.norm(new-g[2], axis=1))/1.5)*(1-step(self.w[:, 7]/.3))*(1-step(self.w[:, [11+5*j, 12+5*j, 47+2*j]].sum(1)/.5))
                down = unit(((crook@a)/(a@a)*a-crook)[None])[0]*WEB[6]; before = was = new
                for _ in range(WEB[4]):
                    m = np.clip((new-c)@a/(a@a), 0, 1); d = new-c-m[:, None]*a; r = np.linalg.norm(d, axis=1)+1e-6
                    new = new+self.smooth((np.maximum(WEB[2]+(WEB[3]-WEB[2])*m-r, 0)*near)[:, None]*unit(d+down), 2)          # rather down than up: a point in the middle of the muscle would else jump from one side to the other
                new = was+self.smooth(new-was, WEB[7])
                tip = step((np.linalg.norm(new-c, axis=1)-WEB[12])/WEB[13])*step((WEB[16]-(1-2*j)*(new-c)@b.chest.R[:, 1])/1.5); soft = self.smooth((near*tip*step((WEB[2]+WEB[10]-r)/WEB[10]))[:, None], 4)*tip[:, None]          # it has no edge against the arm and the chest; the point of the elbow stays as it is
                for _ in range(WEB[11]):
                    new = new+(self.smooth(new, 2)-new)*soft; new = new-(self.smooth(new, 2)-new)*soft*WEB[14]
                    m = np.clip((new-c)@a/(a@a), 0, 1); d = new-c-m[:, None]*a; r = np.linalg.norm(d, axis=1)+1e-6
                    new = new+self.smooth((np.maximum(WEB[2]+(WEB[3]-WEB[2])*m-WEB[15]-r, 0)*near)[:, None]*unit(d+down), 2)
                new = before+(new-before)*up          # all of it in the measure in which the arm is raised: rounds that each start a little would come on at once
            high = self.high(b, k)
            if high:                                  # in front of the axis of the upper arm the skin would be drawn in again, and the shoulder stand there like a ball
                d = g[1]-g[2]; u, f = unit(d[None])[0], unit((g[3]-g[2])[None])[0]; e = start-g[2]
                held = np.maximum(held, high*step((e@unit((f-f@u*u)[None])[0]-HELD[0])/1.)*step((HELD[1]-np.linalg.norm(e-HELD[2]*d, axis=1))/1.5)*step((self.v[:, 1]*(1-2*j)+.5)/1.5)*step((e@d/(d@d)-HELD[3])/HELD[4]))
        return new+(start-new)*self.smooth(held[:, None], 3) if np.any(held) else new

    def over_flesh(self, new, b):
        """The bare skin over bones and muscles (laid.py)."""
        if self.laid is None:
            import laid
            self.laid = laid.Laid(self, *self.fine); rest = self.laid.s.lay(P.standing()); up = [rest[f'ulna.{s}'][0][:, 2] for s in 'LR']; self.tips = [np.flatnonzero(z > z.max()-.35) for z in up]; self.ends = [np.flatnonzero(z > z.max()-CAPPED[0])[::8] for z in up]
        return self.laid(new, b)

    def evener(self, place, times):
        """Many rounds of `smooth` in one step, only where `place` is above nothing: the equations are the same in every pose, so they are factored once."""
        i, rest = np.flatnonzero(place > .003), np.flatnonzero(place <= .003)
        L = (diags(np.ones(len(place)))-self.g).tocsr().astype(float)[i]
        A, out = diags(place[i]*times/2)@L[:, i], (diags(place[i]*times/2)@L[:, rest]).tocsr()
        used = np.unique(out.indices)
        solve, out = splu((diags(np.ones(len(i)))+A).tocsc()).solve, out[:, used]

        def even(x):
            x = x.copy()
            x[i] = solve(x[i].astype(float)-out@x[rest[used]])
            return x
        return even

    def taut(self, new, b, rounds=8):
        """The skin of an animal that sits runs from the loins over the folded leg down to the foot as one sheet: neither the knee nor the shank shows by itself. The sheet is held at its edge
        and drawn tight, but not into what lies under it: the egg of the thigh, and thigh and shank pressed together, a thick plate between hip, knee and ankle."""
        Z, o = P.turn(getattr(b, 'turned', 0.), 'z'), b.pelvis.new*[1, 1, 0]
        for j, s in ((2, 1), (3, -1)):
            leg, side, place, even = self.cloth[j]
            i = np.flatnonzero(place > .01)
            m = np.array([1, s, 1.])
            outer = np.maximum(step((side[i]-3.2)/2.2), 1-leg[i])       # the inner side of the leg lies against the belly
            mid, egg, tip, out, roll = self.thigh(b, j)
            E = P.turn(out, 'z')@P.turn(roll, 'x')@P.turn(tip)
            hip, knee, ankle = b.legs[KINDS[j]].joints[:3]
            first = new
            for _ in range(rounds):
                new = even(new)
                for _ in range(2):
                    x = new[i]
                    t = plate(x, hip, knee, ankle)
                    at = t@np.array([hip, knee, ankle])
                    e = x-at
                    far = np.linalg.norm(e, axis=1)+1e-6
                    e[:, 1] = s*np.clip(e[:, 1]*s, far*(1.3*outer-1), far*(1.2*outer-.2))    # the way out is outwards on the outer side and towards the belly on the inner one, in every pose
                    deep = t@self.k.plate+BULGE*27*t.prod(1)+QUADS*4*t[:, 0]*t[:, 1]-far
                    q = ((x-o)@Z*m-mid)@E
                    k = np.linalg.norm(q/egg, axis=1)+1e-6
                    inside = np.linalg.norm(q, axis=1)*(1/k-1)-6*(1-outer)
                    go = q/egg**2
                    go[:, 1] = np.maximum(go[:, 1], .25*np.linalg.norm(go, axis=1))
                    go = unit(go)@E.T*m@Z.T
                    h = np.exp(np.clip(np.stack([deep, inside])/MELT, -30, 30))
                    both = MELT*np.log(h.sum(0)+1)
                    share = h/(h.sum(0)+1e-9)
                    way = unit(unit(e)*share[0][:, None]+go*share[1][:, None])
                    new = new.copy()
                    new[i] += (np.maximum(both-.12-.69*(MELT-.9), 0)*place[i])[:, None]*way
        new[:, 2] = np.maximum(new[:, 2], np.minimum(first[:, 2], .1))
        return new

    def bridged(self, new, name, much):
        """Where two parts of a limb are folded against each other the skin runs across the bend instead of down into it."""
        return new+(self.pits[name](new)-new)*much

    def stretched(self, new, place, times, rounds):
        """Loose skin lies over the muscles like a cloth: it follows what stands out and runs straight across the hollows between. So the hollows are filled and nothing is taken away."""
        for _ in range(rounds):
            even = self.smooth(new, times)
            n = mesh.normals(self.smooth(new, 30), self.q)[0]
            out = ((even-new)*n).sum(1)
            out = .06*np.logaddexp(0, out/.06)-.06*np.log(2)          # only outwards, without a sudden start
            push = np.maximum(out, 0)[:, None]*n+.5*((even-new)-((even-new)*n).sum(1)[:, None]*n)
            new = new+push*place[:, None]
            new[:, 2] = np.maximum(new[:, 2], np.minimum(self.v[:, 2]*0+.03, new[:, 2]-push[:, 2]*place))
        return new

    def muscled(self, new, b, up):
        """The muscles keep their volume: a shorter one is thicker. Every piece of skin looks only at the parts of the muscles that lie under it at rest; where one of these
        comes nearer than it lies at rest, or than COVER, the skin gives way. It gives way along the direction the form faces
        without its folds, looked up once: inside a fold the direction flips from one frame to the next and the skin would jump. `up`: a raised arm needs the closer form."""
        held = 1-getattr(b, 'lying', 0.)                 # an arm under a lying animal is pressed flat and out of sight
        if not held:
            return new
        flesh = {k: muscles.points(b, k) for k in self.over}
        n = mesh.normals(self.smooth(new, 80), self.q)[0]
        if up.any():
            n = n*(1-up)+mesh.normals(self.smooth(new, 16), self.q)[0]*up
        n = unit(self.smooth(n, 8))
        for _ in range(4):
            push = np.zeros_like(new)
            for k, (i, near, h, share) in self.over.items():
                more = np.clip(self.height(new[i], n[i], flesh[k], near)-np.maximum(h, -COVER), 0, 1.5)
                more = more**2/(more+.1)
                push[i] += (more*share)[:, None]*n[i]
            push = self.smooth(push, 20)*1.5*held
            push[:, 2] = np.maximum(push[:, 2], np.minimum(.02-new[:, 2], 0))          # not into the ground
            new = new+push
        return new

    @staticmethod
    def height(v, n, m, near):
        """How far the muscles stand up over every piece of skin; what lies off to the side counts less."""
        d = np.vstack([m, [[np.inf]*3]])[near]-v[:, None]
        up = np.einsum('ijk,ik->ij', d, n)
        with np.errstate(invalid='ignore'):
            up = np.where(np.isfinite(up), up-.8*((d**2).sum(2)-up**2), -9.)
        top = up.max(1, keepdims=True)
        return top[:, 0]+SOFT*np.log(np.exp((up-top)/SOFT).sum(1))-SOFT*np.log(3)          # the highest few together, so that nothing jumps when another one takes over

    def rooted(self, new, b, T):
        """The root of the tail goes with the tail whole. On four feet its skin goes half with the pelvis, half with the tail; where the tail is bent sharply that squeezes it flat."""
        at = np.linspace(0, b.way[-1]*.97, TAILS)
        way = b.way[self.root[1]]
        k = np.clip(np.searchsorted(at, way)-1, 0, TAILS-2)
        f = np.clip((way-at[k])/(at[k+1]-at[k]), 0, 1)[:, None, None]
        M = T[28+k]*(1-f)+T[29+k]*f
        whole = np.einsum('ijk,ik->ij', M[:, :, :3], self.v)+M[:, :, 3]
        return new+(whole-new)*self.root[0][:, None]

    def tube(self, b, first=0., wider=2.1):
        """Points along the tail from `first` on and how thick its skin is there; by `wider` it widens into the rump."""
        s = np.arange(first, b.way[-1]-4.5, .6)
        line = np.stack([np.interp(s, b.way, b.tail_line[:, k]) for k in range(3)], 1)
        fur = S.tail_fur(s) if self.lean else TAILFUR
        return line, np.interp(s, P.A.TAIL[:, 0], P.A.TAIL[:, 1])-fur+wider*np.exp(-(s/9)**2)

    def corded(self, new, b, turn):
        """The bare tail keeps its thickness. It is a thin cord: evening out the skin between its many bones, as all of the body has it, would shrink it to a thread wherever it bends."""
        if self.cord is None:
            rest = P.standing(); s = np.arange(0, rest.way[-1], .05); line = np.stack([np.interp(s, rest.way, rest.tail_line[:, k]) for k in range(3)], 1); v = self.v.astype(float); k = cKDTree(line).query(v, workers=8)[1]
            on = step((s[k]-CORD[0])/(CORD[1]-CORD[0]))*step(self.w[:, 28:28+TAILS].sum(1)/.6); i = np.flatnonzero(on > .01); ahead = unit(np.gradient(line, axis=0))[k[i]]; off = v[i]-line[k[i]]; self.cord = i, s[k[i]], on[i], off, np.einsum('ij,ij->i', off, ahead)
        i, s, on, off, along = self.cord; at = lambda s: np.stack([np.interp(s, b.way, b.tail_line[:, k]) for k in range(3)], 1)
        ahead = unit(at(s+.6)-at(s-.6)); e = np.einsum('ijk,ik->ij', turn[i], off); e -= np.einsum('ij,ij->i', e, ahead)[:, None]*ahead; thick = np.sqrt(np.maximum((off**2).sum(1)-along**2, 0))
        new[i] += on[:, None]*(at(s)+unit(e)*thick[:, None]+ahead*along[:, None]-new[i]); return new

    def drooping(self, new, b, T):
        """The rump of an animal that stands upright, with the tail bent down from it."""
        new = new+.5*(self.rooted(new, b, T)-new)
        line, thick = self.tube(b, 3., .5)
        share = self.w[:, 28:28+TAILS].sum(1)+self.w[:, :7].sum(1)*step((6-self.v[:, 0])/6)
        i = np.flatnonzero(share > .02)
        e = new[i][:, None]-line[None]
        gap = np.linalg.norm(e, axis=2)+1e-6
        k = (gap-thick).argmin(1); r = np.arange(len(i))
        push = np.zeros_like(new)
        push[i] = (np.maximum(-(gap-thick)[r, k], 0)*step(share[i]/.5))[:, None]*e[r, k]/gap[r, k][:, None]
        new = new+self.smooth(push, 6)
        return new+(self.smooth(new, 40)-new)*(step((7-self.v[:, 0])/5)*step((self.v[:, 0]+12)/6)*step(share/.5))[:, None]

    def seated(self, new, b, T):
        """The rump of an animal that sits. The bones alone end in a point there and the root of the tail, bent by eighty degrees, is squeezed flat; in life the flesh of the haunches spreads into
        one round cushion and the tail leaves from under it in its full width. `b.seat` is that cushion: middle and three half axes, in the world,
        how high it runs out into the loins above its middle, and how far it leans forwards on the way there. `b.turned`: degrees by which rump and thighs point to the animal's left
        when it lies curled up; cushion and thighs are given as if it were 0."""
        c, half, rise, lean = b.seat
        half, rise = half-self.k.seat[0], rise-self.k.seat[1]
        w = self.w
        Z, o = P.turn(getattr(b, 'turned', 0.), 'z'), b.pelvis.new*[1, 1, 0]
        new = (self.rooted(new, b, T)-o)@Z
        share = w[:, 28:28+TAILS].sum(1)+w[:, :7].sum(1)*step((29-self.v[:, 0])/14)
        for j in (2, 3):                                 # the thigh as far as it lies against the body
            share = share+w[:, 8+5*j]*step((self.v[:, 2]-13)/5)
        i = np.flatnonzero(share > .02)
        line, thick = self.tube(b)
        line, thick[0] = (line-o)@Z, .1
        for turn_ in range(3):
            x = new[i]
            d = x-c; high = np.maximum(d[:, 2], 0)
            d = d-np.c_[lean*(high/rise)**2, 0*high, 0*high]
            half_ = np.where(d[:, 2:] > 0, half*[1, 1, 0]+[0, 0, rise], half)
            m = np.linalg.norm(d/half_, axis=1)+1e-6
            ball = np.linalg.norm(d, axis=1)*(1-1/m)     # below 0 inside
            up = unit(d/half_**2)
            e = x[:, None]-line[None]
            gap = np.linalg.norm(e, axis=2)+1e-6
            k = (gap-thick).argmin(1); r = np.arange(len(i))
            tube = (gap-thick)[r, k]; out = e[r, k]/gap[r, k][:, None]
            t = step((ball-tube)/1.6+.5)[:, None]        # which of the two is nearer to its surface
            soft = .7*(1-t[:, 0])+.15                    # into the back and the flanks it runs out softly
            deep = soft*np.log1p(np.exp(np.clip(-np.minimum(ball, tube)/soft, -30, 30)))
            deep = np.maximum(deep-soft*np.log(2)*(turn_ > 0), 0)
            push = np.zeros_like(new)
            push[i] = (deep*step(share[i]/.5))[:, None]*unit(up*(1-t)+out*t)
            new = new+self.smooth(push, 6)
        new = self.haunches(new, b)
        even = self.smooth(new, 14)-new                  # and has no dents where it was pushed out
        new = new+even*(step((13-self.v[:, 0])/4)*step(share/.5))[:, None]
        even = self.smooth(new, 45)-new                  # least of all behind the root of the tail
        new = new+even*(step((3-self.v[:, 0])/4)*step((self.v[:, 0]+13)/6)*step(share/.5))[:, None]
        fore = w[:, 8:18].sum(1)+w[:, 46:50].sum(1)
        x, z = self.v[:, 0], self.v[:, 2]
        flank = step((x-7)/6)*step((33-x)/8)*step((z-13)/5)*step((.3-fore)/.25)                 # the loins and flanks, where cushion and thighs run out
        corner = step((x+6)/5)*step((6-x)/5)*step((z-15)/4)                                    # above the root of the tail
        edge = sum(4*np.clip(a*(1-a), 0, .25) for a in (w[:, 18:20].sum(1), w[:, 23:25].sum(1)))*step((z-8)/3)       # where a thigh joins the body
        curl = getattr(b, 'lying', 0.)*step((x-6)/6)*step((40-x)/6)*step((.3-fore)/.25)*step(w[:, :7].sum(1)/.7)      # where the spine is bent sideways the inner flank would lie in pleats
        nape = getattr(b, 'lying', 0.)*step((x-30)/6)*step((52-x)/5)*step((z-15)/5)*step((.3-fore)/.25)      # the back runs on into the head without a notch
        for place, times in ((flank, 160), (corner, 60), (np.minimum(edge*1.5, 1), 25), (curl, 110), (nape, 160)):
            soft = self.smooth((place*(self.free > .5))[:, None], 24 if times > 100 else 8)*step(self.free/.8)[:, None]        # runs out softly, or its edge shows as a ridge
            new = new+(self.smooth(new, times)-new)*soft
        if getattr(b, 'lying', 0.) < 1:                  # that has pressed the knee flat again
            new = new+(self.haunches(new, b, (1, 2, 3, 4), 14)-new)*(1-getattr(b, 'lying', 0.))
        if getattr(b, 'lying', 0.):                      # the thick coat of the nape fills the dip between back and head
            y, (a, e, over) = self.v[:, 1], NAPE
            at = np.linspace(a, e, 20)
            top = np.exp(-(y/2.5)**2)*step((z-23)/3)*(self.free > .5)
            near = np.exp(-((x[:, None]-at)/1.3)**2)*top[:, None]
            ridge = (near*new[:, 2:]).sum(0)/near.sum(0)
            u = np.linspace(0, 1, 20)
            lack = ridge[0]+(ridge[-1]-ridge[0])*u+over*np.sin(np.pi*u)-ridge
            lift = np.interp(x, at, .5*np.logaddexp(0, lack/.5)*step(u/.2)*step((1-u)/.12))*step((z-15)/10)*(self.free > .5)
            new[:, 2] += b.lying*self.smooth(lift[:, None], 25)[:, 0]*step(self.free/.8)
        for i, form in (self.ham, self.fold, self.rump):
            new[i] += form(new)
        low = GROUND+.25*np.log1p(np.exp((new[:, 2]-GROUND)/.25))        # it lies flat on the ground
        on = np.maximum(step(share/.4), getattr(b, 'lying', 0.)*(self.free > .5))
        new[:, 2] += (low-new[:, 2])*on
        return new@Z.T+o

    def thigh(self, b, j):
        """The egg of a thigh of an animal that sits, as `b.thighs` gives it (see `haunches`), for this skin."""
        c, half, *more = b.thighs[j-2] if len(b.thighs) == 2 else (*b.thighs, 0., 0.)
        c, half = c-self.k.thigh[0], half-self.k.thigh[1]
        return c, half, *more

    def calved(self, new, b, much):
        """The shank of an animal that sits. Haunch, belly and the hollow of the knee are laid over the folded leg one after the other, and each presses the shank a little flatter from both sides,
        until it is a strap; bone and calf cannot be pressed flat, so here it gets back the breadth it has when the animal stands."""
        stand, new = P.standing(), new.copy()
        for j, s in ((2, 1), (3, -1)):
            frame = []
            for g in (stand.legs[KINDS[j]].joints, b.legs[KINDS[j]].joints):
                d = unit(g[2]-g[1]); side = unit(np.cross(d, unit(np.cross([0, 1., 0], d))))
                frame.append((g[1], d, side*np.sign(side[1]+1e-9), np.linalg.norm(g[2]-g[1])))
            (o, d, side, long), (o_, _, side_, _) = frame
            t = (self.v-o)@d/long
            off = self.v-o-(t*long)[:, None]*d
            on = step((t-.12)/.25)*step((1.-t)/.2)*step((3.9-np.linalg.norm(off, axis=1))/.8)*(self.v[:, 1]*s > 0)*step((self.w[:, 8+5*j+2]-.1)/.4)
            i = np.flatnonzero(on > .02)
            near = on[i]*np.exp(-((t[i, None]-t[i])/.08)**2)+1e-9
            near /= near.sum(1)[:, None]
            was, now = off[i]@side, (new[i]-o_)@side_
            was, now = was-near@was, now-near@now                              # counted from the middle of the shank at that height
            thin = np.sqrt((near@now**2)/(near@was**2+1e-6))
            push = np.zeros_like(new)
            push[i] = (now*(np.clip(1/(thin+.05), 1, 2.6)-1)*on[i]*much)[:, None]*side_
            new = new+self.smooth(push, 1)
        return new

    def fleshed(self, new, b, much):
        """Thighs and rump of a bare animal that sits, on skin that has followed the bones: each thigh is a roll that grows thicker from the knee to the hip, and the rump a cushion pressed flat on the ground. The skin only
        comes out to them, so knee and shank stay as they are."""
        w = self.w; trunk = w[:, :7].sum(1)+w[:, 28:28+TAILS].sum(1)
        Z, o = P.turn(getattr(b, 'turned', 0.), 'z'), b.pelvis.new*[1, 1, 0]; new, bare = (new-o)@Z, new
        for _ in range(HAUNCH[4]):
            d = new-b.seat[0]; half = b.seat[1]*HAUNCH[2]; m = np.linalg.norm(d/half, axis=1)+1e-6
            far, way = [np.linalg.norm(d, axis=1)*(1-1/m)], [unit(d/half**2)]
            share = [step((trunk+w[:, 18]+w[:, 23])*step((26-self.v[:, 0])/12)*step((13-new[:, 2])/5))]
            for j, s in ((2, 1), (3, -1)):
                hip, knee = ((np.asarray(x, float)-o)@Z for x in b.legs[KINDS[j]].joints[:2]); d = hip-knee
                m = np.clip((new-knee)@d/(d@d), 0, 1); e = new-knee-m[:, None]*d; r = np.linalg.norm(e, axis=1)+1e-6
                into = 1-step((knee[1]*s-INWARD[0])/(INWARD[1]-INWARD[0]))      # a knee that swings in before the belly: the loose skin of the flank lies over it
                far.append(r-(HAUNCH[0]+(HAUNCH[1]-HAUNCH[0])*m**HAUNCH[6]+INWARD[2]*into*trunk)); way.append(e/r[:, None])
                share.append(step((w[:, 8+5*j]+w[:, 9+5*j]+(.6+.4*into)*trunk-.25)/.5)*step((new[:, 1]*s-np.clip(knee[1]*s-4, -1, 2))/2))
            far = np.array(far)+9*(1-np.array(share)); k = np.exp(-far/HAUNCH[3]); deep = HAUNCH[3]*np.log(k.sum(0)+1e-12); way = unit((k[:, :, None]*np.array(way)).sum(0)+1e-9)
            new = new+self.smooth((.6*np.maximum(deep, 0))[:, None]*way, 5)
            new[:, 2] = np.maximum(new[:, 2], .5*GROUND)
        new = self.bridged(new, 'hock', 1)
        for j in (2, 3):                                                 # the heel of a foot that is bent up this far is one round corner
            at = (np.asarray(b.legs[KINDS[j]].joints[2], float)-o)@Z+HEEL[0]; heel = step((HEEL[1]-np.linalg.norm(new-at, axis=1))/1.5)*step((w[:, 10+5*j]+w[:, 11+5*j]-.3)/.4)
            new = new+(self.smooth(new, HEEL[2])-new)*heel[:, None]
        near = step((14-np.linalg.norm(new-[3, 0, 9], axis=1))/4)*step((trunk+w[:, 18]+w[:, 23]+.3*(w[:, 19]+w[:, 24]))/.6)
        new = new+(self.smooth(new, HAUNCH[5])-new)*self.smooth(near[:, None], 6)
        new[:, 2] = np.maximum(new[:, 2], .5*GROUND)
        return bare+(new@Z.T+o-bare)*much

    def limbed(self, new, b):
        """Legs keep the thickness they have in the standing animal: bent far, the skin between two joints would shrink to a stalk. Flesh that is pressed flat on one side stands out on the others."""
        if self.girth is None:
            v, rest, self.girth = self.v.astype(float), P.standing(), []
            for j, k in enumerate(KINDS):
                g, own = rest.legs[k].joints, self.w[:, 8+5*j:13+5*j].sum(1)+(self.w[:, 46+2*j:48+2*j].sum(1) if j < 2 else 0); at = (1, 2, 3) if j < 2 else (0, 1, 2); off = []
                for m, n in zip(at, at[1:]):
                    d = g[n]-g[m]; s = (v-g[m])@d/(d@d); off.append((s, np.linalg.norm(v-g[m]-np.clip(s, 0, 1)[:, None]*d, axis=1)))
                for a, (m, n) in enumerate(zip(at, at[1:])):
                    if j > 1 and a == 0:                  # the thigh has flesh of its own
                        continue
                    s, r = off[a]; on = step((own-.5)/.4)*step((off[1-a][1]-r+1.5)/1.5)*step((s+GIRTH[1])/.2)*step(((GIRTH[1] if a == 0 or j > 1 else 0)+1-s)/.2)*step((GIRTH[4][j > 1]+1-r)/.6)*self.free
                    i = np.flatnonzero(on > .02); self.girth.append((k, m, n, at[0] if a else at[2], i, np.minimum(r[i], GIRTH[4][j > 1]), on[i], step((np.clip(s[i] if a else 1-s[i], 0, 1)-.3)/.3)))
        for _ in range(GIRTH[2]):
            push = np.zeros_like(new)
            for k, m, n, o, i, r, on, away in self.girth:
                g = b.legs[k].joints; d = g[n]-g[m]; e = new[i]-g[m]; e -= np.clip(e@d/(d@d), 0, 1)[:, None]*d; far = np.linalg.norm(e, axis=1)+1e-6
                u = d/np.linalg.norm(d); to = unit((g[o]-g[m if o < m else n])[None])[0]; bent = step((to@u*(1 if o < m else -1)+.3)/.8); to = unit((to-to@u*u)[None])[0]
                at = e@to/far; on = on*(1-GIRTH[3][k in KINDS[2:]]*bent*step((at+.2)/.7)); r = r*(1+GIRTH[5][k in KINDS[2:]]*bent*np.clip(1-at**2, 0, 1))              # less on the side where it lies against the next part of a folded leg, more beside that
                if k in KINDS[:2]:                       # nor close to an elbow that is folded altogether
                    open_ = float(step((b.legs[k].angles['elbow']-FOLDED[0])/(FOLDED[1]-FOLDED[0]))); on = on*(open_+(1-open_)*away)*(self.creased(new[i], g) if n == 3 else 1)
                push[i] += (np.clip(GIRTH[0][k in KINDS[2:]]*r-far, 0, 1.5)*on/far)[:, None]*e
            new = new+self.smooth(push, 6)*.7; new[:, 2] = np.maximum(new[:, 2], .02)
        return new

    @staticmethod
    def creased(p, g):
        """0 on the side of the wrist to which the hand is bent, 1 elsewhere: skin that is pushed out there would hang over the crease as a lip."""
        d = g[3]-g[2]; u = d/np.linalg.norm(d); over = unit((g[4]-g[3])[None])[0]; over = over-over@u*u
        e = p-g[2]; s = e@d/(d@d); e = e-(e@u)[:, None]*u
        return 1-step((s-WAIST[4])/.3)*step(2*(e@over)/(np.linalg.norm(e, axis=1)+1e-6))

    def shanked(self, new, b, much):
        """The shank of an animal that sits does not become thinner than this towards the ankle."""
        for _ in range(4):
            push = np.zeros_like(new)
            for k, m, n, o, i, _, on, _ in self.girth:
                if k in KINDS[2:]:
                    g = b.legs[k].joints; d = g[n]-g[m]; e = new[i]-g[m]; s = np.clip(e@d/(d@d), 0, 1); e -= s[:, None]*d; far = np.linalg.norm(e, axis=1)+1e-6
                    u = d/np.linalg.norm(d); to = g[o]-g[m]; to = unit((to-to@u*u)[None])[0]; on = on*(1-SHANK[2]*step((e@to/far+.2)/.7))        # there it would be pushed into the thigh
                    push[i] += (np.clip(SHANK[0]+(SHANK[1]-SHANK[0])*s-far, 0, 1)*on*much/far)[:, None]*e
            new = new+self.smooth(push, 3)
        return new

    @staticmethod
    def thick(b, j):
        """Radius of the round point of an elbow, and how far the elbow is folded for it, 0 to 1."""
        round_ = 1-float(step((b.legs[KINDS[j]].angles['elbow']-CAP[2])/(CAP[3]-CAP[2])))
        return ELBOW[2]+round_*ELBOW[5], round_

    def capped(self, new, b):
        """What lays the skin over the arm draws it in over the end of the ulna: here it comes back up over it."""
        bones = self.laid.s.lay(b)
        for j, side in enumerate('LR'):
            tip = bones[f'ulna.{side}'][0][self.tips[j]].mean(0); g = b.legs[KINDS[j]].joints; thick, round_ = self.thick(b, j); c = tip+unit((g[2]-tip)[None])[0]*(thick-.05)
            near = step((ELBOW[0]-np.linalg.norm(new-tip, axis=1))/1.5)*step((self.w[:, 8+5*j:13+5*j].sum(1)+self.w[:, 46+2*j:48+2*j].sum(1)-.3)/.3)
            for _ in range(CAP[0]):
                d = new-c; r = np.linalg.norm(d, axis=1)+1e-6
                new = new+self.smooth((np.maximum(thick+CAP[1]*round_-r, 0)*near/r)[:, None]*d, 1)
        return new

    def pointed(self, new, b):
        """The skin of the elbow runs slanting from the trunk along the triceps to the end of the ulna, and lies over both. Before this it sank in between arm and trunk, and the elbow was a square block with the bone standing out of it.
        An arm that is raised has the flat muscle of `webbed` there, and a straight one that props the body runs smoothly into the trunk: of these only the point is laid over its bone."""
        held, bones, rings = 1-getattr(b, 'lying', 0.), self.laid.s.lay(b), self.laid.m.lay(b); hull = self.laid.hull
        if held <= 0:
            return new
        for j, side in enumerate('LR'):
            g = b.legs[KINDS[j]].joints; s = 1-2*j; end = bones[f'ulna.{side}'][0][self.ends[j]]; c = g[2]+.25*(end.mean(0)-g[2]); out = s*b.chest.R[:, 1]
            mine = step((self.v[:, 1]*s+.3)/.6)*(1-step(self.w[:, [11+5*j, 12+5*j]].sum(1)/.5))*(1-step(self.w[:, 7]/.3))*held; arm = step((self.w[:, 8+5*j:12+5*j].sum(1)+self.w[:, 46+2*j:48+2*j].sum(1)-.3)/.3)
            u, w = g[1]-g[2], g[3]-g[2]; bent = np.degrees(np.arccos(u@w/np.linalg.norm(u)/np.linalg.norm(w))); down = (1-min(1., 2.2*float(self.lifted(b, KINDS[j]))))*(1-step((bent-TENDON[8])/10))
            if down:
                line = np.concatenate([rings[k] for k, n in enumerate(self.laid.m.names) if n[0].startswith('triceps') and n[2] == side]); at = line.mean(1); i = np.linalg.norm(at-g[2], axis=1) < TENDON[1]; line, at = line[i], at[i]
                thick = np.maximum(np.linalg.norm(line-at[:, None], axis=2).min(1)+TENDON[0], .3); x = line.reshape(-1, 3); hull.set(new); bare = np.where(hull.outside(x), cKDTree(new).query(x)[0], 0).reshape(len(at), -1).max(1); bare = step(bare/TENDON[2])*down
                for turn, times in enumerate(TENDON[4]):
                    for _ in range(times):
                        e = new-c; d = np.linalg.norm(e, axis=1)+1e-6; i = np.flatnonzero((mine > 0) & (d < TENDON[1]+2)); w = e[i]/d[i, None]; t = w@(at-c).T; q = thick**2-((at-c)**2).sum(1)+t**2
                        far = (np.where((t > 0) & (q > 0), t+np.sqrt(np.maximum(q, 0)), 0)-(TENDON[1]+2)*(1-bare)).max(1); push = np.zeros_like(new)          # seen from within the elbow: where the muscle ends
                        push[i] = (np.clip(far-d[i], 0, 1)*mine[i]*step((TENDON[1]-d[i])/3.5)*np.maximum(arm[i], step((w@out-TENDON[3])/.4)))[:, None]*w; new = new+self.smooth(push, TENDON[5])*TENDON[6]
                    if not turn:
                        up, above, reach, *flat = PLEATS[0]; near = step((reach-np.linalg.norm(new-g[2]-up*(g[1]-g[2])-[0, 0, above], axis=1))/2)*mine*down; new = self.laid_flat(new, near, *flat)
            way = end[np.argsort(-((end-c)@(end.mean(0)-c)))[:max(len(end)//3, 3)]].mean(0)-c; way /= np.linalg.norm(way); far = ((end-c)@way).max()+CAPPED[1]*(1-.85*step((bent-85)/45))
            for _ in range(CAPPED[4]):                   # few points of the skin lie there when the elbow is bent: they come up along the bone, and as far as the smooth skin between them needs it
                e = self.smooth(new, 1)-c; h = e@way; off = np.linalg.norm(e-h[:, None]*way, axis=1)
                new = new+self.smooth((np.clip(far-off**2/(2*CAPPED[2])-h, 0, 1)*step(h/.6)*step((CAPPED[3]-off)/.8)*mine*arm)[:, None]*way, CAPPED[5])*1.6
            if down:
                up, above, reach, *flat, clear = PLEATS[1]; near = step((reach-np.linalg.norm(new-g[2]-up*(g[1]-g[2])-[0, 0, above], axis=1))/2)*step((np.linalg.norm(new-g[2], axis=1)-clear)/1.5)*mine*down; go = self.laid_flat(new, near, *flat)-new; new = new+go*np.minimum(1, TENDON[7]/(np.linalg.norm(go, axis=1)+1e-6))[:, None]
        return new

    def heeled(self, new, b):
        """The skin of the heel lies round the heel bone and the pad below it: what rounds off a foot that is bent up far draws it in over them."""
        at, mid, thick, turns, rounds = HEELBONE
        for j in (2, 3):
            f = b.legs[KINDS[j]].frames[3]; m = [1, 1 if j == 2 else -1, 1]; c = f.new+f.R@(mid*m); own = step((self.w[:, 10+5*j]+self.w[:, 11+5*j]-.3)/.3)
            for _ in range(turns):
                u = new-c; r = np.linalg.norm(u, axis=1)+1e-6; u /= r[:, None]; far = r
                for p in at:                             # seen from within the foot, where the balls round the bone end
                    way = f.R@((p-mid)*m); t = u@way; e = thick**2-way@way+t**2; far = np.maximum(far, np.where((t > 0) & (e > 0), t+np.sqrt(np.maximum(e, 0)), 0))
                new = new+self.smooth(((far-r)*own)[:, None]*u, rounds)*1.6
        return new

    def knuckled(self, new, b):
        """The back of a closed hand runs over the bones of the fingers, which bend in the middle of their own thickness. The weights of the skin draw it straight across the bend instead."""
        bent, hands = None, digits.bones(b)
        for j, side in enumerate('LR'):
            low, up = (hands[11*j+k, :, :3] for k in (4, 5)); hand = b.legs[KINDS[j]].frames[3].R
            much = float(step((np.degrees(np.arccos(np.clip((np.trace(hand.T@up)-1)/2, -1, 1)))-KNUCKLES[0][0])/(KNUCKLES[0][1]-KNUCKLES[0][0])))
            if not much:
                continue
            bent = bent or self.laid.s.lay(b); p = np.concatenate([x[0][::3] for k, x in bent.items() if k.startswith('hand, ') and k.endswith(side) and 'claw' not in k and ('digit' in k or 'meta' in k)])
            back = step(self.smooth(self.n[:, 2:], 4)[:, 0]/.5+.3)*step((self.led[:, -22:][:, 11*j:11*j+10].sum(1)+self.w[:, 11+5*j]+self.w[:, 12+5*j]-.4)/.4); i = np.flatnonzero(back > .05)
            for times in KNUCKLES[3]:
                n = self.smooth(mesh.normals(self.smooth(new, 4), self.q)[0], 3); n /= np.linalg.norm(n, axis=1, keepdims=True); d, k = cKDTree(new[i]).query(p, k=16); k = i[k]; h = np.einsum('ijk,ijk->ij', p[:, None]-new[k], n[k])
                far = np.where(h > 0, d, h); h = np.maximum(h+KNUCKLES[1]-KNUCKLES[2]*np.maximum(d**2-h**2, 0), (far+KNUCKLES[1])*(np.arange(16) < 3)*(h > .1*d))          # the end of a bone that stands out at a corner of the skin draws the three nearest points along
                push = np.zeros(len(new)); np.maximum.at(push, k.ravel(), np.maximum(h, 0).ravel()); to = np.zeros_like(new); w = np.maximum(h, 0)**4; np.add.at(to, k.ravel(), ((p[:, None]-new[k])/(d[..., None]+.05)*(w*(far > 0))[..., None]).reshape(-1, 3)); all_ = np.zeros(len(new)); np.add.at(all_, k.ravel(), w.ravel())
                way = n+KNUCKLES[4]*to/(all_[:, None]+1e-9); way /= np.linalg.norm(way, axis=1, keepdims=True); new = new+self.smooth((np.minimum(push, 1.)*back)[:, None]*way, times)*much
        return new

    def rolled(self, new, c, reach, r):
        """Balls of radius `r` or a little more round c that touch the skin from outside: their middles, and how far each is from the skin."""
        h, far = FILM[0], reach+r+1.2; on = np.linalg.norm(new-c, axis=1) < far+r+1.5; q = self.q[on[self.q].all(1)]; at = np.arange(-far, far+h, h)
        x = np.stack(np.meshgrid(at, at, at, indexing='ij'), -1)+c; on_ = np.linalg.norm(x-c, axis=3) < far; d = np.zeros(on_.shape); d[on_] = cKDTree(np.r_[new[on], new[q].mean(1)]).query(x[on_], distance_upper_bound=r+FILM[7]+2*h+.1)[0]; of, n = ndimage.label(d > r); out = np.zeros(of.shape, bool)
        t = new[np.concatenate([self.q[:, [0, 1, 2]], self.q[:, [0, 2, 3]]])]
        for k in range(1, n+1):                          # a ball may lie inside the body too: there the skin fills the whole sphere round its middle
            e = t-x[np.unravel_index(np.where(of == k, d, 0).argmax(), d.shape)]; l = np.linalg.norm(e, axis=2); i, j, k_ = e[:, 0], e[:, 1], e[:, 2]; dot = lambda m, o: np.einsum('ij,ij->i', m, o)
            if abs(np.arctan2(dot(i, np.cross(j, k_)), l.prod(1)+dot(i, j)*l[:, 2]+dot(j, k_)*l[:, 0]+dot(k_, i)*l[:, 1]).sum()) < np.pi:
                out |= of == k
        out &= d < r+FILM[7]+2*h
        x, d = x[out], d[out]; full = d >= r+FILM[7]
        return [(cKDTree(x[k]), x[k], d[k]-FILM[6]*np.clip((r+FILM[7]-d[k])/FILM[7], 0, 1)) for k in (full, ~full) if k.sum() >= FILM[5]]

    @staticmethod
    def sunk(p, *balls):
        """How far these points lie below the nearest balls, and the way up to them."""
        g, go, d = [], [], []
        for tree, x, size in balls:
            far, k = tree.query(p, k=FILM[5]); g.append(far); go.append(x[k]-p[:, None]); d.append(size[k])
        g, go, d = np.hstack(g), np.hstack(go), np.hstack(d); m = g-d; w = np.exp(-(m-m.min(1)[:, None])/FILM[4]); w /= w.sum(1)[:, None]
        return (w*m).sum(1), unit(np.einsum('ij,ijk->ik', w/np.maximum(g, 1e-6), go)+1e-9)

    def film(self, new, c, near, reach, r, rest=None):
        """Loose skin runs across every gap round c into which a ball of radius `r` does not go, like the web between the fingers. The skin that lies in the gap, often in several layers through one another, is first drawn tight between its edges like a
        soap film and then lifted until it touches the balls. `rest`: how far it lies below them when the animal stands, for that is its form."""
        i = np.flatnonzero(near > .01); found = self.rolled(new, c, reach, r)
        if not len(i) or not found:
            return new
        low = 0. if rest is None else np.maximum(rest[i], 0); deep, way = self.sunk(new[i], *found); hid = np.zeros((len(new), 1)); hid[i, 0] = step((deep-low-.1)/.4)*near[i]; hid = np.minimum(self.smooth(hid, 3)*1.3, 1)
        if hid.max() > .3:
            k, rest_ = np.flatnonzero(hid[:, 0] > .3), np.flatnonzero(hid[:, 0] <= .3); g = self.g[k].astype(float); tight = splu((diags(np.ones(len(k)))-g[:, k]).tocsc()).solve(g[:, rest_]@new[rest_].astype(float))
            new = new.copy(); new[k] += (tight-new[k])*step((hid[k]-.3)/.3); deep, way = self.sunk(new[i], *found)
        for turn in range(FILM[1]):
            push = np.zeros_like(new); push[i] = (np.clip(deep-low-.03, -.3*(hid[i, 0] > .3), 3)*near[i])[:, None]*way; new = new+self.smooth(push, FILM[3])
            if turn < FILM[1]-1:
                new = new+(self.smooth(new, FILM[2])-new)*hid; deep, way = self.sunk(new[i], *found)
        return new

    def gaps(self, new, b):
        """Where `film` is laid: name, middle, share of every point, reach and radius."""
        held, sits = 1-getattr(b, 'lying', 0.), getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0.
        about = lambda c, reach: step((reach-np.linalg.norm(new-c, axis=1))/2.)
        for j, s in ((2, 1), (3, -1)):                   # the fold of skin from the knee to the flank
            hip, knee = (np.asarray(x, float) for x in b.legs[KINDS[j]].joints[:2]); c = knee+FLAP[2]*(hip-knee)-[0, s*FLAP[3], 0]
            yield KINDS[j], c, about(c, FLAP[1])*step((FLAP[4]-new[:, 0]+knee[0])/2)*step((new[:, 2]-knee[2]+FLAP[5])/2)*held, FLAP[1], FLAP[0]
        if sits*held < 1:
            for j, k in enumerate(KINDS[:2]):
                elbow = np.asarray(b.legs[k].joints[2], float); c = elbow+SLIT[2]
                yield k, c, about(c, SLIT[1])*step((new[:, 0]-elbow[0]-SLIT[3])/2)*step(new[:, 2]-elbow[2]+SLIT[4])*(1-self.lifted(b, k))*(1-sits)*held, SLIT[1], SLIT[0]

    def filmed(self, new, b):
        """Between knee and flank and between elbow and ribs a mammal has loose skin; without it two parts that come close leave a deep hole between them. The standing animal changes by no more than a millimetre."""
        if not self.films:
            v = self.v.astype(float)
            for name, c, near, reach, r in self.gaps(v, P.standing()):
                i = np.flatnonzero(near > .01); self.films[name] = np.zeros(len(v)); self.films[name][i] = self.sunk(v[i], *self.rolled(v, c, reach, r))[0]
        for name, c, near, reach, r in self.gaps(new, b):
            if near.max() > .01:
                new = self.film(new, c, near, reach, r, self.films[name])
        return new

    def elbowed(self, new, b):
        """The point of the elbow is round: skin slides over the end of the ulna and does not follow its edges."""
        s = self.laid.s; bones = s.lay(b)
        for j, side in enumerate('LR'):
            tip = bones[f'ulna.{side}'][0][self.tips[j]].mean(0); g = b.legs[KINDS[j]].joints
            open_ = float(step((b.legs[KINDS[j]].angles['elbow']-FOLDED[0])/(FOLDED[1]-FOLDED[0]))); thick = self.thick(b, j)[0]
            c = tip+unit((g[2]-tip)[None])[0]*(thick-.05); near = step((ELBOW[0]-np.linalg.norm(new-tip, axis=1))/1.5)*step((self.w[:, 8+5*j:13+5*j].sum(1)+self.w[:, 46+2*j:48+2*j].sum(1)-.3)/.3)
            for turn in range(ELBOW[3]+4):               # little by little: evened out at once, the skin would shrink off the bone
                new = new+(self.smooth(new, 3)-new)*near[:, None]*(turn < ELBOW[3])*(ELBOW[6]+(1-ELBOW[6])*open_)
                for a in (g[2]-c, g[2]+ELBOW[1]*(g[3]-g[2])-c):          # to the joint, and down the ulna
                    m = np.clip((new-c)@a/(a@a), 0, 1); d = new-c-m[:, None]*a; r = np.linalg.norm(d, axis=1)+1e-6
                    new = new+self.smooth((np.maximum(thick+(ELBOW[4]-thick)*m-r, 0)*near/r)[:, None]*d, 2)
            if open_ < 1:
                new = self.unwaisted(new, g, j, 1-open_)
        return new

    def spanned(self, new, b, much):
        """The loose skin of the flank runs over onto the knee of an animal that sits, as in hairless cats: a broad shallow dip and not a line cut round the kneecap."""
        bones = self.laid.s.lay(b)
        for j, s in ((2, 1), (3, -1)):
            knee = np.asarray(b.legs[KINDS[j]].joints[1], float); c = knee+SPAN[2]*[1, s, 1]; far = np.linalg.norm(new-c, axis=1)
            near = self.smooth((step((SPAN[1]-far)/2.5)*step((new[:, 2]-knee[2]+SPAN[3])/2)*step((self.v[:, 1]*s+.5)/1.5)*(1-step(self.w[:, 8:18].sum(1)/.3)))[:, None], 4)[:, 0]
            to = self.film(new, c, near, SPAN[1], SPAN[0]); cap = bones['patella.'+'RL'[s > 0]][0].mean(0); to = to+(self.smooth(to, SPAN[4])-to)*(near*step((np.linalg.norm(new-cap, axis=1)-SPAN[5])/2))[:, None]; new = new+(to-new)*much
        return new

    def unwaisted(self, new, g, j, much):
        """Between the round end of a folded elbow and the flesh of the forearm no waist stays: seen from any side the skin runs straight from one to the other."""
        long = np.linalg.norm(g[3]-g[2]); u = (g[3]-g[2])/long; to = g[1]-g[2]; to = unit((to-to@u*u)[None])[0]; side = np.cross(u, to)
        own = self.w[:, 8+5*j:13+5*j].sum(1)+self.w[:, 46+2*j:48+2*j].sum(1); e = new-g[2]; s = e@u/long; x, y = e@to, e@side; r = np.hypot(x, y)+1e-6; round_ = np.arctan2(y, x)
        i = np.flatnonzero((own > .5) & (s > WAIST[0]-.1) & (s < WAIST[1]+.1) & (r < 3.2)); at = np.linspace(*WAIST[:2], 16); ways = np.linspace(-np.pi, np.pi, 24, endpoint=False)
        near = np.exp(-((s[i, None]-at)/.05)**2/2)[:, :, None]*np.exp((np.cos(round_[i, None]-ways)-1)/.06)[:, None]             # how far the skin lies from the bone, along the forearm and round about it
        far = (near*r[i, None, None]).sum(0)/(near.sum(0)+1e-9); full = far.copy()
        for a in range(16):
            for b in range(a+2, 16):
                f = np.arange(1, b-a)[:, None]/(b-a); full[a+1:b] = np.maximum(full[a+1:b], far[a]*(1-f)+far[b]*f)
        lack = (near*(full-far)).sum((1, 2))/(near.sum((1, 2))+1e-9)*step((own[i]-.5)/.4)*(1-step((x[i]/r[i]-.1)/.5))*much             # not where it lies against the upper arm
        lack = lack*self.creased(new[i], g)
        push = np.zeros_like(new); push[i] = (lack/r[i])[:, None]*(x[i, None]*to+y[i, None]*side)
        new = new+self.smooth(push, 3)*WAIST[2]; on = (much*step((own-.5)/.4)*step((s-WAIST[0]+.2)/.25)*step((1.3-s)/.25))[:, None]
        for _ in range(WAIST[3]):                        # small waves are taken out, the thickness stays
            for share in (.5, -.515):
                new = new+share*on*(self.g@new-new)
        return new

    def haunches(self, new, b, turns=(0, 1, 2), wide=5):
        """The thighs of an animal that sits: each is one large egg from the rump to the knee, with the shank folded against it. The bones alone leave a knob of a knee on the flank and a deep cleft
        between thigh and shank. `b.thighs`: middle (left side), three half axes, how far the egg is tipped up in front (degrees); or two of these, left and right, each with the degrees by which the egg
        points outwards and by which its outer side is turned up."""
        w = self.w
        for j, s in ((2, 1), (3, -1)):
            c, half, tip, out, roll = self.thigh(b, j)
            E = P.turn(out, 'z')@P.turn(roll, 'x')@P.turn(tip)
            m = np.array([1, s, 1.])
            thigh, shank = w[:, 8+5*j]+w[:, 8+5*j+1], w[:, 8+5*j+2]
            trunk = w[:, :7].sum(1)*step((28-self.v[:, 0])/12)
            share = step((thigh+shank*step((self.v[:, 2]-3.5)/3)+trunk)/.6)*step((new[:, 1]*s-1.5)/2.5)
            i = np.flatnonzero(share > .02)
            for turn_ in turns:
                d = ((new[i]*m)-c)@E
                r = np.linalg.norm(d/half, axis=1)+1e-6
                deep = np.linalg.norm(d, axis=1)*(1/r-1)
                go = d/half**2
                go[:, 1] = np.maximum(go[:, 1], .25*np.linalg.norm(go, axis=1))      # never towards the middle of the body
                go = unit(go)@E.T*m
                if getattr(b, 'lying', 0.) < 1:          # the knee lifts the skin of the flank with it, instead of coming out beside it
                    e = new[i]-b.legs[KINDS[j]].joints[1]
                    e[:, 1] = s*np.maximum(e[:, 1]*s, .25*np.linalg.norm(e, axis=1))
                    far = np.linalg.norm(new[i]-b.legs[KINDS[j]].joints[1], axis=1)
                    near = step((KNEE-far-deep)/2.4+.5)*(1-getattr(b, 'lying', 0.))
                    deep = deep+(KNEE-far-deep)*near+.6*near*(1-near)
                    go = unit(go*(1-near)[:, None]+unit(e)*near[:, None])
                soft = .3+.9*step(d[:, 2]/half[2]+.1)         # above it runs out softly into the flank
                deep = np.maximum(soft*np.log1p(np.exp(np.clip(deep/soft, -30, 30)))-(soft*np.log(2) if turn_ else 0), 0)
                push = np.zeros_like(new)
                push[i] = (deep*share[i])[:, None]*go
                new = new+self.smooth(push, wide)
        return new

    @staticmethod
    def aloft(b):
        """How far each hand counts as lifted: altogether once it is a little way up."""
        return [float(step(ALOFT*x)) for x in getattr(b, 'hands', (0, 0))]

    @staticmethod
    def gloved(b, v, glove):
        """How far the skin of the hands goes in onto bones and muscles as they are lifted: see gloves.py. The base of the fur does not take part in that."""
        up = Flesh.aloft(b)
        return 0. if glove is None or getattr(b, 'furred', False) or not any(up) else glove*np.where(v[:, 1:2] > 0, *up).astype('f')

    def __call__(self, b, T):
        G = blend(self.led, T, digits.bones(b))
        p = np.einsum('ijk,ik->ij', G[:, :, :3], self.v+self.gloved(b, self.v, self.glove))+G[:, :, 3]
        return self.much@(self.shape(b, T)[0]-p)


class Rig:
    CELLS = .42, .17                                    # width of the even cells on the body and on the head

    def __init__(self, skin, coat, v, q, n, kept=None):
        self.skin, self.coat, self.v, self.q, self.n = skin, coat, v, q, n
        self.founded('lean' if skin.lean else 'weights')
        self.h = own(v)
        self.lips = Lips(skin)
        self.up = coat.up                               # height above the line of the mouth, 9 away from it
        x, y = self.h[:, 0], np.abs(self.h[:, 1])
        self.jaws = np.flatnonzero((x > 1.) & (self.h[:, 2] < -2.5) & (y < 7))
        self.lids = {s: np.flatnonzero((np.linalg.norm(self.h*[1, s, 1]-skin.eye.mid, axis=1) < 2.2)) for s in (1, -1)}
        self.scalp = self._scalp()
        self.pinna = self._pinna()
        self.scalp = np.maximum(self.scalp, self.pinna**2)
        self.nape = np.flatnonzero((self.scalp > 1e-3) | (self.pinna > 1e-3))
        self.around = np.isin(np.arange(len(v)), self.nape)
        self.handed()
        self.mimic = np.flatnonzero((x > 9.) & (y < 5) & (self.h[:, 2] > -9.5) & (self.h[:, 2] < 0))
        self.neck = step((v[:, 0]-33)/9)*(self.w[:, :7].sum(1))
        self.ribs = np.exp(-((v[:, 0]-27)/8.)**2)*self.w[:, :7].sum(1)*np.clip(.55-.45*n[:, 2], 0, 1)

    def founded(self, name):
        """The bones of the skin and the soft forms round its joints."""
        skin, v, q, n = self.skin, self.v, self.q, self.n
        self.rest = P.standing()
        # Values are averaged over a net of even cells, so that it does not matter how close the points of the skin lie.
        e, f = mesh.even(*self.CELLS, skin.lean)
        self.even = e, mesh.normals(e, f)[0], averages(f, len(e))
        self.from_even = read(e, self.even[1], v, n)
        text = b''.join((HERE/f).read_bytes() for f in ('rig.py', 'shape.py', 'muscles.py', 'mesh.py', 'grid.py', 'topo.py', 'lips.py'))+b''.join((S.DRAWINGS/f).read_bytes() for f in ('poses.py', 'panda.py', 'surface.py', 'mouth.py', 'skin.py', 'lines.json'))+str(len(v)).encode()
        name = f'{name}_{len(v)}'
        path = HERE/'out'/f'{name}_{hashlib.sha1(text).hexdigest()[:8]}.npy'
        if path.exists():
            self.w = np.load(path)
        else:
            self.w = self._weights()
            path.parent.mkdir(exist_ok=True)
            for old in path.parent.glob(f'{name}_*.npy'):
                old.unlink()
            np.save(path, self.w)
        w = helped(self.w)
        own_, more = digits.shares(v, w[:, :46], averages(q, len(v)))
        self.led = np.c_[own_, w[:, 46:], more]          # the shares of bones, helper bones and digits
        self.flesh = Flesh(self)

    def handed(self):
        """The points of the hands, for `closed` and `combed`."""
        v, q = self.v, self.q
        self.palm = step((sum(self.w[:, 8+5*j+k] for j in (0, 1) for k in (3, 4))-.5)/.4)        # the hands
        self.palms = np.flatnonzero(self.palm > 0)
        self.glove = gloves.fitted(v, step(self.w[:, [10, 11, 12, 15, 16, 17]].sum(1)/.6), averages(q, len(v))).astype('f') if self.skin.lean else None
        if self.skin.lean:
            self.wrists = np.flatnonzero((np.linalg.norm(v*[1, 0, 1]+np.abs(v)*[0, 1, 0]-P.FORE[3], axis=1) < 6.5) & (self.w[:, 8:18].sum(1) > .5))
            g = averages(q, len(v))[self.wrists][:, self.wrists]; self.cuff = diags(1/np.maximum(np.asarray(g.sum(1)).ravel(), 1e-6))@g
            at = np.full(len(v), -1); at[self.wrists] = np.arange(len(self.wrists)); self.cuffs = at[q][(at[q] >= 0).all(1)]; self.halves = []
            for s in (1, -1):
                h = v[self.wrists, 1]*s > 0; self.halves.append((np.cumsum(h)-1)[self.cuffs[h[self.cuffs].all(1)]])
        self.knuckles = q[(self.palm[q] > 0).any(1)]
        g = averages(q, len(v))[self.palms][:, self.palms]; self.near = diags(1/np.maximum(np.asarray(g.sum(1)).ravel(), 1e-6))@g

    def smooth(self, x, times, keep=1.):
        """Averages values at the points of the even net over their neighbours, and reads them at the points of the skin."""
        g, x = self.even[2], x.astype('f')
        for _ in range(times):
            x = x+.5*(g@x-x)*keep
        return self.from_even@x

    def _weights(self):
        """Share of every bone at every vertex: seven of the back, the head, five of each leg, the tail."""
        v = self.even[0]
        p = v*[1, 1, 1]; p[:, 1] = np.abs(p[:, 1])
        q = self.skin.coat.parts(p, 4.)
        d = dict(trunk=q['trunk'][0], tail=q['tail'][0], fore=np.minimum(q['fore'][0], q['forefoot'][0]), hind=np.minimum(q['hind'][0], q['hindfoot'][0]), head=np.minimum(q['skull'][0], q['jaw'][0]))
        x, z = v[:, 0], v[:, 2]
        # The trunk ends where head and tail begin; the legs gain their own movement below the belly.
        d['tail'] = d['tail']+6*step((x+1)/6)
        d['trunk'] = d['trunk']+6*step((-1-x)/6)
        d['head'] = d['head']-.6+3*np.clip(39.5-x, 0, 3)
        least = np.minimum.reduce(list(d.values()))
        part = {k: np.exp(-(a-least)/.8) for k, a in d.items()}
        total = sum(part.values())
        part = {k: a/total for k, a in part.items()}
        on = np.linalg.norm(own(p)-self.skin.ear.c, axis=1) < 4.2                 # ears and face belong to the head whole
        on |= own(p)[:, 0] > 8
        for k in part:
            part[k] = np.where(on, float(k == 'head'), part[k])
        W = np.zeros((len(v), 7+1+20+TAILS), 'f')
        c = P.MIDDLE                                                              # back: two nearest bones; the first two are the pelvis
        i = np.clip(np.searchsorted(c, x)-1, 0, len(c)-2)
        s = step((np.clip((x-c[i])/(c[i+1]-c[i]), 0, 1)-.5)/.8+.5)
        t = np.zeros((len(v), len(c)))
        t[np.arange(len(v)), i] = 1-s; t[np.arange(len(v)), i+1] = s
        t = np.c_[t[:, 0]+t[:, 1], t[:, 2:]]
        n = step((x-44)/3)*.7
        W[:, :7] = part['trunk'][:, None]*t*(1-n)[:, None]
        W[:, 7] = part['head']+part['trunk']*n
        left = {'L': S.step(v[:, 1]/1.6+.5), 'R': S.step(-v[:, 1]/1.6+.5)}
        for j, k in enumerate(KINDS):
            f = P.leg_weights(z, *BLUR[k[:4]])
            roll = (P.front(x, 'hind') if k[:4] == 'hind' else np.clip((x-P.TIP['fore'][0]+1.4)/2.2, 0, 1))*step((4.5-z)/2)          # digits.py says how the fingers bend
            a = 8+5*j
            much = part[k[:4]]*left[k[4]]
            W[:, a:a+3] = much[:, None]*f[:, :3]
            W[:, a+3], W[:, a+4] = much*f[:, 3]*(1-roll), much*f[:, 3]*roll
        s, line = self.rest.way, self.rest.tail_line
        at = np.linspace(0, s[-1]*.97, TAILS)
        way = s[cKDTree(line).query(v, workers=8)[1]]
        i = np.clip(np.searchsorted(at, way)-1, 0, TAILS-2)
        f = np.clip((way-at[i])/(at[i+1]-at[i]), 0, 1)
        r = np.arange(len(v))
        W[r, 28+i] += part['tail']*(1-f); W[r, 28+i+1] += part['tail']*f
        fine = np.where(own(p)[:, 0] > 6, .0, 1.)[:, None].astype('f')             # the face stays with the skull alone
        W = np.maximum(self.smooth(W, 90, fine*np.interp(z, (2.5, 6), (.06, 1.))[:, None].astype('f')), 0)
        return W/W.sum(1)[:, None]

    def _pinna(self):
        """Share of the movement of an ear that a vertex takes: all of the ear, fading out on the head for three centimetres round it, so that the black fur there is dragged along a little."""
        E, h = self.skin.ear, self.h*[1, 1, 1]
        h[:, 1] = np.abs(h[:, 1])
        w = np.zeros(len(h), 'f')
        i = np.flatnonzero(np.linalg.norm(h-E.c, axis=1) < 5.5)
        d, _, _ = E.place(h[i])
        near = np.minimum(np.abs(E.cup(h[i])[0]), E.rim(h[i], 9.)[0])
        w[i] = np.maximum(self.coat.ear[i], step(1-near/1.1))*step((3.4-d)/2.6)
        ear = np.clip(self.spread(w, 12), 0, 1)
        gap = cKDTree(np.vstack([E.p, E.root])).query(h, workers=8)[0]
        w = np.maximum(ear, step(1-(gap-.6)/3.)*step((h[:, 1]-1.5)/2.5)*self.scalp**.3)
        before = step((h[:, 0]-7.4)/1.4)                # the brown skin before the ear slides a little; it does not swing out with the ear
        # But the foot of the ear, which carries the white lock, goes with it: held back, it would stand out through the lock.
        border = np.interp(h[:, 2], *H['ear_lock'][[9, 10, 11, 12]][:, [2, 1]].T)
        foot = np.zeros(len(h), 'f')
        foot[i] = step((2.1-near)/1.2)*step((h[i, 1]-border[i]+.5)/.6)*step((h[i, 2]+2.1)/.8)*step((1.-h[i, 2])/.6)
        foot = np.clip(self.spread(foot, 12), 0, 1)
        return np.maximum(np.clip(self.spread(np.maximum(w, foot), 20), 0, 1)*(1-.8*before*(1-foot)), ear**2)

    def spread(self, w, times):
        """Values at the vertices, averaged over the skin around them."""
        if not hasattr(self, '_pick'):
            e, n, _ = self.even
            self._pick = cKDTree(np.hstack([self.v, .5*self.n])).query(np.hstack([e, .5*n]), workers=8)[1]
        return self.smooth(w.astype('f')[self._pick], times)

    def _scalp(self):
        """Share of the way from the raised ear to the ear at rest that a vertex takes: the ear, the lock below it and the scalp for some centimetres round them, but not the marks of the face."""
        h = self.h*[1, 1, 1]
        h[:, 1] = np.abs(h[:, 1])
        near = cKDTree(np.vstack([H['ear_band'], H['ear_root'], H['ear_tuft'], H['ear_front']])).query(h, workers=8)[0]
        w = step(1-(near-.5)/3.2)*step((h[:, 1]-1.2)/2.6)
        face = np.vstack([H['eye'], H['brow'], H['cheek'], H['fawn']])
        w = w*step((cKDTree(face*[1, 1, 1]).query(h, workers=8)[0]-.2)/1.6)
        return np.clip(self.spread(w, 20), 0, 1)

    # ------------------------------------------------------------ face
    def _lids(self, h, k):
        """Points around the left eye with the lids shut by the share `k`: the skin slides over the ball, most at the edge of the gap."""
        Y = self.skin.eye
        q = (h-Y.c)@Y.m.T
        r = np.linalg.norm(q, axis=1)
        a = q[:, 1]
        up, low = self._gap
        o, b = q[:, 1]-0., q[:, 2]
        # The dark rim beside the gap goes with the last bit of the edge before the corner, or it would stand there as an upright line when the lids are shut.
        side_ = np.abs(o-self._mid)/self._half
        in_ = np.where(side_ > .86, .86+.14*np.clip((side_-.86)/.50, 0, 1), side_)
        o_ = self._mid+np.sign(o-self._mid)*self._half*in_
        hi, lo = np.maximum(np.interp(o_, *up), np.interp(o, *up)), np.minimum(np.interp(o_, *low), np.interp(o, *low))
        beside = step(1-(np.abs(o-self._mid)-self._half)/.55)               # beside the corners it moves less and less
        meet = np.interp(o, *self._seam)
        over = b > (hi+lo)/2
        gone = np.where(over, (meet-hi)*step(1-np.maximum(b-hi-.12, 0)/.34), (meet-lo)*step(1-np.maximum(lo-b-.10, 0)/.50))
        gone = gone*np.where(q[:, 0] > 0, 1, 0)*beside
        new = q*1.
        new[:, 2] = b+k*(gone+np.where(over, np.maximum(hi-b, 0), np.minimum(lo-b, 0))*(q[:, 0] > 0)*beside)
        # It keeps its distance from the middle of the ball, and never comes closer than the ball itself.
        far = np.maximum(r, Y.BALL+.035)
        side = far**2-new[:, 1]**2-new[:, 2]**2
        front = np.sqrt(np.maximum(side, .01))
        w = step((1.5-np.hypot(new[:, 1], new[:, 2]))/.6)*(q[:, 0] > 0)
        w = w*np.where(over, 1, 1-step((lo-b-.02)/.55))                     # below the gap less and less, or the lower lid would get a ridge where that ends
        new[:, 0] = q[:, 0]+(front-q[:, 0])*w*k*step(np.abs(gone)/.12)
        return Y.c+new@Y.m

    def lids_wider(self):
        """How many times as large each face of the skin is with the lids shut, at least 1."""
        def size(v):
            a, b = v[self.q[:, 2]]-v[self.q[:, 0]], v[self.q[:, 3]]-v[self.q[:, 1]]
            return np.linalg.norm(np.cross(a, b), axis=1)
        b = P.standing()
        return np.clip(size(self.place(b, Face(shut=(1, 1)))[0])/np.maximum(size(self.place(b, Face())[0]), 1e-9), 1, 5)

    def _eye_lines(self):
        Y = self.skin.eye
        line = Y.line+((Y.mid-Y.c)@Y.m.T)[1:]
        self._mid, self._half = (line[:, 0].min()+line[:, 0].max())/2, np.ptp(line[:, 0])/2
        o = np.argsort(line[:, 0])
        m = (line[:, 1].max()+line[:, 1].min())/2
        top, low = line[line[:, 1] >= m], line[line[:, 1] < m]
        f = lambda q: (lambda q: (q[:, 0], q[:, 1]))(q[np.argsort(q[:, 0])])
        s = ((F.seam()-Y.c)@Y.m.T)[:, 1:]
        s = s[np.argsort(s[:, 0])]
        self._seam = s[:, 0], s[:, 1]
        self._gap = f(top), f(low)                      # the last of them: `face` looks for it, and runs in several threads at once

    @staticmethod
    def gesture(h, look):
        """Ways of the small muscles of the face, for points of the closed head. They are a few millimetres long and fade out before lids and lips."""
        x, y, z = h.T
        y = np.abs(y)
        side = np.sign(h[:, 1])
        near = lambda c, r: np.exp(-(((np.c_[x, y, z]-c)/r)**2).sum(1))
        out = np.zeros_like(h)
        w = look.nose*near((14.5, 0, -7.0), (1.6, 1.3, 1.0))*step((z+8.4)/.7)
        out[:, 2] += .15*w; out[:, 0] -= .03*w; out[:, 1] += .05*w*side*step(y/.5)
        w = look.brow*near((12.9, 1.8, -2.9), (2.2, 1.35, 1.0))*step((z+3.9)/.7)
        out[:, 2] += .34*w*np.interp(y, (1.0, 2.8), (1.25, .35))          # the inner end most: the white marks lie flatter and the look is softer
        out[:, 1] += .05*w*side*step(y/.6)
        w = look.puff*near((12.9, 1.9, -6.5), (1.8, 1.1, 1.0))*step((z+8.)/.7)
        out[:, 2] += .15*w; out[:, 1] += .12*w*side*step(y/.6); out[:, 0] += .05*w
        return out

    def face(self, h, ids, look):
        """Where points of the head go within the head; `ids` are their vertices."""
        h0 = h
        h = h*1.
        if look.mouth:
            i = np.flatnonzero(np.isin(ids, self.jaws, assume_unique=False))
            up = M.above(h[i]) if ids is None else self.above[ids[i]]
            q = h[i]
            h[i] = self.lips(q, look.mouth, up < 0)
        for s, k in zip((1, -1), look.shut):
            if k:
                if not hasattr(self, '_gap'):
                    self._eye_lines()
                i = np.flatnonzero(np.isin(ids, self.lids[s]))
                h[i] = self._lids(h[i]*[1, s, 1], k)*[1, s, 1]
        if look.nose or look.brow or look.puff:
            h = h+self.gesture(h0, look)
        for s, ear in zip((1, -1), look.ears):
            if tuple(ear) != (0, 1, 0):
                out, up, fore = ear
                on = h[:, 1]*s > 0
                h = h+self._part(h, self.scalp[ids]*on, lambda k: F.settled(s, min(1-up, 1.)*k))
                if out or fore or up < 0:
                    h = h+self._part(h, self.pinna[ids]*on, lambda k: F.swung(s, out*k, up*k if up < 0 else up, fore*k))
        return h

    @staticmethod
    def _part(h, w, way, n=12):
        """How far points go that take the share `w` of a movement: the share of the turn, not of the way, so that nothing shrinks between ear and head."""
        i = np.flatnonzero(w > 1e-3)
        out = np.zeros_like(h)
        step_ = np.minimum((w[i]*n).astype(int), n-1)
        f = (w[i]*n-step_)[:, None]
        a = np.stack([way(j/n)(h[i]) for j in range(n+1)])
        r = np.arange(len(i))
        out[i] = a[step_, r]*(1-f)+a[step_+1, r]*f-h[i]
        return out

    # ------------------------------------------------------------ pose
    def place(self, b, look=Face()):
        """Vertices of the skin in a pose, and for every vertex the map (3, 4) that carries the hair rooted there."""
        T = matrices(b, self.rest).astype('f')
        G = blend(self.led, T, digits.bones(b))
        v = self.v.astype('f')
        J = None
        p = v*1.
        if any(b.neck):
            p += (P.stretched(p, *b.neck)-p)*self.neck[:, None].astype('f')
        for j, k in enumerate(KINDS[:2]):               # behind the wrist of a raised hand the fur belongs partly to the forearm: poses.hand
            much = getattr(b, 'hands', (0, 0))[j]
            if much:
                w = self.w[:, 8+5*j+3]+self.w[:, 8+5*j+4]
                p[:, 0] += much*.45*np.maximum(P.FORE[3][0]-p[:, 0], 0)*w
        p += self.flesh.gloved(b, v, self.glove)
        if look.breath:
            p += (look.breath*self.ribs)[:, None]*self.n
        small = look.nose or look.brow or look.puff
        moving = look.mouth or any(look.shut) or any(tuple(e) != (0, 1, 0) for e in look.ears) or small
        if moving:
            if not hasattr(self, 'above'):
                above = np.full(len(v), 9., 'f')
                above[self.jaws] = M.above(self.h[self.jaws])
                self.above = above                      # set when it is complete: `place` runs in several threads at once
            ids = np.unique(np.concatenate([self.jaws if look.mouth else [], self.mimic if small else [], *[self.lids[s] for s, k in zip((1, -1), look.shut) if k], self.nape if any(tuple(e) != (0, 1, 0) for e in look.ears) else []]).astype(int))
            h = self.h[ids]
            new = self.face(h, ids, look)
            e = .04
            J = np.stack([(self.face(h+e*np.eye(3)[k], ids, look)-new)/e for k in range(3)], 2)
            # Hair turns with the skin but keeps its length.
            U, D, V = np.linalg.svd(J)
            det = np.linalg.det(U@V)
            U[..., -1] *= np.sign(det)[:, None]
            Q = U@V
            p[ids] += (back(new)-v[ids]).astype('f')     # added to what the neck and the breath have moved already
            i = np.flatnonzero(self.around[ids])        # round an ear it also keeps its angle to the skin, or it would run into the head where the skin is pushed together
            if len(i):
                n = mesh.normals(p, self.q)[0][ids[i]]
                Q[i] = onto(np.einsum('ijk,ik->ij', Q[i], self.n[ids[i]]), n)@Q[i]
            J = Q.astype('f')
        out = np.einsum('ijk,ik->ij', G[:, :, :3], p)+G[:, :, 3]+self.flesh(b, T)
        pressed = self.closed(out, b)
        self.fingered(out, b); self.cuffed(out, b)
        sits = getattr(b, 'sits', 1.) if getattr(b, 'seat', None) is not None else 0.
        if sits and self.skin.lean:                      # the fine skin between the legs and the tail, read from the coarse one, stays above the ground too
            low = .5*GROUND
            out[:, 2] += (np.maximum(low+.05*np.logaddexp(0, (out[:, 2]-low)/.05)-out[:, 2], 0)*np.clip(self.w[:, :7].sum(1)+self.w[:, 28:28+TAILS].sum(1), 0, 1)*sits).astype('f')
        R = G[:, :, :3].copy()
        if J is not None:
            R[ids] = R[ids]@J
        self.combed(out, R); self.unsunk(out, R); R[self.palms] *= (1-HIDDEN*pressed)[:, None, None]
        t = out-np.einsum('ijk,ik->ij', R, v)
        return out, np.concatenate([R, t[..., None]], 2)

    def closed(self, out, b):
        """Back and palm of a closed hand stay apart. The digits bend about the line on which they stand on the ground, so in a hand that closes, the bones alone draw the back straight across that joint,
        and the palm comes out through it. Returns how far the hair of the palm is pressed flat in the fold, 0 to 1."""
        B, i = digits.bones(b), self.palms; v = self.v[i]; pressed = np.zeros(len(i), 'f')
        for j, s in ((0, 1), (1, -1)):
            low, up = B[11*j:11*j+10:2], B[11*j+1:11*j+11:2]
            bend = np.degrees(np.arccos(np.clip((np.trace(low[2, :, :3].T@up[2, :, :3])-1)/2, -1, 1)))
            much = step((bend-FIST[0][0])/(FIST[0][1]-FIST[0][0]))
            if not much:
                continue
            u = self.led[i][:, -22:][:, 11*j:11*j+10]; u = u[:, ::2]+u[:, 1::2]+1e-3; u = u/u.sum(1, keepdims=True)
            on = step((FIST[3]-np.abs(v[:, 0]-P.TIP['fore'][0]))/1.2)*self.palm[i]*(v[:, 1]*s > 0)*u[:, 1:4].sum(1)*much             # the two short digits bend about their own middle
            M, N = np.einsum('ij,jkl->ikl', u, low), np.einsum('ij,jkl->ikl', u, up); back = unit(unit(M[:, :, 2])+unit(N[:, :, 2]))             # the way the knuckles point
            joint = np.einsum('ijk,ik->ij', M[:, :, :3], np.c_[np.full(len(i), P.TIP['fore'][0]), v[:, 1], np.full(len(i), FIST[1])])+M[:, :, 3]
            high = np.einsum('ij,ij->i', out[i]-joint, back); upper = step((v[:, 2]-.7)/.5)
            lift = (np.maximum(FIST[2][0]-high, 0)*upper-np.maximum(high-FIST[2][1], 0)*(1-upper))*on
            for _ in range(3):
                lift += .5*(self.near@lift-lift)
            out[i] += (lift[:, None]*back).astype(out.dtype); pressed += (np.minimum(2*on, 1)*(1-upper)).astype('f')
        return pressed

    def fingered(self, out, b):
        """The digits of a bare hand that is lifted stand apart, also when it closes: see `bent` in gloves.py."""
        up = self.flesh.aloft(b)
        if not self.skin.lean or not any(up):
            return
        m = self.flesh.laid.s.frames(b)
        for j, (side, s) in enumerate((('L', 1), ('R', -1))):
            if up[j]:
                h = np.flatnonzero(self.v[self.wrists, 1]*s > 0); i = self.wrists[h]; u = self.led[i][:, -22:][:, 11*j:11*j+10]; k = np.array([1, s, 1.])
                f = np.array([m['hand', 0, 0, side]]+[m['hand', d+1, t, side] for d in range(5) for t in (0, 1)]+[m['radius', side]]); f = np.concatenate([f[:, :, :3]*k*k[:, None], f[:, :, 3:]*k[:, None]], 2)
                out[i] = (gloves.bent(out[i].astype(float)*k, (self.v[i]+self.glove[i])*k, np.c_[1-np.clip(u.sum(1), 0, 1), u], up[j]*step((self.v[i, 0]-FINGERED[0])/FINGERED[1]), f, self.cuff[h][:, h], self.halves[j])*k).astype(out.dtype)

    def cuffed(self, out, b):
        """Round the wrist of a bare hand that is lifted the skin runs evenly from the forearm onto the hand. The heel of the hand, which stood at a right angle to the forearm, would stay there as a corner."""
        up = self.flesh.aloft(b)
        if not self.skin.lean or not any(up):
            return
        i = self.wrists; x = out[i].astype(float); much = 0
        for j, k in enumerate(KINDS[:2]):
            much = much+up[j]*step((CUFF[0]-np.linalg.norm(x-np.asarray(b.legs[k].joints[3]), axis=1))/CUFF[1])*(self.v[i, 1]*(1-2*j) > 0)
        much = (much*step((FINGERED[0]+CUFF[8]-self.v[i, 0])/FINGERED[1]))[:, None]
        for _ in range(CUFF[2]):
            x = x+(self.cuff@x-x)*much*CUFF[3]; x = x-(self.cuff@x-x)*much*CUFF[4]
        bones = self.flesh.laid.s.lay(b); q = self.cuffs
        for j, side in enumerate('LR'):                  # and over the bones that lie close below it
            if not up[j]:
                continue
            p = np.concatenate([y[0] for k, y in bones.items() if k.endswith('.'+side) and ('digit' not in k and k.startswith('hand, ') or k.startswith(('radius', 'ulna')))]); p = p[np.linalg.norm(p-np.asarray(b.legs[KINDS[j]].joints[3]), axis=1) < CUFF[5]]
            for times in CUFF[6]:
                n = mesh.normals(x, q)[0]; d, k = cKDTree(x).query(p, k=6); h = np.einsum('ijk,ijk->ij', p[:, None]-x[k], n[k]); h = (h+CUFF[7])*(np.sqrt(np.maximum(d**2-h**2, 0)) < .35)
                push = np.zeros(len(x)); np.maximum.at(push, k.ravel(), np.clip(h, 0, .8).ravel())
                for _ in range(times):
                    push = np.maximum(self.cuff@push, .6*push)
                x = x+(push[:, None]*much)*n; x = x+.5*(self.cuff@x-x)*much
        out[i] = x.astype(out.dtype)

    def combed(self, out, R):
        """The fur of the hands keeps its angle to the skin. Over the knuckles of a closed hand the skin turns farther than the mean of its bones, and the short hair there would run under it."""
        i = self.palms
        n = mesh.normals(out, self.knuckles)[0][i].astype(float)
        old = np.einsum('ijk,ik->ij', R[i], self.n[i]); old /= np.maximum(np.linalg.norm(old, axis=1), 1e-6)[:, None]
        off = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', old, n), -1, 1)))
        k = np.flatnonzero(off > COMBED[0])             # what bends as on the ground stays as it is
        if len(k):
            turn = onto(old[k], n[k])@R[i[k]]
            much = (np.clip((off[k]-COMBED[0])/(COMBED[1]-COMBED[0]), 0, 1)*self.palm[i[k]])[:, None, None]
            R[i[k]] = (R[i[k]]*(1-much)+turn*much).astype('f')

    def unsunk(self, out, R):
        """The fur of trunk and thighs does not run under the skin. Where the haunch of a sitting animal is pushed together the skin turns far from the way of its bones, and hair that keeps to the bones runs into it and leaves it bare.
        There the skin itself carries the way of the hair, as it does from the standing animal to this pose. Turning the hair only until it is free of the skin would leave a whorl."""
        if self.skin.lean:                              # the bare skin has no fur
            return
        if not hasattr(self, 'lying'):
            e, m, g = self.even; a, b = self.q.ravel(), np.roll(self.q, 1, 1).ravel(); a, b = np.r_[a, b], np.r_[b, a]
            way = unit(self.coat.way-np.einsum('ij,ij->i', self.coat.way, self.n)[:, None]*self.n); d = self.v[b]-self.v[a]
            along = coo_matrix((np.einsum('ij,ij->i', d, way[a])/np.maximum(np.einsum('ij,ij->i', d, d), 1e-8), (a, b)), (len(self.v),)*2).tocsr()          # what a step along the hair does to a value kept on the skin
            along = (along-diags(np.asarray(along.sum(1)).ravel())).astype('f')
            where = np.clip((self.w[:, :7].sum(1)+self.w[:, 18:28].sum(1)-.6)/.3, 0, 1)*np.clip((self.v[:, 2]-6)/3, 0, 1)
            self.lying = way, along, where, read(self.v, self.n, e, m)                   # set when it is complete: `place` runs in several threads at once
        way, along, where, to_even = self.lying; g = self.even[2]
        n = mesh.normals(out, self.q)[0]; sunk = np.degrees(np.arcsin(np.clip(-np.einsum('ij,ij->i', unit(np.einsum('ijk,ik->ij', R, way)), n), -1, 1)))
        much = np.clip((sunk-SUNK[0])/(SUNK[1]-SUNK[0]), 0, 1)*where
        if not much.any():
            return
        much = np.clip(to_even@much.astype('f'), 0, 1)
        for _ in range(5):                              # a margin round about
            much = np.maximum(much, g@much)
        for _ in range(4):
            much = g@much
        much = np.clip(self.from_even@much, 0, 1)*where; k = np.flatnonzero(much > .01)
        lay, up = to_even@unit((lambda x: x-np.einsum('ij,ij->i', x, n)[:, None]*n)(along@out)).astype('f'), to_even@n.astype('f')
        for _ in range(60):
            lay = g@lay
        for _ in range(8):
            up = g@up
        up = unit((self.from_even@up)[k]); lay = (self.from_even@lay)[k]; lay = unit(lay-np.einsum('ij,ij->i', lay, up)[:, None]*up)
        F = np.stack([lay, np.cross(up, lay), up*FLAT], 2)@np.stack([way[k], np.cross(self.n[k], way[k]), self.n[k]], 1)
        R[k] += ((F-R[k])*much[k][:, None, None]).astype('f')

    def unposed(self, b):
        """Where the vertices would have to stand in the standing pose for bones and helper bones alone to bring them to where `place` puts them: for programs that only have bones and shape keys."""
        G = blend(self.led, matrices(b, self.rest).astype('f'), digits.bones(b)).astype(float)
        A = G[:, :, :3]
        way = self.place(b, Face(ears=UP))[0]-np.einsum('ijk,ik->ij', A, self.v)-G[:, :, 3]
        # Damped: in the bend of the elbow the mean of two bones nearly flattens the skin, and an exact answer there would shoot out in any other pose.
        return self.v+np.linalg.solve(A.transpose(0, 2, 1)@A+DAMP*np.eye(3), np.einsum('ikj,ik->ij', A, way)[..., None])[..., 0]

    def head(self, b):
        f = b.head
        return lambda p: np.asarray(p)@f.R.T+f.new-f.R@f.old


class Under(Rig):
    """The bare animal below the base of the fur: only what moves its skin, without face, hands and hair."""
    def __init__(self):
        self.skin = S.Skin(True); self.v, self.q = mesh.build(mesh.PLAIN, True); self.n = mesh.normals(self.v, self.q)[0]
        self.founded('under')


def carry(points, corners, weights, maps, part=60000):
    """Hairs moved with their roots."""
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty_like(points)

    def some(a):
        s = slice(a, a+part)
        m = np.einsum('ij,ijkl->ikl', weights[s], maps[corners[s]])
        out[s] = points[s]@m[:, :, :3].transpose(0, 2, 1)+m[:, None, :, 3]
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(some, range(0, len(points), part)))
    return out
