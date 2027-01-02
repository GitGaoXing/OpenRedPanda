"""The bare skin of a hand that is held up. On the ground a forefoot is a thick paw: its skin stands off the bones in front of the wrist and under the palm, where fur and pads carry the animal.
Lifted, that same skin would be a boxing glove. A hand in the air therefore gets a skin of its own: close over wrist, metacarpals and knuckles, with furrows between the digits, and thicker in the palm,
where the short muscles of the thumb and of the fifth digit and the pads lie (outline of the skin round the bones of the hand in Endo et al. 2001 and 2007, and the hands of hairless cats).

It is worked out once, on the left forefoot of the standing animal: how far every point of the skin goes. `rig.py` adds that before the bones turn, as far as the hand is raised.
"""
import numpy as np
import mesh
import shape as S
import poses as P
from shape import step

SOFT = .15                                              # cm over which the parts run into one another
OVER = .36                                              # cm of skin, tendons and fat over the bones of the back of the hand
REACH = 2.9, 6.6                                        # height on the standing leg up to which the hand has its own skin altogether, and from which on the forearm keeps what it has
ROUNDS = 30
W = np.asarray(P.FORE[3], float)


def parts():
    """The flesh of a left hand in the standing animal: cones with round ends, from a to b with the radii there; what carries either end (0 the hand, 1 to 10 lower and upper bone of the digits, 11 the forearm);
    and to which digits it belongs (0 the hand)."""
    import bones as B
    paw, out, by, of = S.Paw('fore'), [], [], []
    def put(a, b, r, s=None, by_=(0, 0), of_=(0,)):
        out.append((*np.asarray(a, float), *np.asarray(b, float), r, r if s is None else s)); by.append(by_); of.append([float(k in of_) for k in range(6)])
    root = [W+(x, y, z) for x, y, z in ((.7, -1.25, -.5), (1.1, -.65, -.25), (1.2, -.1, -.2), (1.1, .4, -.25), (.75, .85, -.4))]            # as in bones.foot
    down = np.array([0, 0, -1.]); heads, mids, goes = [], [], []
    for k in range(5):
        go = paw.claws[k][1]; head, mid, end = B.knuckle(paw, k), B.middle(paw, k), paw.b[k]+go*.18+[0, 0, .05]; heads.append(head); mids.append(mid); goes.append(go)
        low, up = 1+2*k, 2+2*k; base = low if k == 0 else 0; me = (k+1,)
        put(root[k], head, .25*1.05+OVER, .24*1.1+OVER, (base, base), (0, k+1)); put(head, mid, .24+OVER, .24+OVER, (low, low), me); put(mid, end-go*.05, .24+OVER, .2+OVER, (up, up), me)
        put(end-go*.3+down*.22, end-go*.05+down*.22, .44, None, (up, up), me)                 # the pad under its tip
        put(head*.3+root[k]*.7+down*.35, head+down*.3, .5, .52, (base, base))            # the small muscles between and below the metacarpals
        if k:
            put(head+goes[k]*.3+down*.35, heads[k-1]+goes[k-1]*.3+down*.35, .5, None, (low, low-2))         # the pad of the palm behind the digits
            a, b = ((heads[i]*.55+mids[i]*.45+down*.05) for i in (k, k-1)); put(a, b, .3, None, (low, low-2), (0, k, k+1))      # the web between two digits
    put(W+(.35, -.55, -.1), W+(.4, .6, -.15), .33+OVER); put(W+(.9, -.5, -.2), W+(.95, .45, -.2), .33+OVER)                # the wrist
    put(W+(.4, -1.1, -.45), W+(.05, -1.15, -.75), .25+OVER, .2+OVER); put(W+(.1, .65, -.3), W+(-.2, .75, -.5), .3+OVER, .26+OVER); put(W+(.25, -1., -.65), W+(.2, .65, -.6), .5)               # false thumb, accessory carpal and what lies between
    put(W+(1.2, -.4, -.7), W+(2.3, .1, -.75), .5); put(W+(1.2, .4, -.7), W+(2.3, .5, -.75), .5)           # the tendons and the pad in the middle of the palm
    put(W+(.45, -1.25, -.85), W+(1.5, -1.5, -.95), .5, .42); put(W+(.3, .95, -.85), W+(1.5, 1.3, -.8), .46, .42)            # the muscles of the thumb and of the fifth digit
    u = np.asarray(P.FORE[2], float)-W; u /= np.linalg.norm(u)
    for s in (-.5, .5):                                  # the lower ends of radius and ulna
        put(W+(0, s, .05), W+u*4.6+(0, s*.9, 0), .8, 1.28, (11, 11))
    return np.array(out), np.array(by), np.array(of)


def far(x, c, off=0.):
    """How far points lie outside that flesh, cm, and the way out. `off` (points, parts) puts a part farther away for a point that does not belong to it."""
    a, b, r, s = c[:, :3], c[:, 3:6], c[:, 6], c[:, 7]; d = b-a; l = np.maximum((d**2).sum(1), 1e-9)
    t = np.clip(np.einsum('nkj,kj->nk', x[:, None]-a, d)/l, 0, 1); e = x[:, None]-a-t[..., None]*d; g = np.linalg.norm(e, axis=2); f = g-(r+t*(s-r))+off
    low = f.min(1, keepdims=True); w = np.exp(-(f-low)/SOFT); n = w.sum(1); go = np.einsum('nk,nkj->nj', w, e/(g[..., None]+1e-9))
    return low[:, 0]-SOFT*np.log(n), go/(np.linalg.norm(go, axis=1, keepdims=True)+1e-9)


def fitted(v, mine, near):
    """The way (n, 3) of every point of the skin. `mine` is the share of hand and forearm in a point, `near` the mean of its neighbours."""
    c = parts()[0]; out = np.zeros_like(v, dtype=float)
    much = mine*(1-step((v[:, 2]-REACH[0])/(REACH[1]-REACH[0])))*(v[:, 0] > 30)
    for side in (1, -1):
        i = np.flatnonzero((much > 1e-3) & (v[:, 1]*side > 0)); m = [1, side, 1]; x0 = v[i].astype(float)*m; x = x0.copy(); g = near[i][:, i]; k = much[i][:, None]
        for j in range(ROUNDS):
            f, n = far(x, c); x = x-np.clip(f, -.15, .15)[:, None]*n
            if j < ROUNDS-4:                             # the points keep their distance from one another
                l = g@x-x; x = x+.5*(l-np.einsum('ij,ij->i', l, n)[:, None]*n)
        out[i] = (x-x0)*m*k
    return out


CLOSER = 12, .1, 2.5, .35, 24, .9, .25, 14, 40, 2.2, 1.                     # rounds in which the skin of a bent hand comes onto its digits, how far at most in each, cm; how far away the flesh of other digits counts; how much the points even out, and rounds in which folded skin is laid flat at the end, and from what agreement of its normals on, over what span; rounds of evening out after that; rounds in which points that are pulled apart close up, from how many times their distance at rest on, and how far


def bent(x, rest, w, much, frames, near, q):
    """The skin of a hand once its bones have turned. Drawn along by several digits at once it would lie over them like a mitten; here every digit gets its own skin back, with a furrow on either side.
    `rest` are the points on the standing animal, fitted as above, `w` (n, 11) the shares of the palm and of the lower and upper bones of the digits in them, `frames` (12, 3, 4) the places of hand, digits
    and forearm of the skeleton for a left hand, `much` how far a point takes part, `q` the faces. The points start where the bones of the skeleton carry them: those of the skin bend about other lines."""
    c, by, of = parts(); turn = lambda p, k: np.einsum('nij,nj->ni', frames[k, :, :3], p)+frames[k, :, 3]
    c = np.c_[turn(c[:, :3], by[:, 0]), turn(c[:, 3:6], by[:, 1]), c[:, 6:]]
    own = np.c_[w[:, 0], w[:, 1::2]+w[:, 2::2]]; off = CLOSER[2]*(1-np.clip(2.5*(own[:, None]*of[None]).max(2), 0, 1)); much = much[:, None]
    x = x+(np.einsum('nk,kij,nj->ni', w, frames[:11, :, :3], rest)+w@frames[:11, :, 3]-x)*much
    for j in range(CLOSER[0]):
        f, n = far(x, c, off); x = x-np.clip(f, -CLOSER[1], CLOSER[1])[:, None]*n*much
        l = near@x-x; x = x+CLOSER[3]*much*(l-np.einsum('ij,ij->i', l, n)[:, None]*n)
    for j in range(CLOSER[4]):                           # in the folds between palm and digits the skin is laid flat again where it turns over
        agree = np.linalg.norm(near@mesh.normals(x, q)[0], axis=1); k = near@step((CLOSER[5]-agree)/CLOSER[6])[:, None]
        x = x+(near@x-x)*np.minimum(2*k, 1)*much
    for _ in range(CLOSER[7]):
        x = x+.5*(near@x-x)*much; x = x-.45*(near@x-x)*much
    e = np.r_[q[:, :2], q[:, 1:3], q[:, 2:4], q[:, [3, 0]]]; long = np.maximum(np.linalg.norm(rest[e[:, 0]]-rest[e[:, 1]], axis=1), .04)
    n = np.maximum(np.bincount(e.ravel(), minlength=len(x)), 1)[:, None]
    for _ in range(CLOSER[8]):                           # where the skin between two digits is pulled far apart its points close up again
        d = x[e[:, 1]]-x[e[:, 0]]; l = np.linalg.norm(d, axis=1); d = d*(np.maximum(l-CLOSER[9]*long, 0)/np.maximum(l, 1e-6))[:, None]; go = np.zeros_like(x)
        np.add.at(go, e[:, 0], d); np.add.at(go, e[:, 1], -d); x = x+CLOSER[10]*go/n*much
    return x
