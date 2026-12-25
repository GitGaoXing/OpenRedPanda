"""A slice of apple as Beiguo gets it, held between the toes and the palm, and what is left of it after each bite.

It is a flat piece from the side of an apple: a straight edge where the core was, the peel along the bow. Measured against the head in Bilibili BV1UgAhzoE3o, 26.5 s: 6.6 cm long, 4.8 cm wide.
Its places are those of the standing left forefoot, against the sole of which it lies.
"""
import numpy as np

ROUND, ROWS, EDGE = 72, 5, 4                            # points round the slice, rings on each face, rows across the edge
THICK = .85
LONG, WIDE, CORE = 3.3, 4.6, -.7                        # half length, how far the bow reaches, where the straight edge lies
HOLD = np.array([41.6, 3.6, -.55])                      # the point in the hand about which it is drawn
UP = np.radians(52.)                                    # from the line of the toes to the long side of the slice, towards the thumb
ALONG, BOW = np.array([np.cos(UP), -np.sin(UP), 0]), np.array([np.sin(UP), np.cos(UP), 0])
BITES = (((1.7, 3.0, 1.35), (.3, 3.1, .95)), ((3.2, 2.1, 1.45), (1.9, 1.9, 1.0)), ((.5, 2.2, 1.2), (-.5, 2.4, .9)), ((3.9, .5, 1.25), (2.9, .5, .9)), ((1.9, .5, 1.15), (.6, .9, .9)))      # circles (towards the bow, along the slice, radius) that each bite takes away
MET = (1.5, 2.6), (2.8, 1.5), (.6, 1.5), (3.3, .3), (1.6, .1), (1.3, -1.)      # where the teeth meet at each bite, and at the last bit
FLESH, PEEL = (.80, .66, .36), (.42, .035, .025)      # linear


def outline(bitten):
    """How far the slice reaches from HOLD in every direction after so many bites, and whether that is where it was bitten."""
    a = np.linspace(0, 2*np.pi, ROUND, endpoint=False)
    d = np.stack([np.cos(a), np.sin(a)], 1)
    r = np.linspace(0, 6, 601)
    p = d[:, None]*r[None, :, None]
    q = np.abs(p[..., 0]/WIDE)**2.1+np.abs(p[..., 1]/LONG)**2.1
    out = (q > 1) | (p[..., 0] < CORE)
    gone = np.zeros_like(out)
    for k in range(int(bitten)):
        for x, y, s in BITES[k]:
            gone |= np.hypot(p[..., 0]-x, p[..., 1]-y) < s
    first = np.where((out | gone).any(1), (out | gone).argmax(1), 600)
    return d, r[first], ~out[np.arange(ROUND), first]


def points(bitten, size=1.):
    """Points of the slice: one face, the other face, the edge with the peel and the edge where it was bitten; of these two the one that does not show lies inside."""
    d, r, open_ = outline(bitten)
    r = r*size
    flat = lambda s: HOLD+(d[:, :1]*BOW+d[:, 1:]*ALONG)*(r*s)[:, None]
    h = THICK/2*size
    out = []
    for z in (h, -h):
        out += [flat(s)+[0, 0, z] for s in np.linspace(0, .97, ROWS)]
    for on in (~open_, open_):
        for z, s in zip(np.linspace(h, -h, EDGE), (.97, 1., 1., .97)):
            out.append(flat(np.where(on, s, .93*s))+[0, 0, z])
    return np.concatenate(out)


def faces():
    out = []
    def strip(first, rows, turn):
        for i in range(rows-1):
            a = first+i*ROUND+np.arange(ROUND); b = first+i*ROUND+(np.arange(ROUND)+1) % ROUND
            q = np.stack([a, b, b+ROUND, a+ROUND], 1)
            out.append(q[:, ::-1] if turn else q)
    strip(0, ROWS, True); strip(ROWS*ROUND, ROWS, False); strip(2*ROWS*ROUND, EDGE, True); strip((2*ROWS+EDGE)*ROUND, EDGE, True)
    return np.concatenate(out)


def tints():
    """Colour and roughness of every point: peel along the bow, flesh elsewhere."""
    a = np.linspace(0, 2*np.pi, ROUND, endpoint=False)
    bow = (np.cos(a) > -.12)[:, None]
    g = np.random.default_rng(5)
    face = np.tile(np.array(FLESH), (2*ROWS*ROUND, 1))*(1+g.normal(0, .03, (2*ROWS*ROUND, 1)))
    streak = 1+.5*np.sin(a*17)[:, None]*np.array([0, 1, .2])
    edge = np.where(bow, np.array(PEEL)*streak, np.array(FLESH))
    return np.concatenate([face, np.tile(edge, (EDGE, 1)), np.tile(FLESH, (EDGE*ROUND, 1))]), np.r_[np.full(2*ROWS*ROUND, .38), np.full(EDGE*ROUND, .3), np.full(EDGE*ROUND, .38)]


def touched(bite):
    """The place on the slice that the teeth meet at a bite."""
    x, y = MET[bite]
    return HOLD+x*BOW+y*ALONG
