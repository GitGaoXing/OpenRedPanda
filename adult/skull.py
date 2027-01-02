"""Skull, lower jaw and teeth of the skeleton, in the axes of the mounted skull: from the joint of the jaw to the front, to the left, up, cm.

Places and sizes were read off photographs of single specimens, which are not kept here: the skulls ILF_0075 and ILF_0080 of Ailurus fulgens of Dokkyo Medical University from six sides
(https://dept.dokkyomed.ac.jp/dep-m/macro/mammal/en/species_all/ailurus_fulgens.html) and the jaw and the teeth of UMMZ 114841 (https://animaldiversity.org/collections/contributors/phil_myers/ADW_mammals/specimens/Carnivora/Ailuridae/Ailurus_fulgens/lateral7124).
Ailurus styani has the more swollen forehead and the stouter cheek arches (Thomas 1902); ILF_0080, which has both, leads. The mouth that shows in the furred animal (mouth.py) has its own, wider rows of teeth."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from bones import ball, plate, solid, tube

BOTH = 1, -1
row = lambda *p: np.array(p, float)
seam = lambda part, w: (*part, w)                         # joined to what is there with a seam of that width, cm


def loft(at):
    """A body laid through cross sections: front to back, half width, upper and lower edge, height of the widest place, and how square it is (2 an ellipse, more a box)."""
    at = np.array(sorted(at), float); f = PchipInterpolator(at[:, 0], at[:, 1:]); lo, hi = at[0, 0], at[-1, 0]

    def d(p):
        w, t, b, c, n = f(np.clip(p[:, 0], lo, hi)).T
        y, z = np.abs(p[:, 1])/w, (p[:, 2]-c)/np.where(p[:, 2] > c, t-c, c-b); h = np.where(p[:, 2] > c, t-c, c-b); z = np.abs(z)
        k = np.maximum((y**n+z**n)**(1/n), 1e-6); g = k**(1-n)*np.sqrt((y**(n-1)/w)**2+(z**(n-1)/h)**2)
        return np.maximum((k-1)/np.maximum(g, 1e-6), np.maximum(lo-p[:, 0], p[:, 0]-hi))
    return d, np.array([lo, -at[:, 1].max(), at[:, 3].min()]), np.array([hi, at[:, 1].max(), at[:, 2].max()])


#        front  half width  top  bottom  widest  square
CASE = [(5.7, .6, 1.7, .6, 1.2, 2.), (4.8, 1.12, 2.98, .2, 2.0, 2.4), (4.0, 1.24, 3.45, -.05, 2.5, 2.3), (3.2, 1.25, 3.82, .05, 2.5, 2.2), (2.6, 1.34, 3.98, .12, 2.3, 2.1), (2.0, 1.72, 4.13, .12, 2.1, 2.1),
        (1.2, 2.1, 4.3, .12, 1.9, 2.1), (.3, 2.38, 4.42, .1, 1.75, 2.1), (-.6, 2.48, 4.4, .1, 1.65, 2.1), (-1.5, 2.36, 4.08, .12, 1.6, 2.1), (-2.2, 2.05, 3.5, .15, 1.5, 2.1), (-2.7, 1.6, 2.9, .2, 1.4, 2.1), (-3.02, 1.05, 2.4, .5, 1.4, 2.), (-3.2, .45, 2.1, .9, 1.5, 2.)]
SNOUT = [(7.55, .5, -.42, -.84, -.62, 2.4), (7.33, .76, -.05, -.88, -.5, 2.5), (7.18, .86, .72, -.9, -.3, 2.5), (7.0, .93, 1.08, -.9, -.1, 2.5), (6.85, .98, 1.16, -.9, -.1, 2.5), (6.5, 1.06, 1.33, -.9, 0, 2.4), (6.0, 1.12, 1.76, -.9, .1, 2.4), (5.5, 1.24, 2.3, -.85, .2, 2.4), (4.9, 1.3, 2.9, -.7, .5, 2.4), (4.4, 1.15, 3.1, -.5, 1., 2.3)]
PALATE = [(7.3, .7, -.55, -.88, -.7, 3.), (6.6, 1.0, -.5, -.88, -.7, 3.), (5.4, 1.25, -.45, -.88, -.7, 3.), (4., 1.4, -.45, -.88, -.7, 3.), (3.05, 1.35, -.45, -.86, -.7, 3.), (2.85, .72, -.45, -.84, -.66, 3.), (2.15, .62, -.45, -.8, -.64, 3.)]
# The cheek arch is a standing blade: its middle, then half its height and half its thickness.
ARCH = row((4.95, 1.75, -.05, .8, .32), (4.45, 2.6, .25, .52, .22), (3.85, 3.25, .8, .4, .17), (3.1, 3.82, 1.55, .38, .14), (2.2, 4.2, 2.12, .47, .14), (1.3, 4.26, 2.12, .55, .14), (.6, 4.02, 1.72, .72, .16), (.05, 3.55, 1.12, .72, .2), (-.3, 2.95, .72, .5, .26), (-.4, 2.3, .55, .4, .3))


def skull():
    out = [loft(CASE), seam(loft(SNOUT), .3), loft(PALATE),
           seam(plate([(4.3, 3.0), (3.7, 3.56), (3.4, 3.76), (2.9, 4.02), (2.2, 4.4), (1.5, 4.8), (.7, 5.0), (.1, 5.03), (-1., 4.8), (-1.9, 4.32), (-2.75, 3.6), (-3.18, 2.8), (-3.1, 2.3), (-2.4, 3.1), (-1., 4.), (.5, 4.2), (2., 3.9), (3., 3.6)], .07, frame=np.array([[1, 0, 0], [0, 0, 1], [0, 1., 0]])), .3)]      # crest on the crown
    holes = [*[tube([(7.8, .25*s, .38), (6.9, .27*s, .46), (6.2, .24*s, .56), (5.6, .2*s, .6)], [.4, .43, .38, .25], [.44, .46, .46, .3], up=(0, 0, 1.)) for s in BOTH], tube([(7.8, 0, .2), (6.9, 0, .26), (6.2, 0, .36)], [.5, .55, .4], [.36, .38, .36], up=(0, 0, 1.)), tube([(7.8, 0, -.05), (6.9, 0, .02), (6.2, 0, .2)], [.31, .34, .3], [.34, .4, .4], up=(0, 0, 1.)),                                       # opening of the nose
             tube([(-3.5, 0, .55), (-2.9, 0, .6), (-2.3, 0, .85)], [.76, .76, .6], [.36, .38, .4], up=(0, 0, 1.))]                                                                # and of the spinal cord
    for s in BOTH:
        k = [1, s, 1]; line = lambda p, r, flat=None, up=(0, 0, 1.), n=60: tube(row(*p)*k, r, flat, np.array(up)*k, n); egg = lambda p, r: ball(np.array(p)*k, r)
        out += [seam(egg((5.25, 1.25, -.1), (.75, .5, .75)), .5),                                                                                                       # the cheek runs on into the nose
                seam(line(ARCH[:, :3], ARCH[:, 4], ARCH[:, 3], n=130), .3),
                seam(line([(.2, 3.5, .95), (.08, 2.9, .62), (0, 2.0, .5)], [.62, .58, .6], [.2, .22, .3]), .4),                                                         # the broad root of the arch, with the joint of the jaw below it
                seam(line([(-.56, 1.35, .02), (-.64, 2.1, -.12), (-.56, 2.8, .1)], [.13, .15, .15], [.26, .44, .34]), .25),          # ridge behind the joint
                seam(line([(4.9, .9, 2.55), (4.7, 1.2, 2.6), (4.5, 1.58, 2.58)], [.2, .15, .05]), .3), seam(line([(4.58, 1.12, 2.68), (4.2, .66, 3.14), (3.8, .25, 3.44), (3.4, .05, 3.66)], .07), .35),          # brow spine, and the ridge from it to the crest
                seam(line([(4.95, 1.02, 2.5), (5.15, 1.16, 1.9), (5.22, 1.34, 1.15), (5.05, 1.8, .66), (4.6, 2.5, .72)], [.13, .15, .18, .18, .14]), .45),              # front rim of the eye socket
                seam(line([(3.55, 3.5, 1.25), (3.45, 3.48, 1.72)], [.14, .05]), .2),                                                                                   # its small counterpart on the arch
                seam(line([(6.9, .85, -.5), (6.5, 1.02, -.2), (5.9, 1.0, .35)], [.27, .3, .1]), .35),                                                                  # over the root of the corner tooth
                seam(line([(6.3, 1.1, -.72), (5.4, 1.4, -.72), (4.6, 1.54, -.72), (3.7, 1.6, -.72), (2.95, 1.55, -.64)], [.24, .3, .42, .48, .36], [.34, .36, .38, .4, .28]), .25),        # bone that holds the cheek teeth
                seam(line([(4.6, 1.45, -.35), (3.7, 1.5, -.28), (2.95, 1.4, -.34)], [.5, .48, .25], [.42, .36, .2]), .35),
                seam(line([(2.6, .42, -.62), (1.9, .46, -.42), (1.1, .62, -.24), (.3, .85, -.06), (-.5, 1.05, .08)], [.3, .15, .08, .08, .1], [.19, .33, .36, .28, .14]), .15), seam(line([(1.2, .6, -.5), (.95, .66, -.74)], [.09, .05]), .1),                      # wing beside the throat, with its hook
                seam(line([(-.3, 2.9, .85), (-.9, 2.72, .72), (-1.5, 2.66, .66), (-2.1, 2.45, .62)], [.42, .36, .3, .24], [.18, .15, .16, .2]), .5),                  # shelf above the ear
                seam(line([(-1.9, 2.5, .6), (-2.45, 2.05, 1.2), (-2.82, 1.45, 1.96), (-3.04, .8, 2.42), (-3.12, 0, 2.54)], [.2, .17, .14, .12, .1]), .5),                  # crest from it to the crown
                seam(egg((-1.35, 1.6, .2), (.62, .5, .36)), .12), seam(line([(-1.2, 1.9, .28), (-1.22, 2.6, .34)], [.36, .34]), .2), seam(egg((-2.05, 2.25, .36), (.34, .36, .36)), .4),                                       # ear capsule, its tube, mastoid
                seam(line([(-2.25, 1.6, .7), (-2.38, 1.7, .15), (-2.36, 1.78, -.32)], [.3, .24, .14], [.18, .15, .1]), .3), seam(line([(-2.95, .92, .78), (-2.95, 1.02, .42), (-2.7, .8, .08)], [.22, .3, .2]), .15), seam(egg((-1.1, 0, .2), (1.3, .62, .2)), .9)]                                                             # spur of the occiput, joint for the atlas, floor of the brain case
        hole = lambda p, r, flat=None, up=(0, 0, 1.): tube(row(*p)*k, r, flat, up)
        pit = lambda e, y, size: hole([(e, y, -.6), (e, y, .6)], size, .7*size, (0, 1., 0))
        holes += [hole([(-.03, 1.25, -.12), (-.03, 3.0, .02)], .46, .42), pit(.6, 1.15, .1), pit(-.2, 1.3, .11), pit(-.9, 1.02, .12), pit(-1.85, 1.25, .17), ball(np.array((-3.55, .62, 1.72))*k, (.5, .62, .55)), hole([(5.9, 1.74, .26), (4.3, 1.86, .36)], .2, .13), hole([(-1.22, 2.25, .34), (-1.22, 3.1, .34)], .22), hole([(6.72, .24, -1.1), (6.72, .24, -.6)], .09, .2, (1., 0, 0)), ball(np.array((7.0, 1.06, -.95))*k, (.2, .26, .3)), ball(np.array((4.5, 2.52, 1.8))*k, (1.05, 1.5, 1.02)), ball(np.array((4.62, 1.94, 1.73))*k, (.93, .93, .93))]        # the last two make room for the eyeball
    return joined(solid(out, .08, .16, holes), solid([plate([(7.0, -.3), (6.75, 1.0), (5.6, 1.4), (5.6, -.4)], .03, frame=np.array([[1, 0, 0], [0, 0, 1], [0, 1., 0]])), curled()], .05, .02))


def curled():
    """What one sees inside the nose beside the wall in the middle: thin curled sheets of bone."""
    f, a, b = ball((6.1, 0, .45), (.75, .66, .68)); w = 2*np.pi/.5

    def d(p):
        x, y, z = (p*w*[.35, 1, 1]).T
        return np.maximum(f(p), (np.abs(np.sin(x)*np.cos(y)+np.sin(y)*np.cos(z)+np.sin(z)*np.cos(x))-.3)/w)
    return d, a, b


def joined(*meshes):
    v, q, n = [], [], 0
    for a, b in meshes:
        v.append(a); q.append(b+n); n += len(a)
    return np.vstack(v), np.vstack(q)


# ---------------------------------------------------------------- teeth: place, half length and half width; the crown from the gum to its tips
UPPER = dict(I1=(7.52, .14, .07, .11), I2=(7.47, .37, .07, .11), I3=(7.33, .62, .11, .13), P2=(5.85, 1.3, .26, .17), P3=(5.25, 1.45, .32, .3), P4=(4.56, 1.58, .36, .4), M1=(3.72, 1.62, .46, .47), M2=(2.8, 1.55, .38, .45))
LOWER = dict(I1=(7.3, .1, .06, .09), I2=(7.28, .27, .06, .09), I3=(7.2, .45, .08, .1), P2=(6.02, .95, .28, .15), P3=(5.4, 1.05, .31, .18), P4=(4.71, 1.17, .36, .23), M1=(3.85, 1.27, .47, .27), M2=(2.78, 1.33, .5, .27))
# Tips along and across the crown, as shares of its half length and half width (outwards above 0), and how high: 1 the full height.
TIPS = dict(P2=[(.1, 0, 1.), (-.7, .1, .45)],
            P3=[(.05, .5, 1.), (.72, .5, .6), (-.7, .55, .7), (.1, -.5, .55)], P4=[(.0, .62, 1.), (.78, .62, .7), (-.75, .62, .8), (.3, -.5, .7), (-.35, -.5, .6)],
            M1=[(.45, .5, 1.), (-.45, .5, 1.), (.0, .85, .6), (.85, .8, .5), (-.85, .8, .5), (.4, -.45, .6), (-.42, -.45, .55)], M2=[(.45, .5, 1.), (-.4, .5, .85), (0, .85, .5), (.8, .75, .45), (.4, -.45, .55), (-.4, -.45, .5)])
LOW = dict(P2=[(.1, 0, 1.), (-.75, 0, .4)], P3=[(.1, 0, 1.), (-.7, 0, .6), (.85, 0, .35)], P4=[(.25, .2, 1.), (-.5, .2, .75), (.9, 0, .45), (-.45, -.55, .5)],
           M1=[(.62, .45, 1.), (-.05, .5, .95), (-.65, .45, .8), (.55, -.5, .85), (-.1, -.5, .7), (-.75, -.5, .6)], M2=[(.68, .45, .95), (.2, .5, .8), (-.25, .45, .7), (-.72, .3, .55), (.6, -.5, .8), (.05, -.5, .65), (-.5, -.5, .55)])
GUM = lambda e, up: np.interp(e, (2.5, 3.7, 5., 6.3, 7.5), (-.92, -1.08, -1.1, -.95, -.86)) if up > 0 else np.interp(e, (2.5, 3.5, 5., 6.3, 7.5), (-1.88, -2.1, -2.05, -1.88, -1.65))
TIP = lambda e, up: np.interp(e, (2.5, 3.7, 5., 6.3, 7.5), (-1.36, -1.62, -1.66, -1.5, -1.3)) if up > 0 else np.interp(e, (2.5, 3.5, 5., 6.3, 7.5), (-1.22, -1.42, -1.4, -1.24, -1.15))


def teeth(up):
    table, tips = (UPPER, TIPS) if up > 0 else (LOWER, LOW); out = []
    for s in BOTH:
        for name, (e, y, l, w) in table.items():
            g, t = float(GUM(e, up)), float(TIP(e, up)); h = t-g; lean = np.arctan2(.35, 1.)*s*(name[0] != 'I')*(-.5 if name != 'M2' else .2); c, d = np.cos(lean), np.sin(lean)
            at = lambda a, b, z: (e+c*a*l-d*b*w*s, s*y+d*a*l+c*b*w*s, z)
            if name[0] == 'I':
                out.append(tube([(e-.08, s*y, g-.3*h), (e, s*y, g+.4*h), (e-.02, s*y, t)], [l, 1.1*l, .45*l], [.75*w, w, .9*w], up=(0, 1., 0))); continue
            c_ = crown((e, s*y, g+.3*h), (1.06*l, w, .52*abs(h)), (c, d))
            if len(tips[name]) > 3:                      # furrows between the tips
                c_ = less(c_, [tube([at(-1.3, .0, t-.12*h), at(0, .0, t-.22*h), at(1.3, .0, t-.12*h)], .17*w+.05)]+[tube([at(a, -1.4, t-.05*h), at(a, 0, t-.2*h), at(a, 1.4, t-.05*h)], .1*l+.03) for a in ((0,) if up > 0 else (.28, -.4))])
            out.append(c_)
            r = min(.62*l, .5*w if abs(tips[name][0][1]) > .1 else .9*w, .26); out += [tube([at(.7*a, .7*b, g+.05*h), at(.84*a, .84*b, g+.5*h*k+.1*h), at(.92*a, .9*b, g+h*k-.05*np.sign(h))], [1.05*r, .85*r, .5*r]) for a, b, k in tips[name]]
        if up > 0:
            out.append(tube([(6.5, s*1.1, -.5), (6.58, s*1.13, -1.1), (6.6, s*1.17, -1.6), (6.55, s*1.17, -2.02)], [.3, .31, .2, .04], [.23, .23, .15, .03], up=(0, 1., 0)))
        else:
            out.append(tube([(6.68, s*.72, -2.0), (6.9, s*.82, -1.5), (7.0, s*.91, -1.08), (6.95, s*.95, -.74)], [.18, .24, .17, .04], [.15, .19, .14, .03], up=(0, 1., 0)))
    return solid(out, .05, .06)


def less(part, cuts):
    f, a, b = part
    return lambda p: np.max([f(p)]+[-c[0](p) for c in cuts], 0), a, b


def crown(at, r, turn):
    """A low box with round edges."""
    c, s = turn; T = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]); f, a, b = ball((0, 0, 0), r); n = 3.2

    def d(p):
        x = np.abs((p-at)@T)/r; k = np.maximum((x**n).sum(1)**(1/n), 1e-6)
        return (k-1)/np.maximum(k**(1-n)*np.sqrt(((x**(n-1)/r)**2).sum(1)), 1e-6)
    m = np.hypot(r[0], r[1]); return d, np.array(at)-(m, m, r[2]), np.array(at)+(m, m, r[2])


# ---------------------------------------------------------------- the lower jaw
# The upright branch from the side: the coronoid process is a broad hook that bends back over the joint; then the joint on its neck, the notch, and the spur at the corner of the jaw.
BRANCH = [(1.95, -1.75), (2.2, -1.15), (2.6, -.6), (2.84, .0), (2.82, .5), (2.5, 1.1), (2.0, 1.52), (1.5, 1.74), (1.1, 1.68), (.95, 1.42), (1.14, 1.15), (1.24, .6), (1.16, .0), (.92, -.42), (.7, -.54), (.48, -.34), (.34, .0), (.12, .15),
          (-.2, .1), (-.31, -.2), (-.22, -.75), (-.14, -1.15), (-.3, -1.42), (-.74, -1.5), (-.8, -1.75), (-.5, -2.05), (.1, -2.14), (.6, -2.45), (1.1, -2.85), (1.9, -3.05), (2.5, -2.6)]


def jaw():
    out = []
    for s in BOTH:
        k = [1, s, 1]; line = lambda p, r, flat=None, up=(0, 0, 1.): tube(row(*p)*k, r, flat, up)
        out += [plate(BRANCH, lambda u: np.interp(u[:, 1], (-2.6, -1.8, -.8, .6, 1.6), (.16, .15, .12, .1, .08)), lambda u: np.interp(u[:, 1], (-3., -2., -.6, 1.7), (-.1, .0, .22, .55))+.1*(2-u[:, 0]), np.array([[1, 0, 0], [0, 0, 1], [0, s, 0]], float), (0, 1.98*s, 0)),
                line([(0, 1.72, -.02), (.02, 2.2, .02), (0, 2.78, 0)], [.17, .23, .16], [.15, .2, .14]),                                                                       # the roller of the joint
                seam(line([(.7, 2.08, -2.2), (1.3, 2.0, -2.45), (2.1, 1.8, -2.52), (3.2, 1.45, -2.56), (4.5, 1.22, -2.52), (5.7, .95, -2.36), (6.6, .6, -2.05), (7.0, .2, -1.88)], [.14, .2, .26, .29, .3, .32, .33, .3], [.2, .42, .64, .66, .58, .52, .46, .4]), .35),     # body
                seam(line([(2.05, 1.6, -1.85), (2.8, 1.38, -2.1), (3.85, 1.27, -2.2), (5.4, 1.05, -2.12), (6.3, .85, -1.95)], .2, .17), .3)]                       # its edge that holds the teeth
    a = solid(out, .08, .16, [tube(row((6.1, 1.0, -2.45), (6.1, 1.6, -2.45))*[1, s, 1], .07) for s in BOTH]+[tube(row((5.45, 1.1, -2.62), (5.45, 1.8, -2.62))*[1, s, 1], .06) for s in BOTH])
    return joined(a, teeth(-1))
